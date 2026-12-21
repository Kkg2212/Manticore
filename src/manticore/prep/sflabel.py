"""Stockfish value labels for human positions (``manticore label``).

Human game results are a noisy value target: a won position that a human later spoils is
labelled a loss. This module samples positions from the train shards and has a native
Stockfish score each one (win/draw/loss per mille from the side to move), so the value head
can learn from engine evaluations. The optional policy label stores the engine's first PV move
alongside the human move.

Output: ``data/sflabels/chunk-NNNNN.npz``, each holding the record columns, ``history``
(N, 7) earlier records of the same game (for nets with move history), ``context`` (N, 3)
game context (see :func:`manticore.prep.dataset.game_context`), ``wdl`` (N, 3) uint16 per
mille in value-head order (win, draw, loss for the mover) and ``cp`` (N,) int16.
Policy chunks also store ``teacher_move`` (N,) int16 in mover-relative policy indices. Plus
``meta.json``. Chunks are planned from the manifest alone with fixed seeds, so an
interrupted run resumes by skipping the chunks already written.
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import multiprocessing.pool
import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from manticore.paths import Paths
from manticore.prep.dataset import game_bounds, game_context, history_for
from manticore.prep.encode import RECORD_DTYPE, record_to_board
from manticore.prep.moves import move_to_index
from manticore.prep.shards import (
    ShardEntry,
    load_manifest,
    load_shard,
    manifest_entries,
    stable_seed,
)

log = logging.getLogger(__name__)

HISTORY = 7
CHUNK_POSITIONS = 200_000
MATE_CP = 3000
DEFAULT_STOCKFISH = (
    Path.home()
    / "Library/Application Support/org.encroissant.app/engines/stockfish/stockfish-macos-universal"
)


def find_stockfish(explicit: str | None = None) -> Path:
    """A native Stockfish binary: ``explicit``, ``$MANTICORE_STOCKFISH``, En Croissant's copy,
    or ``stockfish`` on the PATH."""
    import shutil

    for candidate in (explicit, os.environ.get("MANTICORE_STOCKFISH"), str(DEFAULT_STOCKFISH)):
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    found = shutil.which("stockfish")
    if found:
        return Path(found)
    raise FileNotFoundError("no native Stockfish found; pass --stockfish PATH")


@dataclass(frozen=True)
class ShardQuota:
    entry: ShardEntry
    count: int


def plan_quotas(
    entries: Sequence[ShardEntry],
    weights: dict[str, float],
    total: int,
    seed: int,
    max_share: float = 0.25,
) -> list[ShardQuota]:
    """Positions to label per train shard: ``total`` split over sources by weight (at most
    ``max_share`` of a source), then over its shards by size. Shards come in a fixed random
    order, so chunks mix sources and months."""
    by_source: dict[str, list[ShardEntry]] = {}
    for e in sorted(entries, key=lambda e: e.rel):
        if e.split == "train" and e.positions and weights.get(e.source, 0) > 0:
            by_source.setdefault(e.source, []).append(e)
    wsum = sum(weights[s] for s in by_source)
    rng = np.random.default_rng(stable_seed(seed, "sflabel-plan"))
    out: list[ShardQuota] = []
    for source, items in sorted(by_source.items()):
        sizes = np.array([e.positions for e in items], dtype=np.int64)
        want = min(int(round(total * weights[source] / wsum)), int(sizes.sum() * max_share))
        counts = rng.multinomial(want, sizes / sizes.sum())
        out += [ShardQuota(e, int(min(c, n))) for e, c, n in zip(items, counts, sizes, strict=True)]
    order = rng.permutation(len(out))
    return [out[i] for i in order if out[i].count]


def plan_chunks(
    quotas: Sequence[ShardQuota], size: int = CHUNK_POSITIONS
) -> list[list[ShardQuota]]:
    """Consecutive groups of shard quotas holding about ``size`` positions each."""
    chunks: list[list[ShardQuota]] = [[]]
    filled = 0
    for q in quotas:
        if filled >= size:
            chunks.append([])
            filled = 0
        chunks[-1].append(q)
        filled += q.count
    return [c for c in chunks if c]


def pick_positions(
    shard_records: np.ndarray, starts: np.ndarray, count: int, seed: int, skip_plies: int
) -> np.ndarray:
    """``count`` sorted random record indices, skipping each game's first ``skip_plies``."""
    eligible = np.flatnonzero(np.arange(len(shard_records)) - starts >= skip_plies)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(eligible, min(count, len(eligible)), replace=False))


# --- Stockfish worker processes -------------------------------------------------------------

_engine = None
_limit = None


def _init_worker(binary: str, nodes: int, hash_mb: int) -> None:
    import chess.engine

    global _engine, _limit
    _engine = chess.engine.SimpleEngine.popen_uci(binary)
    _engine.configure({"Threads": 1, "Hash": hash_mb, "UCI_ShowWDL": True})
    _limit = chess.engine.Limit(nodes=nodes)


def score_move_fens(job: tuple[int, list[str]]) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Mover-relative WDL, centipawns and first PV move index (-1 without a PV)."""
    import chess

    start, fens = job
    assert _engine is not None
    wdl = np.zeros((len(fens), 3), dtype=np.uint16)
    cp = np.zeros(len(fens), dtype=np.int16)
    moves = np.empty(len(fens), dtype=np.int16)
    for i, fen in enumerate(fens):
        board = chess.Board(fen)
        info = _engine.analyse(board, _limit)
        pov = info["wdl"].pov(board.turn)
        wdl[i] = (pov.wins, pov.draws, pov.losses)
        cp[i] = int(info["score"].pov(board.turn).score(mate_score=MATE_CP))
        pv = info.get("pv")
        moves[i] = move_to_index(board, pv[0]) if pv else -1
    return start, wdl, cp, moves


def score_fens(job: tuple[int, list[str]]) -> tuple[int, np.ndarray, np.ndarray]:
    """Value-only interface used by existing label consumers."""
    start, wdl, cp, _ = score_move_fens(job)
    return start, wdl, cp


def sample_chunk(
    chunk: Sequence[ShardQuota], shards_root: Path, seed: int, skip_plies: int
) -> tuple[dict[str, np.ndarray], list[str]]:
    """The chunk's sampled positions (record columns, history, context) and their FENs."""
    records, history, context = [], [], []
    for q in chunk:
        shard = load_shard(shards_root / "train" / q.entry.rel)
        starts, ends = game_bounds(shard.offsets)
        idx = pick_positions(
            shard.records, starts, q.count, stable_seed(seed, "sflabel", q.entry.rel), skip_plies
        )
        records.append(shard.records[idx])
        history.append(history_for(shard.records, starts, idx, HISTORY))
        context.append(game_context(shard.records, starts, ends, idx))
    recs = np.concatenate(records)
    out = {name: recs[name] for name in RECORD_DTYPE.names}
    out.update(history=np.concatenate(history), context=np.concatenate(context))
    return out, [record_to_board(r).fen() for r in recs]


def score_all_moves(
    fens: Sequence[str], pool: multiprocessing.pool.Pool, job_size: int = 64
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score each position in the pool and restore the original row order."""
    wdl = np.zeros((len(fens), 3), dtype=np.uint16)
    cp = np.zeros(len(fens), dtype=np.int16)
    jobs = [(lo, list(fens[lo : lo + job_size])) for lo in range(0, len(fens), job_size)]
    moves = np.empty(len(fens), dtype=np.int16)
    for lo, w, c, m in pool.imap_unordered(score_move_fens, jobs):
        wdl[lo : lo + len(w)] = w
        cp[lo : lo + len(c)] = c
        moves[lo : lo + len(m)] = m
    return wdl, cp, moves


def score_all(
    fens: Sequence[str], pool: multiprocessing.pool.Pool, job_size: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    """Value-only batch interface."""
    wdl, cp, _ = score_all_moves(fens, pool, job_size)
    return wdl, cp


def chunk_path(root: Path, k: int) -> Path:
    return root / f"chunk-{k:05d}.npz"


def run_label(
    paths: Paths,
    weights: dict[str, float],
    *,
    positions: int,
    nodes: int,
    workers: int,
    seed: int,
    skip_plies: int = 6,
    stockfish: str | None = None,
    hash_mb: int = 16,
    policy: bool = False,
    chunk_positions: int = CHUNK_POSITIONS,
    out_dir: Path | None = None,
    log_fn: Callable[[str], None] = print,
) -> Path:
    """Label ``positions`` train positions with Stockfish at ``nodes`` nodes each."""
    if min(positions, nodes, workers, chunk_positions) < 1:
        raise ValueError("positions, nodes, workers and chunk size must be positive")
    binary = find_stockfish(stockfish)
    out = out_dir or paths.data / ("sfpolicy" if policy else "sflabels")
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "positions": positions,
        "nodes": nodes,
        "seed": seed,
        "skip_plies": skip_plies,
        "weights": weights,
        "stockfish": binary.name,
        "chunk_positions": chunk_positions,
    }
    if policy:
        meta["policy"] = True
    meta_file = out / "meta.json"
    if meta_file.exists():
        old = json.loads(meta_file.read_text())
        if old != meta:
            raise ValueError(f"{out} holds labels made with other settings: {old}")
    meta_file.write_text(json.dumps(meta, indent=1))
    entries = manifest_entries(load_manifest(paths))
    chunks = plan_chunks(plan_quotas(entries, weights, positions, seed), size=chunk_positions)
    todo = [k for k in range(len(chunks)) if not chunk_path(out, k).exists()]
    log_fn(
        f"{len(chunks)} chunks planned, {len(chunks) - len(todo)} already done; "
        f"{workers} Stockfish workers at {nodes} nodes"
    )
    ctx = multiprocessing.get_context("spawn")
    with (
        ctx.Pool(workers, _init_worker, (str(binary), nodes, hash_mb)) as pool,
        ThreadPoolExecutor(1) as loader,  # samples the next chunk while this one is scored
    ):
        nxt = (
            loader.submit(sample_chunk, chunks[todo[0]], paths.shards, seed, skip_plies)
            if todo
            else None
        )
        for i, k in enumerate(todo):
            started = time.monotonic()
            assert nxt is not None
            data, fens = nxt.result()
            if i + 1 < len(todo):
                nxt = loader.submit(
                    sample_chunk, chunks[todo[i + 1]], paths.shards, seed, skip_plies
                )
            data["wdl"], data["cp"], moves = score_all_moves(fens, pool)
            if policy:
                if (moves < 0).any():
                    raise ValueError("teacher returned no move for a sampled training position")
                data["teacher_move"] = moves
            tmp = out / f"chunk-{k:05d}.tmp.npz"
            np.savez_compressed(tmp, **data)
            tmp.rename(chunk_path(out, k))
            dt = time.monotonic() - started
            n = len(data["wdl"])
            log_fn(f"chunk {k + 1}/{len(chunks)}: {n:,} positions in {dt:.0f}s ({n / dt:.0f}/s)")
    return out
