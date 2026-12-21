"""Tiny shard set for ``manticore train --smoke``: random legal games plus a few real ones.

The random games only exercise the pipeline. They are written inside the smoke run's own
directory, never next to the real shards, and a smoke model is never promoted.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path

import chess
import numpy as np

from manticore.ingest.local_pgn import iter_pgn_texts
from manticore.paths import Paths
from manticore.prep.encode import encode_game
from manticore.prep.shards import (
    ShardEntry,
    ShardWriter,
    encode_stored_game,
    load_manifest,
    load_shard,
    manifest_entries,
)

SYNTHETIC = "synthetic"
FIXTURE_PGN = Path("tests") / "fixtures" / "lichess_games.pgn"


def random_game(rng: random.Random, max_plies: int = 80) -> tuple[list[chess.Move], str]:
    """A game of uniformly random legal moves and its result (random if unfinished)."""
    board = chess.Board()
    moves = []
    while len(moves) < max_plies and not board.is_game_over():
        move = rng.choice(list(board.legal_moves))
        board.push(move)
        moves.append(move)
    result = board.result(claim_draw=True)
    if result == "*":
        result = rng.choice(["1-0", "0-1", "1/2-1/2"])
    return moves, result


def _real_games(paths: Paths, limit: int) -> list[tuple[str, np.ndarray]]:
    """Up to ``limit`` real games as (source, records): from existing shards, else the
    fixture PGN that ships with the tests."""
    entries = [e for e in manifest_entries(load_manifest(paths)) if e.split == "train"]
    out: list[tuple[str, np.ndarray]] = []
    for source in sorted({e.source for e in entries})[:2]:
        entry = next(e for e in entries if e.source == source)
        shard = load_shard(entry.path(paths))
        for i in range(min(limit // 2, shard.games)):
            out.append((source, shard.records[shard.offsets[i] : shard.offsets[i + 1]]))
    if out:
        return out
    fixture = paths.root / FIXTURE_PGN
    if fixture.is_file():
        for text in iter_pgn_texts(fixture):
            try:
                records = encode_stored_game(text, source_id=2)
            except ValueError:
                continue
            out.append(("lichess_top", records))
            if len(out) >= limit:
                break
    return out


def build_smoke_shards(
    out: Paths, real_from: Paths, seed: int, synthetic_games: int = 80
) -> list[ShardEntry]:
    """Write train/val shards under ``out`` and return their manifest entries."""
    rng = random.Random(seed)
    games: dict[str, list[np.ndarray]] = {SYNTHETIC: []}
    for _ in range(synthetic_games):
        moves, result = random_game(rng)
        games[SYNTHETIC].append(encode_game(moves, result, source=0))
    for source, records in _real_games(real_from, 60):
        games.setdefault(source, []).append(records)

    entries: list[ShardEntry] = []
    serial = 0
    for source, items in games.items():
        cut = max(1, len(items) * 4 // 5)
        for split, month, part in (
            ("train", "2000-01", items[:cut]),
            ("val", "2000-02", items[cut:]),
        ):
            writer = ShardWriter(out, split, source, month, 0, 1_000_000, seed)
            for records in part:
                serial += 1
                writer.add(serial.to_bytes(20, "big"), records)
            writer.flush()
            entries.extend(writer.written)
    manifest = {"format": 1, "smoke": True, "shards": [asdict(e) for e in entries]}
    out.shards.mkdir(parents=True, exist_ok=True)
    out.shard_manifest.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return entries
