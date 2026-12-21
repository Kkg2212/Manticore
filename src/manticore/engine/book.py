"""Opening book built from the training games.

``manticore book build`` reads the first ``book.max_ply`` plies of every game in the
``train`` shards (the test and val months stay unseen) and counts, per position and move:
games, points scored by the mover, and the points the players' ratings predicted (Elo
formula on the rating buckets; 0.5 when a rating is unknown).

Raw scores mislead here: strong players pick some moves against weaker opponents, so those
moves look like they win (1.b3 scores well because the people who play it are strong).
The book instead ranks moves by their *excess* score, points minus expected points,
shrunk towards 0 by ``book.prior_games`` imaginary games so a handful of lucky results
cannot make a sideline look best. Only popular moves are candidates (at least
``book.min_move_games`` games and ``book.min_share`` of the position's games): popularity
among strong players is itself evidence that a move is sound.

:meth:`Book.choose` picks the best candidate; with ``book.margin`` > 0 it picks among
candidates within that much excess score of the best, weighted by games, for variety.
The engine itself doesn't play from the book (it tested about 50 Elo weaker than
searching); ``manticore book probe`` shows what it holds for a position.

Positions are keyed by a 64-bit hash of the shard record fields (pieces from the mover's
side, side to move, castling rights, en-passant file), so transpositions share entries.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import chess
import numpy as np

from manticore.config import BookConfig
from manticore.paths import Paths
from manticore.prep.encode import encode_record
from manticore.prep.moves import index_to_move
from manticore.prep.shards import load_manifest, manifest_entries, manifest_hash

FORMAT = 1
_KEY_FIELDS = 67  # 64 squares + side to move + castling + en-passant file
_MULTIPLIERS = np.random.default_rng(0x600C_B00C).integers(
    1, np.iinfo(np.uint64).max, size=_KEY_FIELDS, dtype=np.uint64, endpoint=True
) | np.uint64(1)
# Reduce the collected rows once this many are waiting.
_REDUCE_ROWS = 15_000_000


def record_keys(
    pieces: np.ndarray, stm_white: np.ndarray, castling: np.ndarray, ep_file: np.ndarray
) -> np.ndarray:
    """64-bit position hashes of shard records, one per row."""
    fields = np.concatenate(
        [pieces.reshape(len(pieces), 64), stm_white[:, None], castling[:, None], ep_file[:, None]],
        axis=1,
    ).astype(np.uint64)
    with np.errstate(over="ignore"):
        return (fields * _MULTIPLIERS[None, :]).sum(axis=1, dtype=np.uint64)


def board_key(board: chess.Board) -> int | None:
    """The hash :func:`record_keys` gives this position; None if the game is over."""
    move = next(iter(board.legal_moves), None)
    if move is None:
        return None
    r = encode_record(board, move, result="1/2-1/2", repetition=0)
    key = record_keys(
        r["pieces"][None, :],
        np.array([r["stm_white"]]),
        np.array([r["castling"]]),
        np.array([r["ep_file"]]),
    )
    return int(key[0])


START_KEY = board_key(chess.Board())


def expected_score(mover: np.ndarray, opponent: np.ndarray) -> np.ndarray:
    """Elo expectation from rating buckets (rating // 100); 0.5 if either is 0 (unknown)."""
    diff = (opponent.astype(np.float64) - mover.astype(np.float64)) * 100.0
    expected = 1.0 / (1.0 + np.power(10.0, diff / 400.0))
    return np.where((mover > 0) & (opponent > 0), expected, 0.5)


def game_rows(data: dict[str, np.ndarray], max_ply: int, min_rating: int) -> tuple[np.ndarray, ...]:
    """Book rows of one shard: (keys, moves, points, expected) for the first ``max_ply``
    plies of every game that starts from the standard position."""
    offsets = data["game_offsets"].astype(np.int64)
    n = int(offsets[-1])
    games = len(offsets) - 1
    if n == 0:
        empty = np.zeros(0)
        return empty.astype(np.uint64), empty.astype(np.uint16), empty, empty
    lengths = np.diff(offsets)
    game = np.repeat(np.arange(games), lengths)
    local = np.arange(n) - offsets[game]
    ply = data["ply"].astype(np.int64)
    rating = data["rating"].astype(np.int64)
    white = rating[offsets[:-1]]
    second = np.minimum(offsets[:-1] + 1, n - 1)
    black = np.where(lengths > 1, rating[second], 0)
    keep = (local < max_ply) & (ply == local)
    idx = np.flatnonzero(keep)
    keys = record_keys(
        data["pieces"][idx], data["stm_white"][idx], data["castling"][idx], data["ep_file"][idx]
    )
    # games that do not start from the standard position contribute nothing
    first = local[idx] == 0
    starts_ok = np.zeros(games, dtype=bool)
    starts_ok[game[idx][first]] = keys[first] == np.uint64(START_KEY)
    g = game[idx]
    mover = rating[idx]
    opponent = np.where(local[idx] % 2 == 0, black[g], white[g])
    ok = starts_ok[g]
    if min_rating:
        ok &= mover * 100 >= min_rating
    points = data["result"][idx].astype(np.float64) / 2.0
    expected = expected_score(mover, opponent)
    return keys[ok], data["move"][idx][ok].astype(np.uint16), points[ok], expected[ok]


def _reduce(
    keys: np.ndarray, moves: np.ndarray, games: np.ndarray, points: np.ndarray, exp: np.ndarray
) -> tuple[np.ndarray, ...]:
    """Sum rows with the same (position, move)."""
    if not len(keys):
        return keys, moves, games, points, exp
    order = np.lexsort((moves, keys))
    k, m = keys[order], moves[order]
    new = np.ones(len(k), dtype=bool)
    new[1:] = (k[1:] != k[:-1]) | (m[1:] != m[:-1])
    starts = np.flatnonzero(new)
    return (
        k[starts],
        m[starts],
        np.add.reduceat(games[order], starts),
        np.add.reduceat(points[order], starts),
        np.add.reduceat(exp[order], starts),
    )


@dataclass(frozen=True)
class BookMove:
    move: chess.Move
    games: int
    points: float
    expected: float

    @property
    def score(self) -> float:
        """Average points for the mover."""
        return self.points / self.games

    @property
    def excess(self) -> float:
        """Average points above what the ratings predicted."""
        return (self.points - self.expected) / self.games


class Book:
    """A built book: sorted position keys, each with its moves' counts."""

    def __init__(
        self,
        keys: np.ndarray,
        offsets: np.ndarray,
        moves: np.ndarray,
        games: np.ndarray,
        points: np.ndarray,
        expected: np.ndarray,
        meta: dict | None = None,
    ) -> None:
        self.keys = keys
        self.offsets = offsets
        self.moves = moves
        self.games = games
        self.points = points
        self.expected = expected
        self.meta = meta or {}

    def __len__(self) -> int:
        return len(self.keys)

    @classmethod
    def load(cls, path: Path) -> Book:
        with np.load(path) as data:
            if int(data["format"]) != FORMAT:
                raise ValueError(f"{path}: book format {int(data['format'])}, expected {FORMAT}")
            return cls(
                data["keys"],
                data["offsets"],
                data["moves"],
                data["games"],
                data["points"],
                data["expected"],
                json.loads(str(data["meta"])),
            )

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(
            tmp,
            format=np.array(FORMAT),
            keys=self.keys,
            offsets=self.offsets,
            moves=self.moves,
            games=self.games,
            points=self.points,
            expected=self.expected,
            meta=np.array(json.dumps(self.meta)),
        )
        tmp.replace(path)
        return path

    def entries(self, board: chess.Board) -> list[BookMove]:
        """Every stored move for ``board`` (legal ones only), most played first."""
        key = board_key(board)
        if key is None or not len(self.keys):
            return []
        i = int(np.searchsorted(self.keys, np.uint64(key)))
        if i >= len(self.keys) or int(self.keys[i]) != key:
            return []
        out = []
        for j in range(int(self.offsets[i]), int(self.offsets[i + 1])):
            try:
                move = index_to_move(board, int(self.moves[j]))
            except (ValueError, IndexError):
                continue
            if board.is_legal(move):
                out.append(
                    BookMove(
                        move, int(self.games[j]), float(self.points[j]), float(self.expected[j])
                    )
                )
        return sorted(out, key=lambda m: m.games, reverse=True)

    def candidates(self, board: chess.Board, cfg: BookConfig) -> list[tuple[BookMove, float]]:
        """Playable moves with their shrunk excess score, best first."""
        if board.ply() >= cfg.max_ply:
            return []
        moves = self.entries(board)
        total = sum(m.games for m in moves)
        if total < cfg.min_games:
            return []
        floor = max(cfg.min_move_games, cfg.min_share * total)
        scored = [
            (m, (m.points - m.expected) / (m.games + cfg.prior_games))
            for m in moves
            if m.games >= floor
        ]
        return sorted(scored, key=lambda pair: pair[1], reverse=True)

    def choose(
        self, board: chess.Board, cfg: BookConfig, rng: random.Random | None = None
    ) -> BookMove | None:
        """The book move for ``board``, or None when out of book."""
        scored = self.candidates(board, cfg)
        if not scored:
            return None
        best = scored[0][1]
        pool = [m for m, value in scored if value >= best - cfg.margin]
        if len(pool) == 1 or rng is None:
            return pool[0]
        return rng.choices(pool, weights=[m.games for m in pool], k=1)[0]


@dataclass
class BuildSummary:
    shards: int
    rows: int
    positions: int
    moves: int
    seconds: float
    path: Path

    def describe(self) -> str:
        return (
            f"book: {self.positions:,} positions, {self.moves:,} moves from {self.rows:,} "
            f"opening plies in {self.shards:,} train shards ({self.seconds:.0f}s) -> {self.path}"
        )


def build_book(
    paths: Paths,
    cfg: BookConfig,
    *,
    out: Path | None = None,
    log: Callable[[str], None] = print,
) -> BuildSummary:
    """Count the opening plies of the train shards and write the book."""
    started = time.monotonic()
    manifest = load_manifest(paths)
    entries = [e for e in manifest_entries(manifest) if e.split == "train"]
    if not entries:
        raise FileNotFoundError("no train shards: run `manticore prep` first")
    fields = (
        "game_offsets",
        "ply",
        "rating",
        "pieces",
        "stm_white",
        "castling",
        "ep_file",
        "result",
        "move",
    )
    acc: list[tuple[np.ndarray, ...]] = []
    held = fresh = rows = 0
    for n, entry in enumerate(entries, 1):
        with np.load(entry.path(paths)) as data:
            shard = {name: data[name] for name in fields}
        keys, moves, points, expected = game_rows(shard, cfg.max_ply, cfg.min_rating)
        acc.append((keys, moves, np.ones(len(keys), dtype=np.uint32), points, expected))
        fresh += len(keys)
        rows += len(keys)
        # merge once enough new rows came in (counting all held rows would re-sort after
        # every shard once the merged table alone passes the threshold)
        if fresh >= _REDUCE_ROWS:
            acc = [_reduce(*(np.concatenate(col) for col in zip(*acc, strict=True)))]
            held, fresh = len(acc[0][0]), 0
        if n % 200 == 0 or n == len(entries):
            log(f"book: {n:,}/{len(entries):,} shards, {rows:,} plies, {held + fresh:,} rows held")
    keys, moves, games, points, expected = _reduce(
        *(np.concatenate(col) for col in zip(*acc, strict=True))
    )
    del acc
    # per position totals; keys are sorted, so positions are contiguous runs
    new = np.ones(len(keys), dtype=bool)
    new[1:] = keys[1:] != keys[:-1]
    run = np.cumsum(new) - 1
    totals = np.add.reduceat(games, np.flatnonzero(new))
    keep = (totals[run] >= cfg.min_games) & (games >= cfg.min_move_games)
    keys, moves, games = keys[keep], moves[keep], games[keep]
    points, expected = points[keep], expected[keep]
    new = np.ones(len(keys), dtype=bool)
    new[1:] = keys[1:] != keys[:-1]
    starts = np.flatnonzero(new)
    offsets = np.append(starts, len(keys)).astype(np.int64)
    meta = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "manifest_hash": manifest_hash(manifest),
        "train_shards": len(entries),
        "plies": rows,
        "max_ply": cfg.max_ply,
        "min_games": cfg.min_games,
        "min_move_games": cfg.min_move_games,
        "min_rating": cfg.min_rating,
    }
    book = Book(
        keys[starts],
        offsets,
        moves,
        games.astype(np.uint32),
        points.astype(np.float64),
        expected.astype(np.float64),
        meta,
    )
    path = book.save(out or paths.book)
    return BuildSummary(len(entries), rows, len(book), len(moves), time.monotonic() - started, path)
