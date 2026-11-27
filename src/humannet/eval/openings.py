"""Balanced start positions for matches, taken from held-out human games.

An opening is the first ``min_plies``..``max_plies`` plies (8 to 12 by default) of a game in
the ``test`` split, which no network has trained on. It is kept when material is level
afterwards, the side to move is not in check, the game went on for at least 10 more plies,
and the position is not already in the list. Games come round-robin from every source,
so no single pool of players dominates.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import chess
import numpy as np

from humannet.paths import Paths
from humannet.prep.encode import record_to_board
from humannet.prep.moves import index_to_move
from humannet.prep.shards import load_manifest, load_shard, manifest_entries, stable_seed

PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
MIN_REST_PLIES = 10


@dataclass(frozen=True)
class Opening:
    moves: tuple[str, ...]  # UCI, from the standard starting position
    fen: str
    source: str

    def board(self) -> chess.Board:
        board = chess.Board()
        for move in self.moves:
            board.push_uci(move)
        return board


def material(board: chess.Board) -> int:
    """White's material minus Black's (P 1, N 3, B 3, R 5, Q 9)."""
    total = 0
    for piece, value in PIECE_VALUES.items():
        total += value * (
            len(board.pieces(piece, chess.WHITE)) - len(board.pieces(piece, chess.BLACK))
        )
    return total


def is_balanced(board: chess.Board) -> bool:
    return material(board) == 0 and not board.is_check() and not board.is_game_over()


def _candidates(
    paths: Paths, entries: list, source: str, seed: int, min_plies: int, max_plies: int
) -> Iterator[Opening]:
    rng = np.random.default_rng(stable_seed(seed, "openings", source))
    for e in rng.permutation(np.array(entries, dtype=object)):
        shard = load_shard(e.path(paths))
        for g in rng.permutation(shard.games):
            records = shard.records[shard.offsets[g] : shard.offsets[g + 1]]
            plies = int(rng.integers(min_plies, max_plies + 1))
            if len(records) < plies + MIN_REST_PLIES or records[0]["ply"] != 0:
                continue
            if record_to_board(records[0]).board_fen() != chess.STARTING_BOARD_FEN:
                continue
            board = chess.Board()
            moves = []
            for rec in records[:plies]:
                move = index_to_move(board, int(rec["move"]))
                if not board.is_legal(move):
                    break
                board.push(move)
                moves.append(move.uci())
            if len(moves) == plies and is_balanced(board):
                yield Opening(tuple(moves), board.fen(), source)


def select_openings(
    paths: Paths,
    count: int,
    *,
    seed: int = 1234,
    min_plies: int = 8,
    max_plies: int = 12,
    split: str = "test",
) -> list[Opening]:
    """``count`` distinct balanced openings from the ``split`` shards, the same every time
    for the same seed and shards."""
    entries = [e for e in manifest_entries(load_manifest(paths)) if e.split == split]
    by_source: dict[str, list] = {}
    for e in sorted(entries, key=lambda e: e.rel):
        by_source.setdefault(e.source, []).append(e)
    if not by_source:
        raise FileNotFoundError(f"no {split} shards to take openings from; run `humannet prep`")
    pools = {
        s: _candidates(paths, items, s, seed, min_plies, max_plies)
        for s, items in sorted(by_source.items())
    }
    openings: list[Opening] = []
    seen: set[str] = set()
    while pools and len(openings) < count:
        for source in list(pools):
            for opening in pools[source]:
                key = chess.Board(opening.fen).epd()
                if key not in seen:
                    seen.add(key)
                    openings.append(opening)
                    break
            else:
                del pools[source]
            if len(openings) >= count:
                break
    if len(openings) < count:
        raise ValueError(f"only {len(openings)} balanced openings in the {split} split")
    return openings


def save_openings(path: Path, openings: list[Opening]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(o) for o in openings], indent=1), encoding="utf-8")


def load_openings(path: Path) -> list[Opening]:
    items = json.loads(path.read_text(encoding="utf-8"))
    return [Opening(tuple(o["moves"]), o["fen"], o["source"]) for o in items]
