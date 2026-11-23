"""Perft with python-chess against tests/data/perft.json, which also checks the data file."""

import json
from pathlib import Path

import chess
import pytest

PERFT_FILE = Path(__file__).parent / "data" / "perft.json"
POSITIONS = json.loads(PERFT_FILE.read_text(encoding="utf-8"))["positions"]


def perft(board: chess.Board, depth: int) -> int:
    """Count leaf nodes of the legal move tree to ``depth`` plies."""
    if depth == 1:
        return board.legal_moves.count()
    total = 0
    for move in board.legal_moves:
        board.push(move)
        total += perft(board, depth - 1)
        board.pop()
    return total


def test_perft_file_is_well_formed() -> None:
    assert len(POSITIONS) >= 6
    names = [p["name"] for p in POSITIONS]
    assert len(set(names)) == len(names)
    assert chess.STARTING_FEN in {p["fen"] for p in POSITIONS}
    for p in POSITIONS:
        assert chess.Board(p["fen"]).is_valid(), p["name"]
        assert p["nodes"] and all(isinstance(n, int) and n > 0 for n in p["nodes"])


@pytest.mark.parametrize("position", POSITIONS, ids=[p["name"] for p in POSITIONS])
def test_perft_counts_match(position: dict) -> None:
    board = chess.Board(position["fen"])
    for depth, expected in enumerate(position["nodes"], start=1):
        assert perft(board, depth) == expected, f"{position['name']} at depth {depth}"
