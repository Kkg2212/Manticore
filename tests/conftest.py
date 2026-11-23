"""Shared pytest setup and fixtures.

Tests marked ``network`` hit live APIs and only run with --network.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import chess
import chess.pgn
import pytest

TESTS = Path(__file__).parent
# Pawns about to promote for both sides, so random play produces plenty of underpromotions.
PROMOTION_FEN = "8/PPPP4/7k/8/8/K7/4pppp/8 w - - 0 1"


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--network",
        action="store_true",
        default=False,
        help="also run tests marked 'network' (they talk to live external APIs)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--network"):
        return
    skip = pytest.mark.skip(reason="live network test; run with --network")
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def real_games() -> list[chess.pgn.Game]:
    """Real rated lichess games from tests/fixtures/lichess_games.pgn."""
    games = []
    with open(TESTS / "fixtures" / "lichess_games.pgn", encoding="utf-8") as fh:
        while (game := chess.pgn.read_game(fh)) is not None:
            games.append(game)
    return games


@pytest.fixture(scope="session")
def real_positions(real_games: list[chess.pgn.Game]) -> list[chess.Board]:
    """1,000 positions sampled from the real games, each with its move history."""
    boards = []
    for game in real_games:
        board = game.board()
        for move in game.mainline_moves():
            boards.append(board.copy())
            board.push(move)
    return random.Random(1234).sample(boards, 1000)


@pytest.fixture(scope="session")
def random_positions() -> list[chess.Board]:
    """Positions from seeded random play, starting at each perft position and PROMOTION_FEN."""
    perft = json.loads((TESTS / "data" / "perft.json").read_text(encoding="utf-8"))
    starts = [p["fen"] for p in perft["positions"]] + [PROMOTION_FEN]
    rng = random.Random(4321)
    boards = []
    for fen in starts:
        for _ in range(15):
            board = chess.Board(fen)
            for _ in range(60):
                moves = list(board.legal_moves)
                if not moves:
                    break
                board.push(rng.choice(moves))
                boards.append(board.copy())
    return boards
