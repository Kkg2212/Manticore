"""The native (C) search: move generation, planes and game ends against python-chess and
encode.py, and the search itself against the Python MCTS."""

from __future__ import annotations

import json
import random
import threading
import time
from types import SimpleNamespace

import chess
import numpy as np
import pytest

from conftest import FIXTURES, TESTS
from manticore.config import SearchConfig
from manticore.engine import native
from manticore.engine.evaluator import Evaluator
from manticore.engine.mcts import MCTS, SearchLimits, legal_moves, terminal_value
from manticore.engine.native import NativeMCTS, make_search
from manticore.engine.tablebase import DRAW, LOSS, Tablebase
from manticore.model.checkpoint import load_model
from manticore.prep.encode import encode_board

pytestmark = pytest.mark.skipif(not native.available(), reason="no C compiler")

MATE_IN_ONE = [
    ("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", "a1a8"),
    ("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", "h5f7"),
    ("rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2", "d8h4"),
    ("7k/1P6/6K1/8/8/8/8/8 w - - 0 1", "b7b8q"),
    ("k7/8/1K6/8/8/8/8/7R w - - 0 1", "h1h8"),
]


@pytest.fixture(scope="module")
def model(tiny_model_path):  # noqa: ANN201
    return load_model(tiny_model_path)[0]


@pytest.fixture(scope="module")
def evaluator(model) -> Evaluator:
    return Evaluator(model, "cpu", batch_size=8, cache_size=10_000)


class _Pipelined(Evaluator):
    @property
    def overlaps(self) -> bool:
        return True


@pytest.fixture(scope="module")
def pipelined(model) -> Evaluator:
    return _Pipelined(model, "cpu", batch_size=8, cache_size=10_000)


def _without_fullmove(fen: str) -> str:
    return fen.rsplit(" ", 1)[0]


def test_perft() -> None:
    perft = json.loads((TESTS / "data" / "perft.json").read_text(encoding="utf-8"))
    for position in perft["positions"]:
        for depth, nodes in enumerate(position["nodes"], start=1):
            assert native.perft(position["fen"], depth) == nodes, (position["name"], depth)


def test_moves_and_fens_match_python_chess(random_positions) -> None:
    for board in random_positions:
        fen = board.fen()
        moves = native.legal_moves(fen)
        assert len(moves) == len(set(moves))
        assert set(moves) == set(board.legal_moves), fen
        for move in moves[:6]:
            after = board.copy(stack=False)
            after.push(move)
            assert _without_fullmove(native.fen_after(fen, [move])) == _without_fullmove(
                after.fen()
            )


def test_bad_fens_are_rejected() -> None:
    with pytest.raises(ValueError):
        native.legal_moves("not a fen")
    with pytest.raises(ValueError):
        native.legal_moves("8/8/8/8/8/8/8/8 w - - 0 1")  # no kings


@pytest.mark.parametrize("history", [0, 7])
def test_planes_and_game_ends_match_python(history: int) -> None:
    stub = SimpleNamespace(history=history, cache_size=0, overlaps=False)
    search = NativeMCTS(stub, batch=4)  # type: ignore[arg-type]
    rng = random.Random(11)
    shuffles = ["g1f3", "g8f6", "f3g1", "f6g8"]
    ends = 0
    for game in range(40):
        board = chess.Board()
        for ply in range(120):
            moves = list(board.legal_moves)
            if not moves:
                break
            if game % 4 == 0 and ply < 12:  # walk into repetitions
                move = chess.Move.from_uci(shuffles[ply % 4])
            else:
                move = rng.choice(moves)
            board.push(move)
            since = min(rng.choice([0, 0, 4, 6, 12]), len(board.move_stack))
            planes, over = search.probe(board, since)
            assert np.array_equal(planes, encode_board(board, history)), board.fen()
            assert over == terminal_value(board, legal_moves(board), since), board.fen()
            if over is not None:
                ends += 1
                break
    assert ends >= 10


def test_search_returns_legal_moves(evaluator, random_positions) -> None:
    mcts = NativeMCTS(evaluator, batch=8)
    rng = random.Random(7)
    boards = [b for b in rng.sample(random_positions, 60) if not b.is_game_over()][:30]
    for board in boards:
        mcts.reset()
        result = mcts.search(board, SearchLimits(nodes=48))
        assert result.best is not None
        assert {line.move for line in result.lines} == set(board.legal_moves)
        assert result.nodes <= 48
        assert mcts.check_tree() == 0
        replay = board.copy()
        for move in result.best.pv:
            assert move in replay.legal_moves
            replay.push(move)


def test_matches_the_python_search(evaluator) -> None:
    """Same tree statistics as MCTS up to the float16 priors: the same best move and close
    visit counts."""
    for fen in [
        chess.STARTING_FEN,
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    ]:
        results = []
        for cls in (MCTS, NativeMCTS):
            evaluator.clear()
            mcts = cls(evaluator, batch=8, c_puct=1.2, policy_temperature=1.6, draw_score=0.15)
            results.append(mcts.search(chess.Board(fen), SearchLimits(nodes=400)))
        python, c = ({line.move: line for line in r.lines} for r in results)
        assert results[0].best.move == results[1].best.move
        for move, line in python.items():
            assert abs(line.visits - c[move].visits) <= max(3, 0.05 * line.visits)
            assert line.prior == pytest.approx(c[move].prior, abs=2e-3)


@pytest.mark.parametrize(("fen", "mate"), MATE_IN_ONE)
@pytest.mark.parametrize("piped", [False, True])
def test_finds_mate_in_one(evaluator, pipelined, fen: str, mate: str, piped: bool) -> None:
    mcts = NativeMCTS(pipelined if piped else evaluator, batch=16)
    board = chess.Board(fen)
    assert chess.Move.from_uci(mate) in board.legal_moves
    result = mcts.search(board, SearchLimits(nodes=600))
    board.push(result.best.move)  # any mate will do (b7b8r mates too)
    assert board.is_checkmate() and result.best.mate == 1


def test_game_over_root_gives_no_move(evaluator) -> None:
    board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    result = NativeMCTS(evaluator).search(board, SearchLimits(10))
    assert result.best is None and result.lines == []


def test_threefold_in_the_tree_is_a_draw(evaluator) -> None:
    board = chess.Board()
    for move in ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"]:
        board.push_uci(move)
    result = NativeMCTS(evaluator, batch=4).search(board, SearchLimits(nodes=200))
    back = next(line for line in result.lines if line.move.uci() == "f6g8")
    assert back.visits > 0
    assert back.q == pytest.approx(0.0) and back.wdl[1] == pytest.approx(1.0)


def test_tree_is_reused_for_the_next_move(evaluator) -> None:
    mcts = NativeMCTS(evaluator, batch=8)
    board = chess.Board()
    first = mcts.search(board, SearchLimits(nodes=300))
    assert first.tree_reused == 0
    best = first.best
    assert best is not None and len(best.pv) >= 2
    board.push(best.pv[0])
    board.push(best.pv[1])
    second = mcts.search(board, SearchLimits(nodes=400))
    assert second.tree_reused > 1
    assert second.nodes <= 400
    assert mcts.check_tree() == 0
    again = mcts.search(board, SearchLimits(nodes=500))  # same position: same tree
    assert again.tree_reused == second.nodes
    other = mcts.search(chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"), SearchLimits(50))
    assert other.tree_reused == 0


def test_infinite_search_runs_until_stopped(pipelined) -> None:
    stop = threading.Event()
    out = {}
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    mcts = NativeMCTS(pipelined, batch=8)
    worker = threading.Thread(
        target=lambda: out.setdefault(
            "r", mcts.search(board, SearchLimits(infinite=True), stop=stop)
        )
    )
    worker.start()
    time.sleep(0.3)
    assert worker.is_alive()
    stop.set()
    worker.join(5)
    assert not worker.is_alive()
    assert out["r"].best.move.uci() == "a1a8"
    assert mcts.check_tree() == 0


def test_time_limit_and_searchmoves(pipelined) -> None:
    started = time.monotonic()
    mcts = NativeMCTS(pipelined, batch=8)
    result = mcts.search(
        chess.Board(),
        SearchLimits(deadline=time.monotonic() + 0.3),
        searchmoves=[chess.Move.from_uci("a2a3")],
    )
    assert time.monotonic() - started < 1.0
    assert [line.move.uci() for line in result.lines] == ["a2a3"]
    assert mcts.check_tree() == 0


def test_tablebases_in_the_tree_and_at_the_root(evaluator) -> None:
    tb = Tablebase.open(FIXTURES / "syzygy")
    assert tb is not None
    mcts = NativeMCTS(evaluator, batch=8, tablebase=tb)
    board = chess.Board("8/8/8/4k3/8/3p4/8/R3K3 w - - 0 1")  # captures reach KRvK
    tb.hits = 0
    result = mcts.search(board, SearchLimits(nodes=400))
    assert tb.hits > 0 and result.best is not None
    assert mcts.check_tree() == 0
    board = chess.Board("8/8/8/8/3k4/8/3KP3/8 b - - 0 1")
    mcts.reset()
    result = mcts.search(board, SearchLimits(nodes=60))
    board.push(result.best.move)
    assert tb.wdl(board) == DRAW
    board = chess.Board("8/8/8/8/8/2k5/8/KQ6 w - - 0 1")
    result = mcts.search(board, SearchLimits(nodes=50))
    board.push(result.best.move)
    assert tb.wdl(board) == LOSS


def test_make_search_follows_the_config(evaluator) -> None:
    assert type(make_search(evaluator, SearchConfig())) is NativeMCTS
    assert type(make_search(evaluator, SearchConfig(native=False))) is MCTS
