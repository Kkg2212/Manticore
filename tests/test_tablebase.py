"""Syzygy tablebases, contempt and two-fold repetition in the search."""

from __future__ import annotations

import time

import chess
import pytest

from conftest import FIXTURES
from manticore.engine.evaluator import Evaluator
from manticore.engine.mcts import MCTS, SearchLimits, repeated_within, terminal_value
from manticore.engine.tablebase import DRAW, LOSS, WIN, Tablebase
from manticore.model.checkpoint import load_model
from test_mcts import check_tree
from test_uci import TIMEOUT, UciProcess, bestmove, engine_argv

TABLES = FIXTURES / "syzygy"  # KQvK, KRvK and KPvK only


@pytest.fixture(scope="module")
def tb() -> Tablebase:
    tables = Tablebase.open(TABLES)
    assert tables is not None
    return tables


@pytest.fixture(scope="module")
def evaluator(tiny_model_path) -> Evaluator:
    model, _ = load_model(tiny_model_path)
    return Evaluator(model, "cpu", batch_size=8, cache_size=10_000)


def test_open_needs_a_folder_with_tables(tmp_path) -> None:
    assert Tablebase.open("") is None
    assert Tablebase.open(tmp_path / "missing") is None
    assert Tablebase.open(tmp_path) is None


def test_wdl(tb) -> None:
    assert tb.wdl(chess.Board("8/8/8/8/8/2k5/8/KQ6 w - - 0 1")) == WIN
    assert tb.wdl(chess.Board("8/8/8/8/8/2k5/8/KQ6 b - - 0 1")) == LOSS
    assert tb.wdl(chess.Board("8/8/8/4k3/8/8/4P3/4K3 w - - 0 1")) == DRAW
    assert tb.wdl(chess.Board("8/8/8/4k3/8/3p4/8/R3K3 w - - 0 1")) is None  # no KRvKP


def test_covers(tb) -> None:
    assert tb.covers(chess.Board("8/8/8/8/8/2k5/8/KQ6 w - - 0 1"))
    assert not tb.covers(chess.Board())
    assert not tb.covers(chess.Board("4k3/8/8/8/8/8/8/R3K3 w Q - 0 1"))  # castling rights


def test_root_takes_a_mate_and_keeps_wins(tb) -> None:
    choice = tb.root(chess.Board("k7/8/1K6/8/8/8/8/2Q5 w - - 0 1"))
    assert choice is not None and choice.move == chess.Move.from_uci("c1c8")
    board = chess.Board("8/8/8/8/8/2k5/8/KQ6 w - - 0 1")
    for _ in range(12):  # play the tables' moves for white: never a draw, ends in mate
        if board.is_game_over():
            break
        choice = tb.root(board)
        assert choice is not None and choice.move is not None and choice.result == WIN
        board.push(choice.move)
        assert not board.is_stalemate()
        if board.is_game_over():
            break
        board.push(next(iter(board.legal_moves)))
    assert tb.wdl(board) in (LOSS, None) or board.is_checkmate()


def test_root_keeps_only_drawing_moves(tb) -> None:
    board = chess.Board("8/8/8/8/3k4/8/3KP3/8 b - - 0 1")
    choice = tb.root(board)
    assert choice is not None and choice.move is None and choice.result == DRAW
    assert choice.allowed
    for move in choice.allowed:
        board.push(move)
        assert tb.wdl(board) == DRAW
        board.pop()
    assert len(choice.allowed) < board.legal_moves.count()


def test_root_returns_none_without_the_table(tb) -> None:
    assert tb.root(chess.Board("8/8/8/4k3/8/3p4/8/R3K3 w - - 0 1")) is None


def test_search_plays_the_tablebase_win(evaluator, tb) -> None:
    board = chess.Board("8/8/8/8/8/2k5/8/KQ6 w - - 0 1")
    result = MCTS(evaluator, tablebase=tb).search(board, SearchLimits(nodes=50))
    assert result.best is not None and result.best.q == 1.0 and result.best.mate is None
    board.push(result.best.move)
    assert tb.wdl(board) == LOSS


def test_search_avoids_losing_moves(evaluator, tb) -> None:
    board = chess.Board("8/8/8/8/3k4/8/3KP3/8 b - - 0 1")
    mcts = MCTS(evaluator, batch=4, tablebase=tb)
    result = mcts.search(board, SearchLimits(nodes=60))
    assert result.best is not None
    board.push(result.best.move)
    assert tb.wdl(board) == DRAW


def test_leaves_are_scored_by_the_tables(evaluator, tb) -> None:
    # KRvKP has no table here, but captures of the pawn reach KRvK, which does.
    board = chess.Board("8/8/8/4k3/8/3p4/8/R3K3 w - - 0 1")
    tb.hits = 0
    mcts = MCTS(evaluator, batch=8, tablebase=tb)
    mcts.search(board, SearchLimits(nodes=400))
    check_tree(mcts.root)
    assert tb.hits > 0
    assert any(child is not None and child.tb for child in _nodes(mcts.root))


def _nodes(node):
    for child in node.children:
        if child is not None:
            yield child
            if child.terminal is None:
                yield from _nodes(child)


def test_repeated_within_leaves_the_board_alone() -> None:
    board = chess.Board()
    for move in ["g1f3", "g8f6", "f3g1", "f6g8"]:
        board.push_uci(move)
    stack = list(board.move_stack)
    assert repeated_within(board, 4)
    assert not repeated_within(board, 3)
    assert board.move_stack == stack and board.board_fen() == chess.STARTING_BOARD_FEN
    moves = list(board.legal_moves)
    assert terminal_value(board, moves) is None  # only twofold in the game
    assert terminal_value(board, moves, since=4) == (0.0, 1.0)
    assert terminal_value(board, moves, since=3) is None


def test_contempt_scores_draws_against_the_root_side(evaluator) -> None:
    mcts = MCTS(evaluator, draw_score=0.2)
    mcts._root_turn = chess.WHITE
    mcts.contempt = 0.1
    assert mcts._leaf((0.0, 1.0), chess.WHITE) == (-0.1, 1.0)
    assert mcts._leaf((0.0, 1.0), chess.BLACK) == (0.1, 1.0)
    assert mcts._leaf((-1.0, 0.0), chess.WHITE) == (-1.0, 0.0)


def test_contempt_follows_the_root_value(evaluator) -> None:
    mcts = MCTS(evaluator, batch=8, draw_score=0.2, twofold_draw=True)
    mcts.search(chess.Board(), SearchLimits(nodes=100))
    q = mcts.root.q if mcts.root is not None else 0.0
    assert 0.0 <= mcts.contempt <= 0.2
    if q <= 0:
        assert mcts.contempt == 0.0


def test_twofold_search_keeps_the_tree_consistent(evaluator) -> None:
    board = chess.Board()
    for move in ["g1f3", "g8f6", "f3g1", "f6g8"]:
        board.push_uci(move)
    mcts = MCTS(evaluator, batch=8, draw_score=0.15, twofold_draw=True)
    mcts.search(board, SearchLimits(nodes=300))
    check_tree(mcts.root)


def test_tree_is_not_reused_for_the_other_side(evaluator) -> None:
    mcts = MCTS(evaluator, batch=8)
    board = chess.Board()
    mcts.search(board, SearchLimits(nodes=50))
    board.push(mcts.root.moves[0])
    result = mcts.search(board, SearchLimits(nodes=50))
    assert result.tree_reused == 0


def test_uci_syzygy_option(tiny_model_path) -> None:
    proc = UciProcess(engine_argv(tiny_model_path), cwd=FIXTURES.parent.parent)
    try:
        deadline = time.monotonic() + TIMEOUT
        proc.send("uci")
        lines = proc.wait_for(lambda line: line == "uciok", deadline)
        assert any(line.startswith("option name SyzygyPath type string") for line in lines)
        proc.send(
            f"setoption name SyzygyPath value {TABLES}",
            "position fen 8/8/8/8/8/2k5/8/KQ6 w - - 0 1",
            "go nodes 20",
        )
        move, _ = bestmove(proc, deadline)
        board = chess.Board("8/8/8/8/8/2k5/8/KQ6 w - - 0 1")
        board.push_uci(move)
        tables = Tablebase.open(TABLES)
        assert tables is not None and tables.wdl(board) == LOSS
    finally:
        proc.quit()
