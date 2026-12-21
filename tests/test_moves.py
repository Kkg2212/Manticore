"""Policy indices: geometry, round trips, legal masks and colour symmetry."""

from __future__ import annotations

import json
from pathlib import Path

import chess
import numpy as np
import pytest

from manticore.prep.moves import (
    POLICY_SIZE,
    VALID_INDICES,
    encode_move,
    index_to_move,
    legal_indices,
    legal_mask,
    mirror_move,
    move_to_index,
)

PERFT = json.loads((Path(__file__).parent / "data" / "perft.json").read_text())["positions"]


def check_board(board: chess.Board) -> None:
    """Every legal move maps to a unique index that decodes back to exactly that move."""
    moves = list(board.legal_moves)
    indices = legal_indices(board)
    assert len(set(indices.tolist())) == len(moves), board.fen()
    for move, index in zip(moves, indices, strict=True):
        assert 0 <= index < POLICY_SIZE
        assert move_to_index(board, move) == index
        assert index_to_move(board, int(index)) == move, (board.fen(), move.uci())
    mask = legal_mask(board)
    assert mask.sum() == board.legal_moves.count(), board.fen()
    assert set(np.flatnonzero(mask).tolist()) == set(indices.tolist())


def test_policy_size() -> None:
    assert POLICY_SIZE == 8 * 8 * 73 == 4672


def test_exactly_1858_indices_stay_on_the_board() -> None:
    # 1456 queen-like + 336 knight + 66 underpromotion moves (the same count as Lc0's policy).
    assert len(VALID_INDICES) == 1858


def test_every_on_board_index_round_trips() -> None:
    # An empty board has no pawns, so nothing decodes as a queen promotion.
    board = chess.Board(None)
    for index in VALID_INDICES:
        move = index_to_move(board, int(index))
        assert encode_move(move.from_square, move.to_square, move.promotion) == index


def test_off_board_and_out_of_range_indices_are_rejected() -> None:
    board = chess.Board()
    off_board = np.setdiff1d(np.arange(POLICY_SIZE), VALID_INDICES)
    assert len(off_board) == POLICY_SIZE - 1858
    for index in [*off_board.tolist(), -1, POLICY_SIZE]:
        with pytest.raises(ValueError):
            index_to_move(board, index)


@pytest.mark.parametrize("position", PERFT, ids=[p["name"] for p in PERFT])
def test_perft_positions_round_trip(position: dict) -> None:
    board = chess.Board(position["fen"])
    for start in (board, board.mirror()):
        check_board(start)
        for move in list(start.legal_moves):
            start.push(move)
            check_board(start)
            start.pop()


def test_real_game_positions_round_trip(real_positions: list[chess.Board]) -> None:
    assert len(real_positions) == 1000
    for board in real_positions:
        check_board(board)


def test_random_play_positions_round_trip(random_positions: list[chess.Board]) -> None:
    promotions = set()
    for board in random_positions:
        check_board(board)
        promotions.update(m.promotion for m in board.legal_moves if m.promotion)
    assert promotions == {chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN}


def test_all_promotions_for_both_colours() -> None:
    white = chess.Board("2n1n3/3P4/8/8/8/8/8/k5K1 w - - 0 1")
    black = white.mirror()
    seen = set()
    for piece in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        for target in (chess.C8, chess.D8, chess.E8):
            move = chess.Move(chess.D7, target, piece)
            assert white.is_legal(move)
            index = move_to_index(white, move)
            assert move_to_index(black, mirror_move(move)) == index
            assert index_to_move(white, index) == move
            assert index_to_move(black, index) == mirror_move(move)
            seen.add(index)
    assert len(seen) == 12


def test_queen_promotions_share_the_queen_like_planes() -> None:
    board = chess.Board("8/3P4/8/8/8/8/8/k5K1 w - - 0 1")
    push = chess.Move(chess.D7, chess.D8, chess.QUEEN)
    index = move_to_index(board, push)
    assert index == encode_move(chess.D7, chess.D8)
    assert index_to_move(board, index) == push
    # The same index from a rook is just a rook move.
    rook = chess.Board("8/3R4/8/8/8/8/8/k5K1 w - - 0 1")
    assert index_to_move(rook, index) == chess.Move(chess.D7, chess.D8)


def test_castling_and_en_passant() -> None:
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    twin = board.mirror()
    for uci in ("e1g1", "e1c1"):
        move = chess.Move.from_uci(uci)
        assert board.is_castling(move)
        assert move_to_index(board, move) == move_to_index(twin, mirror_move(move))
    check_board(board)
    check_board(twin)

    ep = chess.Board("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3")
    capture = chess.Move.from_uci("e5f6")
    assert ep.is_en_passant(capture)
    assert move_to_index(ep, capture) == encode_move(chess.E5, chess.F6)
    check_board(ep)
    check_board(ep.mirror())


@pytest.mark.parametrize(
    "move",
    [
        chess.Move(chess.A1, chess.H3),
        chess.Move(chess.A2, chess.A3, chess.QUEEN),
        chess.Move(chess.B7, chess.B8, chess.KING),
        chess.Move(chess.B6, chess.B7, chess.KNIGHT),
        chess.Move.null(),
    ],
    ids=[
        "not-queen-or-knight",
        "queen-promo-off-rank",
        "king-promo",
        "underpromo-off-rank",
        "null",
    ],
)
def test_unencodable_moves_raise(move: chess.Move) -> None:
    with pytest.raises(ValueError):
        move_to_index(chess.Board(), move)


def test_colour_mirrored_twins_share_indices_and_masks(real_positions: list[chess.Board]) -> None:
    for board in real_positions:
        twin = board.mirror()
        assert np.array_equal(legal_mask(board), legal_mask(twin)), board.fen()
        for move in board.legal_moves:
            assert move_to_index(board, move) == move_to_index(twin, mirror_move(move))
