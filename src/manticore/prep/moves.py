"""Moves <-> AlphaZero-style policy indices (8x8x73 = 4672).

Moves are always expressed from the side to move's point of view: when black is to move,
both squares are mirrored vertically first, so the same plane means the same thing for
either colour.

``index = plane * 64 + from_square``, which is the order a (73, 8, 8) policy tensor has
after flattening when rows are ranks (row 0 = the mover's first rank) and columns are files.

Planes:
  0-55   queen-like moves, ``direction * 7 + (distance - 1)``, directions N NE E SE S SW W NW.
         Queen promotions and castling (king moves two squares) live here too.
  56-63  knight moves.
  64-72  underpromotions, ``64 + (file_delta + 1) * 3 + piece`` with piece N=0, B=1, R=2.

Only 1858 of the 4672 indices describe a move that stays on the board.
"""

from __future__ import annotations

import chess
import numpy as np

POLICY_PLANES = 73
POLICY_SIZE = 64 * POLICY_PLANES

QUEEN_DIRECTIONS = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))
KNIGHT_JUMPS = ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2))
UNDERPROMOTIONS = (chess.KNIGHT, chess.BISHOP, chess.ROOK)

_KNIGHT_BASE = 56
_UNDERPROMOTION_BASE = 64


def _offset(square: int, file_delta: int, rank_delta: int) -> int | None:
    """Square reached from ``square`` by the given step, or None if it leaves the board."""
    file, rank = square % 8 + file_delta, square // 8 + rank_delta
    return rank * 8 + file if 0 <= file < 8 and 0 <= rank < 8 else None


def _build_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Lookup tables for the white-to-move frame.

    Returns ``(by_squares, from_sq, to_sq, promotion)``: ``by_squares[from, to]`` is the index
    of a queen-like or knight move (-1 if none), and the other three decode an index; ``to_sq``
    is -1 where the move would leave the board.
    """
    by_squares = np.full((64, 64), -1, dtype=np.int16)
    from_sq = np.tile(np.arange(64, dtype=np.int8), POLICY_PLANES)
    to_sq = np.full(POLICY_SIZE, -1, dtype=np.int8)
    promotion = np.zeros(POLICY_SIZE, dtype=np.int8)

    for square in range(64):
        for d, (df, dr) in enumerate(QUEEN_DIRECTIONS):
            for distance in range(1, 8):
                index = (d * 7 + distance - 1) * 64 + square
                to = _offset(square, df * distance, dr * distance)
                if to is not None:
                    by_squares[square, to] = index
                    to_sq[index] = to
        for k, (df, dr) in enumerate(KNIGHT_JUMPS):
            index = (_KNIGHT_BASE + k) * 64 + square
            to = _offset(square, df, dr)
            if to is not None:
                by_squares[square, to] = index
                to_sq[index] = to
        if square // 8 == 6:
            for d, df in enumerate((-1, 0, 1)):
                to = _offset(square, df, 1)
                if to is None:
                    continue
                for p, piece in enumerate(UNDERPROMOTIONS):
                    index = (_UNDERPROMOTION_BASE + d * 3 + p) * 64 + square
                    to_sq[index] = to
                    promotion[index] = piece
    return by_squares, from_sq, to_sq, promotion


_BY_SQUARES, _FROM_SQ, _TO_SQ, _PROMOTION = _build_tables()
VALID_INDICES = np.flatnonzero(_TO_SQ >= 0)


def mirror_move(move: chess.Move) -> chess.Move:
    """The same move seen from the other side of the board (ranks flipped)."""
    return chess.Move(
        chess.square_mirror(move.from_square),
        chess.square_mirror(move.to_square),
        move.promotion,
    )


def encode_move(from_square: int, to_square: int, promotion: int | None = None) -> int:
    """Policy index of a move already expressed in the white-to-move frame."""
    rank_from, rank_to = from_square >> 3, to_square >> 3
    file_delta = (to_square & 7) - (from_square & 7)
    is_promotion_step = rank_from == 6 and rank_to == 7 and -1 <= file_delta <= 1
    if promotion is None or promotion == chess.QUEEN:
        if promotion == chess.QUEEN and not is_promotion_step:
            raise ValueError("queen promotion must go from the 7th to the 8th rank")
        index = int(_BY_SQUARES[from_square, to_square])
        if index < 0:
            raise ValueError(
                f"{chess.square_name(from_square)}{chess.square_name(to_square)} is neither "
                "a queen-like nor a knight move"
            )
        return index
    if promotion not in UNDERPROMOTIONS or not is_promotion_step:
        raise ValueError(f"cannot encode promotion to {promotion!r} on that move")
    plane = _UNDERPROMOTION_BASE + (file_delta + 1) * 3 + UNDERPROMOTIONS.index(promotion)
    return plane * 64 + from_square


def move_to_index(board: chess.Board, move: chess.Move) -> int:
    """Policy index of ``move`` played by the side to move in ``board``."""
    if not move:
        raise ValueError("null moves have no policy index")
    from_square, to_square = move.from_square, move.to_square
    if board.turn == chess.BLACK:
        from_square ^= 56
        to_square ^= 56
    return encode_move(from_square, to_square, move.promotion)


def index_to_move(board: chess.Board, index: int) -> chess.Move:
    """The move a policy index stands for in ``board``.

    Raises ``ValueError`` if the index points off the board. The move is not checked for
    legality; use :func:`legal_mask` or ``board.is_legal`` for that.
    """
    if not 0 <= index < POLICY_SIZE:
        raise ValueError(f"policy index {index} out of range")
    to_square = int(_TO_SQ[index])
    if to_square < 0:
        raise ValueError(f"policy index {index} does not describe an on-board move")
    from_square = int(_FROM_SQ[index])
    promotion = int(_PROMOTION[index]) or None
    queen_like_to_last_rank = index < _KNIGHT_BASE * 64 and to_square >> 3 == 7
    if board.turn == chess.BLACK:
        from_square ^= 56
        to_square ^= 56
    if queen_like_to_last_rank and board.piece_type_at(from_square) == chess.PAWN:
        if board.color_at(from_square) == board.turn:
            promotion = chess.QUEEN
    return chess.Move(from_square, to_square, promotion)


def legal_indices(board: chess.Board, moves: list[chess.Move] | None = None) -> np.ndarray:
    """Policy indices of ``moves`` (default: all legal moves, in python-chess order)."""
    if moves is None:
        moves = list(board.legal_moves)
    return move_indices(moves, board.turn)


def move_indices(moves: list[chess.Move], turn: chess.Color) -> np.ndarray:
    """Policy indices of moves played by ``turn`` (no legality check)."""
    flip = 56 if turn == chess.BLACK else 0
    out = np.empty(len(moves), dtype=np.int64)
    for i, move in enumerate(moves):
        promotion = move.promotion
        if promotion is None or promotion == chess.QUEEN:
            out[i] = _BY_SQUARES[move.from_square ^ flip, move.to_square ^ flip]
        else:
            out[i] = encode_move(move.from_square ^ flip, move.to_square ^ flip, promotion)
    if len(out) and out.min() < 0:
        raise ValueError("a move could not be encoded")
    return out


def legal_mask(board: chess.Board) -> np.ndarray:
    """Boolean mask over the 4672 policy indices, True for every legal move."""
    mask = np.zeros(POLICY_SIZE, dtype=bool)
    mask[legal_indices(board)] = True
    return mask
