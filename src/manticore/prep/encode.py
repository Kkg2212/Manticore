"""Board -> compact record -> input planes.

Everything is encoded from the side to move's point of view: when black is to move the
board is mirrored vertically and the colours are swapped, so "our" pieces are always the
mover's and row 0 is always the mover's first rank. A position and its colour-mirrored twin
therefore encode identically, apart from the side-to-move plane and field.

Record (one per position in which a move was played, 78 bytes):
  pieces      64 piece codes: 0 empty, 1-6 our P N B R Q K, 7-12 their P N B R Q K
  stm_white   1 if white is to move
  castling    bit 0 our O-O, bit 1 our O-O-O, bit 2 their O-O, bit 3 their O-O-O
  ep_file     file of the en-passant square if a capture there is legal, else 8
  halfmove    fifty-move counter, capped at 255
  repetition  earlier occurrences of this position in the game, capped at 2
  move        policy index of the move played (see moves.py)
  result      game result for the mover: 0 loss, 1 draw, 2 win
  player      mover's player index, 0 = generic/unknown
  rating      mover's rating bucket (see rating_bucket)
  ply         plies played before this position
  source      source id

Planes for ``history_plies = H``, each 8x8 with rows as ranks seen from the mover's side:
12 piece planes for the current position and for each of the H previous ones, then
side-to-move-is-white, 4 castling, en-passant square, one repetition>=1 plane per position,
halfmove/100 and all ones: 13 * (H + 1) + 8 planes, 21 when H = 0. History positions are
drawn from the current mover's point of view and are all zero before the game start.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable
from dataclasses import dataclass

import chess
import numpy as np

from manticore.prep.moves import move_to_index

MAX_HISTORY = 7
NO_EP = 8
MAX_RATING_BUCKET = 40

RECORD_DTYPE = np.dtype(
    [
        ("pieces", np.uint8, (64,)),
        ("stm_white", np.uint8),
        ("castling", np.uint8),
        ("ep_file", np.uint8),
        ("halfmove", np.uint8),
        ("repetition", np.uint8),
        ("move", np.uint16),
        ("result", np.uint8),
        ("player", np.uint16),
        ("rating", np.uint8),
        ("ply", np.uint16),
        ("source", np.uint8),
    ]
)
_SCALAR_FIELDS = RECORD_DTYPE.names[1:]
_CODES = np.arange(1, 13, dtype=np.uint8)
_WINNERS = {"1-0": chess.WHITE, "0-1": chess.BLACK, "1/2-1/2": None}
# Rook squares that carry castling rights: (our O-O, our O-O-O, their O-O, their O-O-O).
_CASTLING_SQUARES = {
    chess.WHITE: (chess.BB_H1, chess.BB_A1, chess.BB_H8, chess.BB_A8),
    chess.BLACK: (chess.BB_H8, chess.BB_A8, chess.BB_H1, chess.BB_A1),
}


@dataclass(frozen=True)
class PlaneLayout:
    """Where each feature sits in the plane stack for a given history length."""

    history_plies: int = 0

    def __post_init__(self) -> None:
        if not 0 <= self.history_plies <= MAX_HISTORY:
            raise ValueError(f"history_plies must be in 0..{MAX_HISTORY}, got {self.history_plies}")

    @property
    def positions(self) -> int:
        return self.history_plies + 1

    def pieces(self, k: int = 0) -> slice:
        """The 12 piece planes of the position ``k`` plies back (0 = current)."""
        return slice(12 * k, 12 * k + 12)

    @property
    def stm(self) -> int:
        return 12 * self.positions

    @property
    def castling(self) -> slice:
        return slice(self.stm + 1, self.stm + 5)

    @property
    def ep(self) -> int:
        return self.stm + 5

    def repetition(self, k: int = 0) -> int:
        return self.stm + 6 + k

    @property
    def halfmove(self) -> int:
        return self.stm + 6 + self.positions

    @property
    def ones(self) -> int:
        return self.halfmove + 1

    @property
    def total(self) -> int:
        return self.ones + 1


def num_planes(history_plies: int = 0) -> int:
    """Number of input planes for a given history length."""
    return PlaneLayout(history_plies).total


def result_for_mover(result: str, mover: chess.Color) -> int:
    """Map a PGN result to 0 (loss), 1 (draw) or 2 (win) for ``mover``."""
    if result not in _WINNERS:
        raise ValueError(f"unknown game result {result!r}")
    winner = _WINNERS[result]
    if winner is None:
        return 1
    return 2 if winner == mover else 0


def rating_bucket(rating: int | None) -> int:
    """0 for an unknown rating, otherwise ``rating // 100`` clamped to 1..40.

    So bucket 24 covers 2400-2499.
    """
    if rating is None or rating <= 0:
        return 0
    return max(1, min(MAX_RATING_BUCKET, rating // 100))


def position_key(board: chess.Board) -> Hashable:
    """Key that is equal exactly when two positions count as the same for repetitions."""
    ep = board.ep_square if board.has_legal_en_passant() else None
    return (
        board.pawns,
        board.knights,
        board.bishops,
        board.rooks,
        board.queens,
        board.kings,
        board.occupied_co[chess.WHITE],
        board.occupied_co[chess.BLACK],
        board.turn,
        board.clean_castling_rights(),
        ep,
    )


def repetition_count(board: chess.Board) -> int:
    """How often the current position occurred earlier in the game (0, 1, or 2 for 2+)."""
    if not board.is_repetition(2):
        return 0
    return 2 if board.is_repetition(3) else 1


def _bitboards(board: chess.Board, perspective: chess.Color) -> list[int]:
    """12 unflipped piece bitboards: ``perspective``'s P N B R Q K, then the other side's."""
    ours = board.occupied_co[perspective]
    theirs = board.occupied_co[not perspective]
    kinds = (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings)
    return [k & ours for k in kinds] + [k & theirs for k in kinds]


def _unpack(bitboards: list[list[int]], flip: np.ndarray | bool) -> np.ndarray:
    """(n, 12) bitboards -> (n, 12, 64) uint8 bits, mirrored vertically where ``flip`` is set."""
    bbs = np.array(bitboards, dtype="<u8")
    flip = np.broadcast_to(np.asarray(flip, dtype=bool), bbs.shape[:1])
    # Reversing the eight bytes of a bitboard reverses its ranks.
    bbs[flip] = bbs[flip].byteswap()
    return np.unpackbits(bbs.view(np.uint8), bitorder="little").reshape(len(bbs), 12, 64)


def _castling_bits(board: chess.Board) -> int:
    rights = board.clean_castling_rights()
    bits = 0
    for bit, square in enumerate(_CASTLING_SQUARES[board.turn]):
        if rights & square:
            bits |= 1 << bit
    return bits


def _ep_file(board: chess.Board) -> int:
    if board.ep_square is not None and board.has_legal_en_passant():
        return chess.square_file(board.ep_square)
    return NO_EP


def _row(
    board: chess.Board,
    move: chess.Move,
    repetition: int,
    result: int,
    player: int,
    rating: int,
    source: int,
) -> tuple[int, ...]:
    """Scalar record fields, in ``_SCALAR_FIELDS`` order."""
    return (
        int(board.turn == chess.WHITE),
        _castling_bits(board),
        _ep_file(board),
        min(board.halfmove_clock, 255),
        min(repetition, 2),
        move_to_index(board, move),
        result,
        player,
        rating,
        min(board.ply(), 65535),
        source,
    )


def _assemble(rows: list[tuple[int, ...]], bitboards: list[list[int]]) -> np.ndarray:
    out = np.zeros(len(rows), dtype=RECORD_DTYPE)
    if not rows:
        return out
    for name, column in zip(_SCALAR_FIELDS, zip(*rows, strict=True), strict=True):
        out[name] = column
    bits = _unpack(bitboards, out["stm_white"] == 0)
    out["pieces"] = (bits * _CODES[None, :, None]).sum(axis=1, dtype=np.uint8)
    return out


def encode_record(
    board: chess.Board,
    move: chess.Move,
    *,
    result: str,
    player: int = 0,
    rating: int | None = None,
    source: int = 0,
    repetition: int | None = None,
) -> np.void:
    """Record for ``move`` played in ``board``.

    ``repetition`` defaults to what the board's move stack says. Prefer :func:`encode_game`
    for whole games; it is faster and counts repetitions in one pass.
    """
    if not board.is_legal(move):
        raise ValueError(f"illegal move {move.uci()} in {board.fen()}")
    rep = repetition_count(board) if repetition is None else repetition
    row = _row(
        board,
        move,
        rep,
        result_for_mover(result, board.turn),
        player,
        rating_bucket(rating),
        source,
    )
    return _assemble([row], [_bitboards(board, board.turn)])[0]


def encode_game(
    moves: Iterable[chess.Move],
    result: str,
    *,
    board: chess.Board | None = None,
    players: tuple[int, int] = (0, 0),
    ratings: tuple[int | None, int | None] = (None, None),
    source: int = 0,
) -> np.ndarray:
    """Records for every position of a game in which a move was played.

    ``players`` and ``ratings`` are (white, black). ``board`` is the starting position
    (default: the standard one); it is copied, not modified, and any moves already on its
    stack count towards repetitions. Raises ``ValueError`` on an illegal move.
    """
    board = chess.Board() if board is None else board.copy()
    seen: Counter[Hashable] = Counter()
    if board.move_stack:
        replay = board.root()
        for earlier in board.move_stack:
            seen[position_key(replay)] += 1
            replay.push(earlier)
    white_result = result_for_mover(result, chess.WHITE)
    buckets = (rating_bucket(ratings[0]), rating_bucket(ratings[1]))

    rows: list[tuple[int, ...]] = []
    bitboards: list[list[int]] = []
    for move in moves:
        if not board.is_legal(move):
            raise ValueError(f"illegal move {move.uci()} at ply {board.ply()} in {board.fen()}")
        key = position_key(board)
        side = 0 if board.turn == chess.WHITE else 1
        result_here = white_result if side == 0 else 2 - white_result
        rows.append(_row(board, move, seen[key], result_here, players[side], buckets[side], source))
        bitboards.append(_bitboards(board, board.turn))
        seen[key] += 1
        board.push(move)
    return _assemble(rows, bitboards)


def record_to_board(record: np.void | np.ndarray) -> chess.Board:
    """Rebuild the position stored in a record (without move history)."""
    rec = np.asarray(record)
    white = bool(rec["stm_white"])
    us = chess.WHITE if white else chess.BLACK
    flip = 0 if white else 56
    pieces = rec["pieces"]
    board = chess.Board(None)
    for square in np.flatnonzero(pieces):
        code = int(pieces[square])
        color = us if code <= 6 else not us
        board.set_piece_at(int(square) ^ flip, chess.Piece((code - 1) % 6 + 1, color))
    board.turn = us
    bits = int(rec["castling"])
    rights = 0
    for bit, square in enumerate(_CASTLING_SQUARES[us]):
        if bits >> bit & 1:
            rights |= square
    board.castling_rights = rights
    ep_file = int(rec["ep_file"])
    if ep_file != NO_EP:
        board.ep_square = chess.square(ep_file, 5 if white else 2)
    board.halfmove_clock = int(rec["halfmove"])
    board.fullmove_number = int(rec["ply"]) // 2 + 1
    return board


def encode_board(board: chess.Board, history_plies: int = 0) -> np.ndarray:
    """Input planes ``(C, 8, 8)`` float32 for ``board``.

    History and repetitions come from the board's move stack. This is the path the engine
    uses at inference; :func:`records_to_planes` must agree with it exactly.
    """
    layout = PlaneLayout(history_plies)
    us = board.turn
    bitboards = [_bitboards(board, us)]
    repetitions = [repetition_count(board)]
    if history_plies and board.move_stack:
        past = board.copy()
        for _ in range(history_plies):
            if not past.move_stack:
                break
            past.pop()
            bitboards.append(_bitboards(past, us))
            repetitions.append(repetition_count(past))

    out = np.zeros((layout.total, 64), dtype=np.float32)
    bits = _unpack(bitboards, us == chess.BLACK)
    for k, (planes, repetition) in enumerate(zip(bits, repetitions, strict=True)):
        out[layout.pieces(k)] = planes
        out[layout.repetition(k)] = repetition >= 1
    out[layout.stm] = us == chess.WHITE
    castling = _castling_bits(board)
    for bit in range(4):
        out[layout.castling.start + bit] = castling >> bit & 1
    ep_file = _ep_file(board)
    if ep_file != NO_EP:
        out[layout.ep, 40 + ep_file] = 1.0
    out[layout.halfmove] = min(board.halfmove_clock, 255) / 100
    out[layout.ones] = 1.0
    return out.reshape(layout.total, 8, 8)


def board_features(board: chess.Board, repeated: bool | None = None) -> tuple:
    """What :func:`encode_board` needs of a position without history, as plain Python
    values; :func:`features_to_planes` turns many at once into planes. ``repeated`` is
    ``board.is_repetition(2)`` if the caller already knows it."""
    us = board.turn
    if repeated is None:
        repeated = board.is_repetition(2)
    return (
        _bitboards(board, us),
        us == chess.WHITE,
        _castling_bits(board),
        _ep_file(board),
        min(board.halfmove_clock, 255),
        repeated,
    )


_LAYOUT0 = PlaneLayout(0)
_CASTLING_BITS = np.array([1, 2, 4, 8], dtype=np.uint8)


def features_to_planes(features: list[tuple]) -> np.ndarray:
    """``(N, 21, 8, 8)`` float32 planes for :func:`board_features` tuples; the same as
    stacking :func:`encode_board` (history 0) of each board, in one numpy pass."""
    layout = _LAYOUT0
    n = len(features)
    bitboards, white, castling, ep_file, halfmove, repeated = zip(*features, strict=True)
    white_arr = np.array(white, dtype=bool)
    out = np.zeros((n, layout.total, 64), dtype=np.float32)
    out[:, layout.pieces(0)] = _unpack(list(bitboards), ~white_arr)
    out[:, layout.repetition(0)] = np.array(repeated, dtype=np.float32)[:, None]
    out[:, layout.stm] = white_arr[:, None]
    bits = (np.array(castling, dtype=np.uint8)[:, None] & _CASTLING_BITS) != 0
    out[:, layout.castling] = bits[:, :, None]
    ep = np.array(ep_file, dtype=np.intp)
    rows = np.flatnonzero(ep != NO_EP)
    out[rows, layout.ep, 40 + ep[rows]] = 1.0
    out[:, layout.halfmove] = (np.array(halfmove, dtype=np.float64) / 100)[:, None]
    out[:, layout.ones] = 1.0
    return out.reshape(n, layout.total, 8, 8)


def _swap_sides(codes: np.ndarray) -> np.ndarray:
    """Piece codes seen from the other side: ranks mirrored, ours and theirs swapped."""
    mirrored = codes.reshape(-1, 8, 8)[:, ::-1, :].reshape(-1, 64)
    swapped = np.where(mirrored <= 6, mirrored + 6, mirrored - 6)
    return np.where(mirrored == 0, 0, swapped).astype(np.uint8)


def records_to_planes(
    records: np.ndarray | np.void, history: np.ndarray | None = None
) -> np.ndarray:
    """Expand records to ``(N, C, 8, 8)`` float32 planes.

    ``history`` is an ``(N, H)`` record array where ``history[:, k - 1]`` is the position
    ``k`` plies earlier in the same game, zero-filled before the game start (see
    :func:`history_window`).
    """
    records = np.atleast_1d(np.asarray(records))
    if records.dtype != RECORD_DTYPE:
        raise TypeError(f"expected RECORD_DTYPE records, got {records.dtype}")
    n = len(records)
    depth = 0 if history is None else history.shape[1]
    if history is not None and (history.ndim != 2 or len(history) != n):
        raise ValueError(f"history must have shape ({n}, H), got {history.shape}")
    layout = PlaneLayout(depth)

    out = np.zeros((n, layout.total, 64), dtype=np.float32)
    out[:, layout.pieces(0)] = records["pieces"][:, None, :] == _CODES[None, :, None]
    out[:, layout.repetition(0)] = (records["repetition"] >= 1)[:, None]
    for k in range(1, depth + 1):
        past = history[:, k - 1]
        pieces = past["pieces"]
        flip = past["stm_white"] != records["stm_white"]
        if flip.any():
            pieces = np.where(flip[:, None], _swap_sides(pieces), pieces)
        out[:, layout.pieces(k)] = pieces[:, None, :] == _CODES[None, :, None]
        out[:, layout.repetition(k)] = (past["repetition"] >= 1)[:, None]
    out[:, layout.stm] = records["stm_white"][:, None]
    for bit in range(4):
        out[:, layout.castling.start + bit] = ((records["castling"] >> bit) & 1)[:, None]
    ep_file = records["ep_file"].astype(np.intp)
    rows = np.flatnonzero(ep_file != NO_EP)
    out[rows, layout.ep, 40 + ep_file[rows]] = 1.0
    out[:, layout.halfmove] = (records["halfmove"] / 100)[:, None]
    out[:, layout.ones] = 1.0
    return out.reshape(n, layout.total, 8, 8)


def history_window(records: np.ndarray, history_plies: int) -> np.ndarray:
    """``(N, history_plies)`` history for the records of one game, in ply order.

    The records must be consecutive positions of a single game; slots before its first
    position are zero records, which expand to empty planes.
    """
    PlaneLayout(history_plies)
    n = len(records)
    out = np.zeros((n, history_plies), dtype=RECORD_DTYPE)
    for k in range(1, min(history_plies, n - 1) + 1):
        out[k:, k - 1] = records[: n - k]
    return out
