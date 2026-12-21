"""Records and input planes: perspective, round trips and agreement of the two encoding paths."""

from __future__ import annotations

import chess
import chess.pgn
import numpy as np
import pytest

from manticore.prep.encode import (
    MAX_HISTORY,
    NO_EP,
    RECORD_DTYPE,
    PlaneLayout,
    encode_board,
    encode_game,
    encode_record,
    history_window,
    num_planes,
    rating_bucket,
    record_to_board,
    records_to_planes,
    repetition_count,
    result_for_mover,
)
from manticore.prep.moves import mirror_move, move_to_index

# Knights out and back twice, then once more: the start position occurs three times.
SHUFFLE = [chess.Move.from_uci(u) for u in ["g1f3", "g8f6", "f3g1", "f6g8"] * 2 + ["g1f3"]]
SWAP_RESULT = {"1-0": "0-1", "0-1": "1-0", "1/2-1/2": "1/2-1/2"}


def without_stm(planes: np.ndarray, layout: PlaneLayout) -> np.ndarray:
    return np.delete(planes, layout.stm, axis=0)


def first_move(board: chess.Board) -> chess.Move | None:
    return next(iter(board.legal_moves), None)


def games(real_games: list[chess.pgn.Game], count: int) -> list[tuple[list[chess.Move], str]]:
    """(moves, result) for the first ``count`` real games plus the repetition game."""
    picked = [(list(g.mainline_moves()), g.headers["Result"]) for g in real_games[:count]]
    return [*picked, (SHUFFLE, "1/2-1/2")]


def test_plane_counts_and_bounds() -> None:
    assert num_planes(0) == 21
    assert num_planes(MAX_HISTORY) == 13 * 8 + 8 == 112
    for bad in (-1, MAX_HISTORY + 1):
        with pytest.raises(ValueError):
            PlaneLayout(bad)


def test_v1_layout_follows_the_spec_order() -> None:
    layout = PlaneLayout(0)
    assert layout.pieces(0) == slice(0, 12)
    assert layout.stm == 12
    assert layout.castling == slice(13, 17)
    assert (layout.ep, layout.repetition(0), layout.halfmove, layout.ones) == (17, 18, 19, 20)


def test_record_is_compact() -> None:
    assert RECORD_DTYPE.itemsize == 78


def test_start_position_planes() -> None:
    layout = PlaneLayout(0)
    planes = encode_board(chess.Board())
    assert planes.shape == (21, 8, 8) and planes.dtype == np.float32
    assert planes[0, 1].all() and planes[0].sum() == 8  # our pawns on the second rank
    assert planes[6, 6].all() and planes[6].sum() == 8  # their pawns on the seventh
    assert planes[5, 0, 4] == 1 and planes[11, 7, 4] == 1  # kings on e1 / e8
    assert planes[layout.pieces(0)].sum() == 32
    assert planes[layout.stm].all()
    assert planes[layout.castling].all()
    for plane in (layout.ep, layout.repetition(0), layout.halfmove):
        assert not planes[plane].any()
    assert planes[layout.ones].all()


def test_black_to_move_is_seen_from_blacks_side() -> None:
    board = chess.Board()
    board.push_uci("e2e4")
    planes = encode_board(board)
    assert planes[0, 1].sum() == 8  # black's own pawns are on row 1 now
    assert planes[6, 4, 4] == 1 and planes[6, 6, 4] == 0  # white's e-pawn, mirrored to e5
    assert planes[11, 7, 4] == 1  # white king on e1 shows up on the far row
    assert not planes[PlaneLayout(0).stm].any()


def test_en_passant_plane_only_when_a_capture_is_legal() -> None:
    layout = PlaneLayout(0)
    quiet = chess.Board()
    quiet.push_uci("e2e4")
    assert quiet.ep_square is not None
    assert not encode_board(quiet)[layout.ep].any()

    board = chess.Board("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3")
    for position in (board, board.mirror()):
        planes = encode_board(position)
        assert planes[layout.ep, 5, 5] == 1 and planes[layout.ep].sum() == 1
        record = encode_record(position, first_move(position), result="1-0")
        assert record["ep_file"] == 5
    assert encode_record(quiet, first_move(quiet), result="1-0")["ep_file"] == NO_EP


def test_castling_follows_the_mover() -> None:
    # Black to move: black keeps O-O-O, white keeps O-O.
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R b Kq - 0 1")
    layout = PlaneLayout(0)
    planes = encode_board(board)
    flags = [bool(planes[layout.castling.start + i].all()) for i in range(4)]
    assert flags == [False, True, True, False]
    record = encode_record(board, chess.Move.from_uci("e8c8"), result="1/2-1/2")
    assert record["castling"] == 0b0110


def test_halfmove_plane_and_cap() -> None:
    board = chess.Board("8/8/8/4k3/8/8/8/4K2R w - - 37 80")
    assert encode_board(board)[PlaneLayout(0).halfmove, 3, 3] == pytest.approx(0.37)
    board.halfmove_clock = 300
    assert encode_record(board, chess.Move.from_uci("h1h2"), result="1-0")["halfmove"] == 255


def test_result_for_mover() -> None:
    assert result_for_mover("1-0", chess.WHITE) == 2
    assert result_for_mover("1-0", chess.BLACK) == 0
    assert result_for_mover("0-1", chess.WHITE) == 0
    assert result_for_mover("0-1", chess.BLACK) == 2
    assert result_for_mover("1/2-1/2", chess.WHITE) == result_for_mover("1/2-1/2", chess.BLACK) == 1
    with pytest.raises(ValueError):
        result_for_mover("*", chess.WHITE)


@pytest.mark.parametrize(
    "rating, bucket",
    [
        (None, 0),
        (0, 0),
        (-5, 0),
        (50, 1),
        (1499, 14),
        (2400, 24),
        (2499, 24),
        (3300, 33),
        (9999, 40),
    ],
)
def test_rating_bucket(rating: int | None, bucket: int) -> None:
    assert rating_bucket(rating) == bucket


def test_repetition_counts_agree_with_python_chess() -> None:
    records = encode_game(SHUFFLE, "1/2-1/2")
    assert records["repetition"].tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 2]
    board = chess.Board()
    for move, record in zip(SHUFFLE, records, strict=True):
        assert repetition_count(board) == record["repetition"]
        assert encode_record(board, move, result="1/2-1/2")["repetition"] == record["repetition"]
        board.push(move)


def test_repetitions_on_real_games_agree_with_python_chess(
    real_games: list[chess.pgn.Game],
) -> None:
    for moves, result in games(real_games, len(real_games)):
        board = chess.Board()
        for move, record in zip(moves, encode_game(moves, result), strict=True):
            assert record["repetition"] == repetition_count(board)
            board.push(move)


def test_encode_game_fields(real_games: list[chess.pgn.Game]) -> None:
    game = real_games[0]
    moves = list(game.mainline_moves())
    headers = game.headers
    elos = (int(headers["WhiteElo"]), int(headers["BlackElo"]))
    records = encode_game(moves, headers["Result"], players=(3, 7), ratings=elos, source=2)
    n = len(moves)
    assert len(records) == n and records.dtype == RECORD_DTYPE
    assert records["ply"].tolist() == list(range(n))
    assert records["stm_white"].tolist() == [1 - i % 2 for i in range(n)]
    assert set(records["player"][::2]) == {3} and set(records["player"][1::2]) == {7}
    assert set(records["rating"][::2]) == {rating_bucket(elos[0])}
    assert set(records["rating"][1::2]) == {rating_bucket(elos[1])}
    assert set(records["source"]) == {2}
    white = result_for_mover(headers["Result"], chess.WHITE)
    assert set(records["result"][::2]) == {white} and set(records["result"][1::2]) == {2 - white}
    board = game.board()
    for move, record in zip(moves, records, strict=True):
        assert record["move"] == move_to_index(board, move)
        board.push(move)


def test_encode_game_rejects_illegal_moves() -> None:
    with pytest.raises(ValueError, match="illegal"):
        encode_game([chess.Move.from_uci("e2e5")], "1-0")
    with pytest.raises(ValueError, match="result"):
        encode_game(SHUFFLE, "*")


def test_encode_game_counts_repetitions_already_on_the_board_stack() -> None:
    start = chess.Board()
    for move in SHUFFLE[:4]:
        start.push(move)
    records = encode_game(SHUFFLE[4:], "1/2-1/2", board=start)
    assert records["repetition"].tolist() == [1, 1, 1, 1, 2]
    assert len(start.move_stack) == 4  # the caller's board is left alone


def test_records_round_trip_to_the_same_position(
    real_positions: list[chess.Board], random_positions: list[chess.Board]
) -> None:
    for board in [*real_positions, *random_positions]:
        move = first_move(board)
        if move is None:
            continue
        record = encode_record(board, move, result="1-0")
        rebuilt = record_to_board(record)
        assert rebuilt.epd() == board.epd()
        assert rebuilt.halfmove_clock == board.halfmove_clock
        assert rebuilt.ply() == board.ply()
        again = encode_record(rebuilt, move, result="1-0", repetition=int(record["repetition"]))
        assert again.tobytes() == record.tobytes()


def test_record_planes_match_board_planes(
    real_positions: list[chess.Board], random_positions: list[chess.Board]
) -> None:
    for board in [*real_positions, *random_positions]:
        move = first_move(board)
        if move is None:
            continue
        record = encode_record(board, move, result="1/2-1/2")
        assert np.array_equal(records_to_planes(record)[0], encode_board(board)), board.fen()


@pytest.mark.parametrize("history_plies", [0, 1, 4, MAX_HISTORY])
def test_history_planes_match_between_paths(
    real_games: list[chess.pgn.Game], history_plies: int
) -> None:
    for moves, result in games(real_games, 6):
        records = encode_game(moves, result)
        planes = records_to_planes(records, history_window(records, history_plies))
        assert planes.shape == (len(moves), num_planes(history_plies), 8, 8)
        assert planes.dtype == np.float32
        board = chess.Board()
        for i, move in enumerate(moves):
            assert np.array_equal(planes[i], encode_board(board, history_plies)), (i, board.fen())
            board.push(move)


def test_history_window_shifts_and_zero_fills() -> None:
    records = encode_game(SHUFFLE, "1/2-1/2")
    window = history_window(records, 3)
    empty = np.zeros((), dtype=RECORD_DTYPE).tobytes()
    assert window.shape == (len(records), 3)
    assert all(slot.tobytes() == empty for slot in window[0])
    assert window[1, 0].tobytes() == records[0].tobytes()
    assert window[1, 1].tobytes() == empty
    assert window[5, 0].tobytes() == records[4].tobytes()
    assert window[5, 2].tobytes() == records[2].tobytes()
    assert history_window(records[:1], MAX_HISTORY).shape == (1, MAX_HISTORY)


def test_history_repetition_planes_light_up() -> None:
    records = encode_game(SHUFFLE, "1/2-1/2")
    layout = PlaneLayout(4)
    planes = records_to_planes(records, history_window(records, 4))
    # At ply 8 the start position is back for the third time; plies 4..7 were repeats too.
    assert [planes[8, layout.repetition(k)].all() for k in range(5)] == [True] * 5
    assert not planes[3, layout.repetition(0)].any()


def test_colour_mirrored_twins_encode_identically(
    real_positions: list[chess.Board], random_positions: list[chess.Board]
) -> None:
    layout = PlaneLayout(0)
    for board in [*real_positions, *random_positions]:
        # Drop the history so both sides share the same (empty) past.
        plain = chess.Board(board.fen())
        twin = plain.mirror()
        a, b = encode_board(plain), encode_board(twin)
        assert np.array_equal(without_stm(a, layout), without_stm(b, layout)), board.fen()
        assert {a[layout.stm].sum(), b[layout.stm].sum()} == {0, 64}
        move = first_move(plain)
        if move is None:
            continue
        ra = encode_record(plain, move, result="1-0")
        rb = encode_record(twin, mirror_move(move), result="0-1")
        for field in RECORD_DTYPE.names:
            if field not in ("stm_white", "ply"):
                assert np.array_equal(ra[field], rb[field]), (field, board.fen())


def test_mirrored_games_encode_identically_with_history(
    real_games: list[chess.pgn.Game],
) -> None:
    layout = PlaneLayout(MAX_HISTORY)
    for moves, result in games(real_games, 6):
        twin_moves = [mirror_move(m) for m in moves]
        board, twin = chess.Board(), chess.Board().mirror()
        for move, twin_move in zip(moves, twin_moves, strict=True):
            a = encode_board(board, MAX_HISTORY)
            b = encode_board(twin, MAX_HISTORY)
            assert np.array_equal(without_stm(a, layout), without_stm(b, layout)), board.fen()
            board.push(move)
            twin.push(twin_move)
        ra = encode_game(moves, result)
        rb = encode_game(twin_moves, SWAP_RESULT[result], board=chess.Board().mirror())
        for field in RECORD_DTYPE.names:
            if field not in ("stm_white", "ply"):
                assert np.array_equal(ra[field], rb[field]), field


def test_records_to_planes_rejects_bad_input() -> None:
    records = encode_game(SHUFFLE, "1/2-1/2")
    with pytest.raises(TypeError):
        records_to_planes(np.zeros(3, dtype=np.uint8))
    with pytest.raises(ValueError):
        records_to_planes(records, history_window(records[:4], 2))
