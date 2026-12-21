"""Game model helpers: movetext parsing, time controls, hashing and clean PGN output."""

from __future__ import annotations

import io

import chess
import chess.pgn
import pytest

from manticore.ingest.game import (
    IngestGame,
    classify_speed,
    game_hash,
    normalize_date,
    parse_movetext,
    parse_san_list,
    parse_time_control,
    split_pgn,
)
from manticore.ingest.pgn_store import format_clock, format_pgn, partition_name

MOVETEXT = (
    "1. e4 { [%eval 0.17] [%clk 0:03:00] } 1... e5?! { [%clk 0:02:58.5] } "
    "2. Nf3 $1 { a note } (2. f4 exf4 3. Nf3) 2... Nc6 { [%eval 0.2] } 3. Bb5!! 1-0"
)


def make_game(**changes: object) -> IngestGame:
    parsed = parse_movetext(MOVETEXT)
    game = IngestGame(
        source="lichess_dump",
        platform="lichess",
        game_id="abc",
        white="Alice",
        black="Bob",
        result="1-0",
        date="2026-10-01",
        rated=True,
        moves=parsed.moves,
        sans=parsed.sans,
        clocks=parsed.clocks,
        headers={"Event": "Rated Blitz game", "TimeControl": "180+0", "Opening": "Ruy Lopez"},
    )
    for key, value in changes.items():
        setattr(game, key, value)
    return game


def test_movetext_keeps_moves_and_clocks_only() -> None:
    parsed = parse_movetext(MOVETEXT)
    assert [m.uci() for m in parsed.moves] == ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"]
    assert parsed.sans == ["e4", "e5", "Nf3", "Nc6", "Bb5"]
    assert parsed.clocks == [180.0, 178.5, None, None, None]
    assert parsed.result == "1-0"


def test_movetext_rejects_illegal_moves() -> None:
    with pytest.raises(ValueError):
        parse_movetext("1. e4 e5 2. Ke3")


def test_san_list_is_validated() -> None:
    assert [m.uci() for m in parse_san_list(["e4", "e5", "Nf3"])] == ["e2e4", "e7e5", "g1f3"]
    with pytest.raises(ValueError):
        parse_san_list(["e4", "e4"])


@pytest.mark.parametrize(
    "text, expected",
    [
        ("180+2", (180, 2)),
        ("600", (600, 0)),
        ("-", (None, 0)),
        ("1/86400", (None, 0)),
        ("", (None, 0)),
        (None, (None, 0)),
        ("abc", (None, 0)),
    ],
)
def test_parse_time_control(text: str | None, expected: tuple[int | None, int]) -> None:
    assert parse_time_control(text) == expected


@pytest.mark.parametrize(
    "base, increment, speed",
    [
        (15, 0, "ultrabullet"),
        (60, 0, "bullet"),
        (120, 1, "bullet"),
        (180, 0, "blitz"),
        (180, 2, "blitz"),
        (300, 3, "blitz"),
        (600, 0, "rapid"),
        (900, 10, "rapid"),
        (1800, 0, "classical"),
        (None, 0, "correspondence"),
    ],
)
def test_classify_speed(base: int | None, increment: int, speed: str) -> None:
    assert classify_speed(base, increment) == speed


def test_normalize_date() -> None:
    assert normalize_date("2026.10.13") == "2026-10-13"
    assert normalize_date("2026-10-13") == "2026-10-13"
    with pytest.raises(ValueError):
        normalize_date("????.??.??")


def test_game_hash_normalises_names_but_not_colours_or_moves() -> None:
    base = game_hash("2026-10-01", "Hikaru", "MagnusCarlsen", ["e2e4"])
    assert base == game_hash("2026-10-01", "hikaru", " magnuscarlsen ", ["e2e4"])
    assert base != game_hash("2026-10-02", "Hikaru", "MagnusCarlsen", ["e2e4"])
    assert base != game_hash("2026-10-01", "MagnusCarlsen", "Hikaru", ["e2e4"])
    assert base != game_hash("2026-10-01", "Hikaru", "MagnusCarlsen", ["e2e4", "e7e5"])


@pytest.mark.parametrize(
    "seconds, text",
    [
        (180, "0:03:00"),
        (178.5, "0:02:58.5"),
        (3725.04, "1:02:05"),
        (59.96, "0:01:00"),
        (0, "0:00:00"),
    ],
)
def test_format_clock(seconds: float, text: str) -> None:
    assert format_clock(seconds) == text


@pytest.mark.parametrize(
    "name, expected",
    [("DrNykterstein", "drnykterstein"), ("_odd", "x_odd"), ("a/b", "a_b"), ("x..y", "x_y")],
)
def test_partition_name(name: str, expected: str) -> None:
    assert partition_name(name) == expected


def test_clean_pgn_drops_evals_nags_and_notes_but_round_trips() -> None:
    game = make_game()
    text = format_pgn(game, "abc123")
    for junk in ("%eval", "$1", "?!", "!!", "a note", "f4", "Opening"):
        assert junk not in text
    assert '[ManticoreHash "abc123"]' in text
    assert '[ManticoreSource "lichess_dump"]' in text
    assert "[%clk 0:03:00]" in text and "[%clk 0:02:58.5]" in text
    reparsed = chess.pgn.read_game(io.StringIO(text))
    assert [m.uci() for m in reparsed.mainline_moves()] == game.uci()
    assert [node.clock() for node in reparsed.mainline()] == game.clocks
    headers, _ = split_pgn(text)
    assert (headers["White"], headers["Black"], headers["Date"]) == ("Alice", "Bob", "2026.10.01")


def test_header_values_are_escaped() -> None:
    text = format_pgn(make_game(white='The "Rook"'), "h")
    headers, _ = split_pgn(text)
    assert headers["White"] == 'The "Rook"'
