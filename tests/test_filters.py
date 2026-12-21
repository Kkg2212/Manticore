"""Every shared filter, on its own and through first_rejection."""

from __future__ import annotations

import chess
import pytest

from manticore.config import load_config
from manticore.ingest.filters import (
    HEADER_FILTERS,
    MOVE_FILTERS,
    FilterSettings,
    elo_ok,
    first_rejection,
    header_rejection,
)
from manticore.ingest.game import IngestGame, parse_movetext

# 24 plies of a real game opening.
MOVES = parse_movetext(
    "1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nf6 5. Nc3 a6 6. Be3 e5 7. Nb3 Be6 8. f3 Be7 "
    "9. Qd2 O-O 10. O-O-O Nbd7 11. g4 b5 12. g5 b4"
)


def good_game(**changes: object) -> IngestGame:
    game = IngestGame(
        source="lichess_dump",
        platform="lichess",
        game_id="g1",
        white="alice",
        black="bob",
        result="1-0",
        date="2026-10-01",
        rated=True,
        white_elo=2500,
        black_elo=2450,
        base_seconds=180,
        increment=0,
        speed="blitz",
        termination="normal",
        moves=MOVES.moves,
        sans=MOVES.sans,
        clocks=MOVES.clocks,
    )
    for key, value in changes.items():
        setattr(game, key, value)
    return game


DEFAULT = FilterSettings()

CASES = [
    ({"variant": "chess960"}, "variant"),
    ({"start_fen": "8/8/8/8/8/8/8/K6k w - - 0 1"}, "variant"),
    ({"rated": False}, "unrated"),
    ({"result": "*"}, "unfinished"),
    ({"termination": "abandoned"}, "termination"),
    ({"termination": "rules infraction"}, "termination"),
    ({"termination": "unterminated"}, "termination"),
    ({"termination": "variant"}, "termination"),
    ({"white": "?"}, "unknown_player"),
    ({"black": ""}, "unknown_player"),
    ({"white": "Same", "black": "same"}, "unknown_player"),
    ({"headers": {"BlackTitle": "BOT"}}, "engine"),
    ({"platform": "otb", "white": "Stockfish 16"}, "engine"),
    ({"platform": "otb", "black": "Deep Blue"}, "engine"),
    ({"base_seconds": None, "speed": "correspondence"}, "correspondence"),
    ({"platform": "online", "base_seconds": None, "speed": None}, "unknown_speed"),
    ({"base_seconds": 120, "increment": 1, "speed": "bullet"}, "base_time"),
    ({"base_seconds": None, "speed": None}, "base_time"),
    ({"speed": "bullet"}, "bullet"),
    ({"moves": MOVES.moves[:19]}, "too_short"),
    ({"moves": None}, "too_short"),
]


def test_a_good_game_passes() -> None:
    assert first_rejection(good_game(), DEFAULT) is None
    assert first_rejection(good_game(termination="time forfeit"), DEFAULT) is None
    assert first_rejection(good_game(start_fen=chess.STARTING_FEN), DEFAULT) is None


@pytest.mark.parametrize("changes, reason", CASES, ids=[r for _, r in CASES])
def test_each_rule_rejects(changes: dict, reason: str) -> None:
    assert first_rejection(good_game(**changes), DEFAULT) == reason


def test_every_filter_is_exercised() -> None:
    names = {name for name, _ in HEADER_FILTERS + MOVE_FILTERS}
    assert len(names) == len(HEADER_FILTERS) + len(MOVE_FILTERS)
    assert {reason for _, reason in CASES} | {"min_elo"} == names


def test_online_handles_that_sound_like_engines_are_people() -> None:
    assert first_rejection(good_game(white="Stockfish_TR"), DEFAULT) is None
    assert first_rejection(good_game(platform="chesscom", black="Komodo_Dragaon"), DEFAULT) is None
    assert first_rejection(good_game(platform="online", white="Deepblue_Sa"), DEFAULT) is None


def test_humans_named_like_engines_are_kept() -> None:
    assert first_rejection(good_game(white="Rybka, Simon"), DEFAULT) is None
    assert first_rejection(good_game(black="Bolliger, Fritz"), DEFAULT) is None
    with_fide = good_game(platform="otb", white="Fritz", headers={"WhiteFideId": "123456"})
    assert first_rejection(with_fide, DEFAULT) is None
    titled = good_game(platform="otb", white="Junior", headers={"WhiteTitle": "GM"})
    assert first_rejection(titled, DEFAULT) is None


def test_unknown_speed_is_fine_over_the_board() -> None:
    otb = good_game(platform="otb", base_seconds=None, speed=None)
    assert first_rejection(otb, FilterSettings(require_time_control=False)) is None
    online = good_game(platform="online", base_seconds=None, speed=None)
    assert first_rejection(online, FilterSettings(require_time_control=False)) == "unknown_speed"
    labelled = good_game(platform="online", base_seconds=None, speed="blitz")
    assert first_rejection(labelled, FilterSettings(require_time_control=False)) is None


def test_min_elo_applies_only_when_set() -> None:
    strict = FilterSettings(min_elo=2450)
    assert first_rejection(good_game(), strict) is None
    assert first_rejection(good_game(black_elo=2449), strict) == "min_elo"
    assert first_rejection(good_game(white_elo=None), strict) == "min_elo"
    assert first_rejection(good_game(black_elo=1000), DEFAULT) is None


def test_flags_relax_the_rules() -> None:
    assert first_rejection(good_game(speed="bullet"), FilterSettings(include_bullet=True)) is None
    relaxed = FilterSettings(allow_variants=True)
    assert first_rejection(good_game(variant="chess960"), relaxed) is None


def test_header_filters_need_no_moves() -> None:
    assert header_rejection(good_game(moves=None), DEFAULT) is None
    assert header_rejection(good_game(moves=None, rated=False), DEFAULT) == "unrated"


def test_elo_ok() -> None:
    assert elo_ok(2400, 2400, 2400)
    assert not elo_ok(2400, 2399, 2400)
    assert not elo_ok(None, 2500, 2400)


def test_settings_follow_the_config() -> None:
    cfg = load_config(overrides=["data.min_plies=30", "data.include_bullet=true"])
    settings = FilterSettings.from_config(cfg, min_elo=2000)
    assert (settings.min_plies, settings.include_bullet, settings.min_elo) == (30, True, 2000)
    assert settings.min_base_seconds == 180
