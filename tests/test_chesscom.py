"""Chess.com parsing and month planning, against a recorded archive."""

from __future__ import annotations

import copy
import json

import pytest

from conftest import fixture_text
from manticore.ingest import chesscom
from manticore.ingest.chesscom import (
    game_from_json,
    months_between,
    plan_months,
    shift_month,
    termination_from_results,
)
from manticore.ingest.filters import FilterSettings, first_rejection
from manticore.ingest.pgn_store import PgnStore, format_pgn
from manticore.ingest.session import IngestSession, PlayerIndex
from manticore.ingest.state import StateDB
from manticore.paths import Paths

ARCHIVE = json.loads(fixture_text("chesscom_archive_rpragchess_2026_10.json"))


@pytest.mark.parametrize(
    "change, reason",
    [
        (
            {
                "rules": "chess960",
                "initial_setup": "bqnbrkrn/pppppppp/8/8/8/8/PPPPPPPP/BQNBRKRN w KQkq - 0 1",
            },
            "variant",
        ),
        ({"time_class": "bullet", "time_control": "60"}, "base_time"),
    ],
)
def test_filtered_games_are_rejected_before_their_moves_are_parsed(
    project: Paths, change: dict, reason: str
) -> None:
    obj = copy.deepcopy(ARCHIVE["games"][0])
    obj.update(change)
    obj["pgn"] = obj["pgn"].split("\n\n")[0] + "\n\n1. O-O O-O 2. Qxh7 1-0"  # unparseable here
    with StateDB(project.state_db) as state:
        session = IngestSession(
            "chesscom", state, PgnStore(project), FilterSettings(), PlayerIndex([])
        )
        chesscom._consider(session, obj, "praggnanandhaa")
        assert session.summary.rejected == {reason: 1}
        assert session.summary.errors == []


def test_entries_without_pgn_are_a_rejection_not_an_error(project: Paths) -> None:
    obj = copy.deepcopy(ARCHIVE["games"][0])
    del obj["pgn"]
    with StateDB(project.state_db) as state:
        session = IngestSession(
            "chesscom", state, PgnStore(project), FilterSettings(), PlayerIndex([])
        )
        chesscom._consider(session, obj, "praggnanandhaa")
        assert session.summary.rejected == {"no_moves": 1}
        assert session.summary.errors == []


def test_recorded_games_parse() -> None:
    games = [game_from_json(obj) for obj in ARCHIVE["games"]]
    assert len(games) == len(ARCHIVE["games"])
    for obj, game in zip(ARCHIVE["games"], games, strict=True):
        assert game.platform == "chesscom"
        assert game.white == obj["white"]["username"]
        assert game.white_elo == obj["white"]["rating"]
        assert game.speed == obj["time_class"]
        assert game.plies and game.clocks and any(c is not None for c in game.clocks)
        assert game.date.startswith("2026-")
    accepted = [g for g in games if first_rejection(g, FilterSettings()) is None]
    assert accepted, "recorded blitz games should pass the default filters"


def test_accuracies_are_never_stored() -> None:
    obj = next(g for g in ARCHIVE["games"] if "accuracies" in g)
    game = game_from_json(obj)
    text = format_pgn(game, game.hash())
    for value in obj["accuracies"].values():
        assert str(value) not in text
    assert "ccurac" not in text


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"time_class": "bullet", "time_control": "60"}, "base_time"),
        ({"time_class": "daily", "time_control": "1/259200"}, "correspondence"),
        ({"rules": "chess960"}, "variant"),
        ({"rated": False}, "unrated"),
    ],
)
def test_filtered_variations_of_a_real_game(change: dict, reason: str) -> None:
    obj = copy.deepcopy(ARCHIVE["games"][0])
    obj.update(change)
    assert first_rejection(game_from_json(obj), FilterSettings()) == reason


def test_abandoned_games_are_rejected() -> None:
    obj = copy.deepcopy(ARCHIVE["games"][0])
    obj["white"]["result"], obj["black"]["result"] = "abandoned", "win"
    assert first_rejection(game_from_json(obj), FilterSettings()) == "termination"


@pytest.mark.parametrize(
    "white, black, termination",
    [
        ("win", "checkmated", "normal"),
        ("resigned", "win", "normal"),
        ("timeout", "win", "time forfeit"),
        ("timevsinsufficient", "timeout", "time forfeit"),
        ("agreed", "agreed", "normal"),
        ("abandoned", "win", "abandoned"),
        ("threecheck", "win", "variant"),
    ],
)
def test_termination_from_results(white: str, black: str, termination: str) -> None:
    assert termination_from_results(white, black) == termination


def test_month_arithmetic() -> None:
    assert shift_month("2026-01", -1) == "2025-12"
    assert shift_month("2026-11", 2) == "2027-01"
    assert months_between("2025-11", "2026-02") == ["2025-11", "2025-12", "2026-01", "2026-02"]


def test_month_planning() -> None:
    available = ["2026-07", "2026-08", "2026-09", "2026-10"]
    assert plan_months(available, None, "2026-11", 0) == [*available, "2026-11"]
    assert plan_months(available, None, "2026-11", 3) == ["2026-09", "2026-10", "2026-11"]
    # Later runs only revisit the months after the cursor, plus the current one.
    assert plan_months(available, "2026-10", "2026-11", 0) == ["2026-11"]
    assert plan_months([*available, "2026-11"], "2026-10", "2026-12", 0) == ["2026-11", "2026-12"]
