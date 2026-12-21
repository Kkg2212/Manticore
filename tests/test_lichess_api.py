"""Lichess API parsing against recorded NDJSON and leaderboard responses."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from conftest import FakeWeb, fixture_text
from manticore.ingest.game import RESULTS
from manticore.ingest.http import HttpClient
from manticore.ingest.lichess_api import fetch_leaderboard, game_from_ndjson, stream_games
from manticore.ingest.pgn_store import format_pgn

GAMES = [json.loads(line) for line in fixture_text("lichess_user_games.ndjson").splitlines()]
ANALYSED = json.loads(fixture_text("lichess_game_with_analysis.ndjson"))


@pytest.mark.parametrize("obj", GAMES, ids=[g["id"] for g in GAMES])
def test_ndjson_games_parse(obj: dict) -> None:
    game = game_from_ndjson(obj, "lichess_elite")
    assert game.platform == "lichess" and game.game_id == obj["id"]
    assert game.white == obj["players"]["white"]["user"]["name"]
    assert game.black_elo == obj["players"]["black"]["rating"]
    assert game.plies == len(obj["moves"].split())
    assert game.clocks is not None and game.clocks[0] == obj["clocks"][0] / 100
    assert (game.base_seconds, game.increment) == (
        obj["clock"]["initial"],
        obj["clock"]["increment"],
    )
    created = datetime.fromtimestamp(obj["createdAt"] / 1000, UTC)
    assert game.date == created.strftime("%Y-%m-%d")
    assert game.result in RESULTS
    assert game.headers["Site"] == f"https://lichess.org/{obj['id']}"


def test_engine_analysis_never_reaches_the_pgn() -> None:
    assert "analysis" in ANALYSED and "analysis" in ANALYSED["players"]["white"]
    game = game_from_ndjson(ANALYSED, "lichess_elite")
    text = format_pgn(game, game.hash()).lower()
    for word in ("eval", "acpl", "inaccuracy", "mistake", "blunder"):
        assert word not in text


@pytest.mark.parametrize(
    "status, winner, result, termination",
    [
        ("mate", "white", "1-0", "normal"),
        ("resign", "black", "0-1", "normal"),
        ("outoftime", "white", "1-0", "time forfeit"),
        ("timeout", "black", "0-1", "time forfeit"),
        ("draw", None, "1/2-1/2", "normal"),
        ("stalemate", None, "1/2-1/2", "normal"),
        ("outoftime", None, "1/2-1/2", "time forfeit"),
        ("aborted", None, "*", "abandoned"),
        ("noStart", "white", "*", "abandoned"),
        ("cheat", "black", "0-1", "rules infraction"),
    ],
)
def test_status_mapping(status: str, winner: str | None, result: str, termination: str) -> None:
    obj = dict(GAMES[0], status=status)
    obj.pop("winner", None)
    if winner:
        obj["winner"] = winner
    game = game_from_ndjson(obj, "lichess_top")
    assert (game.result, game.termination) == (result, termination)


def test_leaderboard_parsing(fake_web: FakeWeb) -> None:
    with HttpClient("t", transport=fake_web.transport) as client:
        entries = fetch_leaderboard(client, "blitz", 5)
    assert [e["rank"] for e in entries] == [1, 2, 3, 4, 5]
    first = fake_web.leaderboard["users"][0]
    assert entries[0]["id"] == first["id"]
    assert entries[0]["rating"] == first["perfs"]["blitz"]["rating"]
    assert fake_web.requests[0].headers["accept"] == "application/vnd.lichess.v3+json"


def test_game_export_requests_no_evals_and_streams(fake_web: FakeWeb) -> None:
    fake_web.lichess_games["alireza2003"] = GAMES
    with HttpClient("t", transport=fake_web.transport) as client:
        got = list(stream_games(client, "alireza2003", perf_types=["blitz", "rapid"], max_games=2))
    assert len(got) == 2
    params = fake_web.requests[0].url.params
    assert params["evals"] == "false" and params["clocks"] == "true"
    assert params["perfType"] == "blitz,rapid" and params["rated"] == "true"
    assert fake_web.requests[0].headers["accept"] == "application/x-ndjson"
