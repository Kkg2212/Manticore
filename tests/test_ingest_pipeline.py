"""End-to-end ingest against recorded responses: idempotency, dedup across sources,
cursors, conditional requests and graceful handling of missing accounts."""

from __future__ import annotations

import json
import re
from datetime import date

from conftest import FakeWeb, fixture_text, make_dump
from manticore.config import Config, load_config
from manticore.ingest.lichess_api import game_from_ndjson
from manticore.ingest.pgn_store import format_pgn
from manticore.ingest.runner import run_ingest
from manticore.ingest.state import StateDB
from manticore.paths import Paths

TODAY = date(2026, 11, 23)
NDJSON = [json.loads(line) for line in fixture_text("lichess_user_games.ndjson").splitlines()]
ANALYSED = json.loads(fixture_text("lichess_game_with_analysis.ndjson"))
ARCHIVE = json.loads(fixture_text("chesscom_archive_rpragchess_2026_10.json"))
PROFILE = json.loads(fixture_text("chesscom_profile_rpragchess.json"))


def config() -> Config:
    return load_config(
        overrides=[
            "ingest.lichess.top_n=3",
            "ingest.lichess.top_perfs=[blitz]",
            "ingest.dump.months=[2026-10]",
        ]
    )


def serve_everything(web: FakeWeb) -> None:
    web.lichess_games["alireza2003"] = NDJSON
    for user in web.leaderboard["users"]:
        web.lichess_games[user["id"]] = []
    web.lichess_games[web.leaderboard["users"][1]["id"]] = [ANALYSED]
    web.chesscom_profiles["rpragchess"] = PROFILE
    web.chesscom_months[("rpragchess", "2026-09")] = {"games": []}
    web.chesscom_months[("rpragchess", "2026-10")] = ARCHIVE
    web.chesscom_months[("rpragchess", "2026-11")] = {"games": []}
    web.dumps["2026-10"] = make_dump(fixture_text("lichess_dump_sample.pgn"))


def ingest(project: Paths, web: FakeWeb, source: str = "all") -> dict[str, int]:
    summaries = run_ingest(
        config(), project, source, transport=web.transport, sleep=lambda s: None, today=TODAY
    )
    return {s.source: s.added for s in summaries}


def test_second_ingest_adds_nothing(project: Paths, fake_web: FakeWeb) -> None:
    serve_everything(fake_web)
    first = ingest(project, fake_web)
    assert all(first[source] > 0 for source in first), first
    with StateDB(project.state_db) as state:
        total = state.count_games()
        cursors = state.cursors("chesscom")
    assert total == sum(first.values())
    assert cursors == {"account:rpragchess": "2026-10"}

    fake_web.requests.clear()
    second = ingest(project, fake_web)
    assert sum(second.values()) == 0, second
    with StateDB(project.state_db) as state:
        assert state.count_games() == total
    # chess.com: past months are skipped and the current one is a conditional request (304).
    month_requests = [r for r in fake_web.requests if re.search(r"/games/\d{4}/\d{2}$", r.url.path)]
    assert [r.url.path[-7:] for r in month_requests] == ["2026/11"]
    assert "if-none-match" in month_requests[0].headers
    # The finished dump month is not downloaded again.
    assert fake_web.paths_requested("database.lichess.org") == []


def test_unverified_accounts_are_left_alone(project: Paths, fake_web: FakeWeb) -> None:
    serve_everything(fake_web)
    ingest(project, fake_web, "chesscom")
    assert not any("firouzja2003" in p for p in fake_web.paths_requested("api.chess.com"))


def test_same_game_from_two_sources_is_stored_once(project: Paths, fake_web: FakeWeb) -> None:
    serve_everything(fake_web)
    # Put one of the lichess API games into the dump as well, in dump format.
    game = game_from_ndjson(NDJSON[0], "lichess_dump")
    dump_text = format_pgn(game, "x") + fixture_text("lichess_dump_sample.pgn")
    fake_web.dumps["2026-10"] = make_dump(dump_text)
    ingest(project, fake_web, "lichess_elite")
    summaries = run_ingest(
        config(),
        project,
        "lichess_dump",
        transport=fake_web.transport,
        sleep=lambda s: None,
        today=TODAY,
    )
    assert summaries[0].duplicates == 1
    with StateDB(project.state_db) as state:
        rows = state.query("SELECT source, player_ids FROM games WHERE hash = ?", (game.hash(),))
    assert rows == [("lichess_elite", "firouzja")]


def test_stored_files_match_the_index(project: Paths, fake_web: FakeWeb) -> None:
    serve_everything(fake_web)
    ingest(project, fake_web)
    stored = []
    for path in project.raw.rglob("*.pgn"):
        text = path.read_text()
        assert "%eval" not in text
        stored += re.findall(r'\[ManticoreHash "(\w+)"\]', text)
    with StateDB(project.state_db) as state:
        indexed = {h for (h,) in state.query("SELECT hash FROM games")}
        partitions = {p for (p,) in state.query("SELECT DISTINCT path FROM games")}
    assert sorted(stored) == sorted(indexed)
    assert "chesscom/praggnanandhaa/2026-10.pgn" in partitions
    assert any(p.startswith("lichess_elite/firouzja/") for p in partitions)


def test_missing_accounts_are_logged_not_fatal(project: Paths, fake_web: FakeWeb) -> None:
    summaries = run_ingest(
        config(),
        project,
        "all",
        transport=fake_web.transport,
        sleep=lambda s: None,
        today=TODAY,
    )
    errors = {s.source: s.errors for s in summaries}
    assert any("rpragchess not found" in e for e in errors["chesscom"])
    assert any("alireza2003 not found" in e for e in errors["lichess_elite"])
    assert sum(s.added for s in summaries) == 0


def test_leaderboard_snapshot_is_kept(project: Paths, fake_web: FakeWeb) -> None:
    serve_everything(fake_web)
    ingest(project, fake_web, "lichess_top")
    with StateDB(project.state_db) as state:
        rows = state.query("SELECT snapshot, perf, rank, username FROM leaderboard ORDER BY rank")
        cursors = state.cursors("lichess_top")
    first = fake_web.leaderboard["users"][0]["username"]
    assert rows[0] == ("2026-11-23", "blitz", 1, first)
    assert len(rows) == 3 and len(cursors) == 3
