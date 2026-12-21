"""Live checks against the real services. Skipped unless pytest runs with --network."""

from __future__ import annotations

import pytest

from manticore.config import load_env
from manticore.ingest import chesscom, lichess_api
from manticore.ingest.http import HttpClient
from manticore.ingest.lichess_dump import dump_url

pytestmark = pytest.mark.network


@pytest.fixture
def client() -> HttpClient:
    return HttpClient(load_env().user_agent)


def test_lichess_leaderboard(client: HttpClient) -> None:
    entries = lichess_api.fetch_leaderboard(client, "blitz", 5)
    assert len(entries) == 5 and all(e["rating"] for e in entries)


def test_lichess_game_export_streams_ndjson(client: HttpClient) -> None:
    games = list(lichess_api.stream_games(client, "alireza2003", perf_types=["blitz"], max_games=2))
    assert len(games) == 2
    assert all(lichess_api.game_from_ndjson(g, "lichess_elite").plies for g in games)


def test_chesscom_profile_and_archives(client: HttpClient) -> None:
    profile = chesscom.fetch_profile(client, "Hikaru")
    assert profile is not None and profile.get("title") == "GM"
    assert chesscom.fetch_archive_months(client, "Hikaru")


def test_dump_supports_range_requests(client: HttpClient) -> None:
    response = client.get(dump_url("2026-10"), headers={"Range": "bytes=0-11"})
    assert response is not None and response.status_code == 206
    assert len(response.content) == 12
