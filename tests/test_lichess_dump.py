"""Dump streaming: zstd frames, game splitting, filtering, caps and resume."""

from __future__ import annotations

import random
import re
import struct
from datetime import date

import pytest
import zstandard

from conftest import FakeWeb, fixture_text, make_dump, split_games
from manticore.config import load_players
from manticore.ingest.filters import FilterSettings
from manticore.ingest.http import HttpClient
from manticore.ingest.lichess_dump import (
    GameSplitter,
    game_from_lichess_pgn,
    iter_frames,
    latest_complete_month,
    quick_elos,
)
from manticore.ingest.lichess_dump import (
    ingest_month as _ingest_month,
)
from manticore.ingest.pgn_store import PgnStore
from manticore.ingest.session import IngestSession, PlayerIndex
from manticore.ingest.state import StateDB
from manticore.paths import Paths

SAMPLE = fixture_text("lichess_dump_sample.pgn")
SAMPLE_GAMES = split_games(SAMPLE)
ACCEPTED = 12  # games in the sample with both players >= 2400, base >= 180 s and a clean finish


def chunks(data: bytes, rng: random.Random) -> list[bytes]:
    out, i = [], 0
    while i < len(data):
        step = rng.randint(1, 5000)
        out.append(data[i : i + step])
        i += step
    return out


def test_latest_complete_month() -> None:
    assert latest_complete_month(date(2026, 11, 23)) == "2026-10"
    assert latest_complete_month(date(2027, 1, 2)) == "2026-12"


def test_quick_elos() -> None:
    raw = SAMPLE_GAMES[0].encode()
    white = int(re.search(r'\[WhiteElo "(\d+)"\]', SAMPLE_GAMES[0]).group(1))
    assert quick_elos(raw)[0] == white
    assert quick_elos(b'[WhiteElo "?"]\n[BlackElo "2500"]') == (None, 2500)
    assert quick_elos(b"[Event x]") == (None, None)


def test_frames_are_decoded_with_their_offsets() -> None:
    data = make_dump(SAMPLE, games_per_frame=4)
    pieces = list(iter_frames(chunks(data, random.Random(1))))
    assert b"".join(p for _, p in pieces).decode() == "\n".join(SAMPLE_GAMES) + "\n"
    # Every data frame sits right after a 12-byte skippable frame.
    offsets, pos = [], 0
    while pos < len(data):
        _, _, size = struct.unpack("<III", data[pos : pos + 12])
        offsets.append(pos + 12)
        pos += 12 + size
    assert sorted({offset for offset, _ in pieces}) == offsets


def test_a_truncated_stream_is_an_error() -> None:
    data = zstandard.compress(b"x" * 100_000)
    with pytest.raises(ValueError):
        list(iter_frames([data[: len(data) // 2]]))


def test_splitter_recovers_every_game_and_its_frame() -> None:
    rng = random.Random(7)
    text = ("\n".join(SAMPLE_GAMES) + "\n").encode()
    pieces, frame, pos, owner = chunks(text, rng), 0, 0, []
    for piece in pieces:
        if rng.random() < 0.3:
            frame += 1
        owner.append((pos, frame))
        pos += len(piece)
    splitter = GameSplitter()
    games = []
    for (_, f), piece in zip(owner, pieces, strict=True):
        games += splitter.feed(f, piece)
    games += splitter.finish()
    assert [g.decode() for _, g in games] == SAMPLE_GAMES

    def frame_of(offset: int) -> int:
        return [f for start, f in owner if start <= offset][-1]

    starts = [m.start() for m in re.finditer(rb"\[Event ", text)]
    assert [f for f, _ in games] == [frame_of(s) for s in starts]


def test_splitter_drops_a_partial_first_game() -> None:
    text = ("\n".join(SAMPLE_GAMES[:3]) + "\n").encode()
    cut = text.index(b"[Event ", 10)  # resume point in the middle of the first game
    splitter = GameSplitter()
    games = splitter.feed(0, text[cut - 30 :]) + splitter.finish()
    assert [g.decode() for _, g in games] == SAMPLE_GAMES[1:3]


def make_session(paths: Paths, state: StateDB) -> IngestSession:
    paths.ensure_dirs()
    players = PlayerIndex(load_players(paths=paths))
    settings = FilterSettings(min_elo=2400)
    return IngestSession("lichess_dump", state, PgnStore(paths), settings, players, batch_size=2)


def ingest_month(session: IngestSession, client: HttpClient, **kwargs: object):
    return _ingest_month(session, client, "2026-10", min_elo=2400, chunk_size=777, **kwargs)


def stored_hashes(paths: Paths) -> list[str]:
    files = sorted(paths.raw.rglob("*.pgn"))
    return [h for f in files for h in re.findall(r'\[ManticoreHash "(\w+)"\]', f.read_text())]


def test_month_is_filtered_and_stored_clean(project: Paths, fake_web: FakeWeb) -> None:
    fake_web.dumps["2026-10"] = make_dump(SAMPLE, games_per_frame=3)
    with StateDB(project.state_db) as state, HttpClient("t", transport=fake_web.transport) as http:
        session = make_session(project, state)
        cursor = ingest_month(session, http, max_games=0)
        summary = session.finish()
        assert cursor.complete and cursor.scanned == len(SAMPLE_GAMES)
        assert summary.added == cursor.accepted == ACCEPTED
        assert summary.rejected == {"min_elo": 12, "base_time": 3, "engine": 3}
        assert state.count_games("lichess_dump") == ACCEPTED
    raw = (project.raw / "lichess_dump" / "all" / "2026-10.pgn").read_text()
    assert "%eval" in SAMPLE and "%eval" not in raw
    assert raw.count("[%clk") > 100
    assert len(stored_hashes(project)) == ACCEPTED


def test_size_cap_is_a_monthly_total(project: Paths, fake_web: FakeWeb) -> None:
    data = make_dump(SAMPLE, games_per_frame=3)
    fake_web.dumps["2026-10"] = data
    half = len(data) // 2
    with StateDB(project.state_db) as state, HttpClient("t", transport=fake_web.transport) as http:
        cursor = ingest_month(make_session(project, state), http, max_games=0, max_bytes=half)
        assert cursor.bytes >= half and not cursor.complete
        partial = state.count_games()
        assert 0 < partial < ACCEPTED
        # Same cap again: nothing is downloaded and nothing is added.
        again = ingest_month(make_session(project, state), http, max_games=0, max_bytes=half)
        assert len(fake_web.requests) == 1
        assert again.accepted == cursor.accepted and state.count_games() == partial
        # Lifting the cap carries on from where the stream stopped.
        done = ingest_month(make_session(project, state), http, max_games=0, max_bytes=0)
        assert done.complete and state.count_games() == ACCEPTED
    hashes = stored_hashes(project)
    assert len(hashes) == len(set(hashes)) == ACCEPTED


def test_cap_stops_early_and_a_bigger_cap_continues(project: Paths, fake_web: FakeWeb) -> None:
    fake_web.dumps["2026-10"] = make_dump(SAMPLE, games_per_frame=3)
    with StateDB(project.state_db) as state, HttpClient("t", transport=fake_web.transport) as http:
        cursor = ingest_month(make_session(project, state), http, max_games=5)
        assert cursor.accepted == 5 and not cursor.complete
        assert ingest_month(make_session(project, state), http, max_games=5).accepted == 5
        assert len(fake_web.requests) == 1  # cap already reached, nothing fetched
        cursor = ingest_month(make_session(project, state), http, max_games=0)
        assert cursor.complete and cursor.accepted == ACCEPTED
        assert "range" in fake_web.requests[-1].headers
        assert state.count_games() == ACCEPTED
    hashes = stored_hashes(project)
    assert len(hashes) == len(set(hashes)) == ACCEPTED


def test_interrupted_stream_resumes_from_the_last_frame(project: Paths, fake_web: FakeWeb) -> None:
    data = make_dump(SAMPLE, games_per_frame=3)
    fake_web.dumps["2026-10"] = data
    fake_web.break_dump_at = len(data) * 2 // 3
    with StateDB(project.state_db) as state, HttpClient("t", transport=fake_web.transport) as http:
        session = make_session(project, state)
        cursor = ingest_month(session, http, max_games=0, attempts=1)
        assert not cursor.complete and session.summary.errors
        partial = state.count_games()
        assert 0 < partial < ACCEPTED
        session = make_session(project, state)
        cursor = ingest_month(session, http, max_games=0)
        assert cursor.complete
        assert session.summary.duplicates == 0
        assert state.count_games() == ACCEPTED
        resumed = fake_web.requests[-1].headers["range"]
        assert resumed.startswith("bytes=") and int(resumed[6:-1]) > 0
    hashes = stored_hashes(project)
    assert len(hashes) == len(set(hashes)) == ACCEPTED


def test_a_dropped_connection_is_retried_within_one_call(project: Paths, fake_web: FakeWeb) -> None:
    data = make_dump(SAMPLE, games_per_frame=3)
    fake_web.dumps["2026-10"] = data
    fake_web.break_dump_at = len(data) // 2
    with StateDB(project.state_db) as state, HttpClient("t", transport=fake_web.transport) as http:
        cursor = ingest_month(make_session(project, state), http, max_games=0)
        assert cursor.complete and cursor.accepted == ACCEPTED
        assert len(fake_web.requests) == 2
        assert state.count_games() == ACCEPTED


def test_missing_month_is_reported(project: Paths, fake_web: FakeWeb) -> None:
    with StateDB(project.state_db) as state, HttpClient("t", transport=fake_web.transport) as http:
        session = make_session(project, state)
        cursor = ingest_month(session, http, max_games=0)
        assert not cursor.complete
        assert any("no dump" in e for e in session.summary.errors)


def test_named_events_in_the_rated_dump_count_as_rated() -> None:
    blitz = next(g for g in SAMPLE_GAMES if '[TimeControl "180+0"]' in g)
    arena = re.sub(r'\[Event "[^"]*"\]', '[Event "Titled Arena Aug 26"]', blitz, count=1)
    assert game_from_lichess_pgn(arena).rated
    casual = re.sub(r'\[Event "[^"]*"\]', '[Event "Casual Blitz game"]', blitz, count=1)
    assert not game_from_lichess_pgn(casual).rated
