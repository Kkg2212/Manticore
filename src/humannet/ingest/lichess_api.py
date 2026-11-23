"""Lichess API: leaderboards, profiles and per-user game export (streamed NDJSON).

Per-user cursors hold the ``createdAt`` (ms) just past the newest game already handled.
A first visit either backfills the newest N games (``sort=dateDesc``, cursor set only once
the backfill finishes) or, with no cap, walks the whole history oldest first. Later runs
follow ``since=cursor`` oldest first, moving the cursor with every committed batch.

Engine analysis is never requested (``evals=false``), and the ``analysis`` fields lichess
may attach anyway are ignored: only moves, clocks and game metadata are read.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from datetime import UTC, date, datetime
from typing import Any

from humannet.config import Config
from humannet.ingest.filters import header_rejection
from humannet.ingest.game import IngestGame, classify_speed, parse_san_list
from humannet.ingest.http import HttpClient, HttpError
from humannet.ingest.session import IngestSession, PlayerIndex

log = logging.getLogger(__name__)

API = "https://lichess.org/api"
PERF_TYPES = frozenset({"ultraBullet", "bullet", "blitz", "rapid", "classical", "correspondence"})

# Same mapping lichess uses for the PGN Termination header.
TERMINATIONS = {
    "mate": "normal",
    "resign": "normal",
    "stalemate": "normal",
    "draw": "normal",
    "insufficientMaterialClaim": "normal",
    "variantEnd": "normal",
    "outoftime": "time forfeit",
    "timeout": "time forfeit",
    "aborted": "abandoned",
    "noStart": "abandoned",
    "cheat": "rules infraction",
    "created": "unterminated",
    "started": "unterminated",
}
_UNFINISHED = frozenset({"created", "started", "aborted", "noStart", "unknownFinish"})


class UserNotFound(LookupError):
    """The account does not exist (or no longer exists) on lichess."""


def fetch_leaderboard(client: HttpClient, perf: str, nb: int) -> list[dict[str, Any]]:
    """Current top ``nb`` players for ``perf``, as dicts with rank, id, username, title, rating."""
    data = client.get_json(
        f"{API}/player/top/{nb}/{perf}", headers={"Accept": "application/vnd.lichess.v3+json"}
    )
    entries = []
    for rank, user in enumerate(data.get("users", []), start=1):
        entries.append(
            {
                "rank": rank,
                "id": user["id"],
                "username": user["username"],
                "title": user.get("title"),
                "rating": user.get("perfs", {}).get(perf, {}).get("rating"),
            }
        )
    return entries


def fetch_users(client: HttpClient, usernames: list[str]) -> list[dict[str, Any]]:
    """Public profiles for many users at once (unknown names are simply absent)."""
    users: list[dict[str, Any]] = []
    for start in range(0, len(usernames), 300):
        batch = usernames[start : start + 300]
        response = client.post(
            f"{API}/users", content=",".join(batch), headers={"Content-Type": "text/plain"}
        )
        users.extend(response.json())
    return users


def stream_games(
    client: HttpClient,
    username: str,
    *,
    perf_types: list[str],
    since: int | None = None,
    max_games: int | None = None,
    sort: str = "dateAsc",
) -> Iterator[dict[str, Any]]:
    """Yield a user's rated games as NDJSON objects without buffering the response."""
    params: dict[str, Any] = {
        "rated": "true",
        "perfType": ",".join(perf_types),
        "moves": "true",
        "clocks": "true",
        "evals": "false",
        "opening": "false",
        "sort": sort,
    }
    if since is not None:
        params["since"] = since
    if max_games:
        params["max"] = max_games
    url = f"{API}/games/user/{username}"
    headers = {"Accept": "application/x-ndjson"}
    with client.stream(url, params=params, headers=headers, allow_404=True) as response:
        if response is None:
            raise UserNotFound(username)
        count = 0
        for line in response.iter_lines():
            if not line.strip():
                continue
            yield json.loads(line)
            count += 1
            if max_games and count >= max_games:
                return


def _side(players: dict[str, Any], color: str) -> tuple[str, int | None, str | None]:
    side = players.get(color) or {}
    user = side.get("user") or {}
    return user.get("name") or "", side.get("rating"), user.get("title")


def _attach_ndjson_moves(game: IngestGame, obj: dict[str, Any]) -> None:
    sans = obj.get("moves", "").split()
    game.moves = parse_san_list(sans, game.start_fen)
    game.sans = sans
    raw = obj.get("clocks") or []
    game.clocks = [raw[i] / 100 if i < len(raw) else None for i in range(len(game.moves))]


def game_from_ndjson(obj: dict[str, Any], source: str, with_moves: bool = True) -> IngestGame:
    """Turn one NDJSON game into an IngestGame; ``with_moves=False`` skips move parsing."""
    status = obj.get("status", "unknownFinish")
    winner = obj.get("winner")
    if status in _UNFINISHED:
        result = "*"
    elif winner == "white":
        result = "1-0"
    elif winner == "black":
        result = "0-1"
    else:
        result = "1/2-1/2"
    created = datetime.fromtimestamp(obj["createdAt"] / 1000, tz=UTC)
    clock = obj.get("clock") or {}
    base = clock.get("initial")
    increment = clock.get("increment", 0)
    start_fen = obj.get("initialFen")
    white, white_elo, white_title = _side(obj.get("players", {}), "white")
    black, black_elo, black_title = _side(obj.get("players", {}), "black")
    variant = str(obj.get("variant") or "standard")
    speed = str(obj.get("speed") or classify_speed(base, increment)).lower()
    termination = TERMINATIONS.get(status, "unknown")
    rated = bool(obj.get("rated"))
    headers = {
        "Event": f"{'Rated' if rated else 'Casual'} {speed.capitalize()} game",
        "Site": f"https://lichess.org/{obj['id']}",
        "UTCDate": created.strftime("%Y.%m.%d"),
        "UTCTime": created.strftime("%H:%M:%S"),
        "WhiteElo": str(white_elo or ""),
        "BlackElo": str(black_elo or ""),
        "WhiteTitle": white_title or "",
        "BlackTitle": black_title or "",
        "Variant": variant[:1].upper() + variant[1:],
        "TimeControl": f"{base}+{increment}" if base is not None else "-",
        "Termination": termination.capitalize(),
    }
    if start_fen:
        headers.update(SetUp="1", FEN=start_fen)
    game = IngestGame(
        source=source,
        platform="lichess",
        game_id=obj["id"],
        white=white,
        black=black,
        result=result,
        date=created.strftime("%Y-%m-%d"),
        rated=rated,
        variant=variant.lower(),
        white_elo=white_elo,
        black_elo=black_elo,
        base_seconds=base,
        increment=increment,
        speed=speed,
        termination=termination,
        start_fen=start_fen,
        headers={k: v for k, v in headers.items() if v},
    )
    if with_moves:
        _attach_ndjson_moves(game, obj)
    return game


def _offer(session: IngestSession, obj: dict[str, Any], partition: str) -> None:
    """Header filters first, then move parsing, then the full pipeline."""
    try:
        game = game_from_ndjson(obj, session.summary.source, with_moves=False)
        reason = header_rejection(game, session.settings)
        if reason:
            session.reject(reason)
            return
        _attach_ndjson_moves(game, obj)
    except (ValueError, KeyError) as exc:
        session.error(f"lichess game {obj.get('id')}: {exc}")
        return
    session.offer(game, partition)


def _follow(
    session: IngestSession,
    client: HttpClient,
    username: str,
    partition: str,
    key: tuple[str, str],
    since: int | None,
    perf_types: list[str],
) -> None:
    """Oldest-first walk from ``since``, committing the cursor with every batch."""
    last: int | None = None
    try:
        for obj in stream_games(client, username, perf_types=perf_types, since=since):
            _offer(session, obj, partition)
            last = obj.get("createdAt", last)
            if session.should_flush() and last is not None:
                session.flush({key: str(last + 1)})
    finally:
        session.flush({key: str(last + 1)} if last is not None else None)


def _backfill(
    session: IngestSession,
    client: HttpClient,
    username: str,
    partition: str,
    key: tuple[str, str],
    count: int,
    perf_types: list[str],
) -> None:
    """Newest ``count`` games; the cursor is only set once all of them are in."""
    newest: int | None = None
    done = False
    try:
        for obj in stream_games(
            client, username, perf_types=perf_types, max_games=count, sort="dateDesc"
        ):
            if newest is None:
                newest = obj.get("createdAt")
            _offer(session, obj, partition)
            if session.should_flush():
                session.flush()
        done = True
    finally:
        if done:
            mark = newest + 1 if newest is not None else int(time.time() * 1000)
            session.flush({key: str(mark)})
        else:
            session.flush()


def ingest_users(
    session: IngestSession,
    client: HttpClient,
    accounts: list[tuple[str, str]],
    *,
    perf_types: list[str],
    backfill: int,
) -> None:
    """Ingest games for ``accounts`` given as (username, partition) pairs."""
    source = session.summary.source
    for username, partition in accounts:
        key = (source, f"user:{username.lower()}")
        cursor = session.state.get_cursor(*key)
        before = session.summary.added
        try:
            if cursor is None and backfill:
                _backfill(session, client, username, partition, key, backfill, perf_types)
            else:
                since = int(cursor) if cursor else None
                _follow(session, client, username, partition, key, since, perf_types)
        except UserNotFound:
            session.error(f"lichess user {username} not found (closed or renamed?)")
        except HttpError as exc:
            session.error(f"lichess user {username}: {exc}")
        log.info("%s: %s +%d games", source, username, session.summary.added - before)


def perf_types_for(cfg: Config) -> list[str]:
    types = list(cfg.ingest.lichess.perf_types)
    if cfg.data.include_bullet and "bullet" not in types:
        types.append("bullet")
    return types


def ingest_lichess_top(
    session: IngestSession, client: HttpClient, cfg: Config, today: date
) -> None:
    """Snapshot the leaderboards, then ingest every player on them."""
    lc = cfg.ingest.lichess
    seen: dict[str, str] = {}
    for perf in lc.top_perfs:
        entries = fetch_leaderboard(client, perf, lc.top_n)
        session.state.save_leaderboard(today.isoformat(), perf, entries)
        for entry in entries:
            seen.setdefault(entry["id"], entry["username"])
        log.info("lichess top %d %s: %d players", lc.top_n, perf, len(entries))
    accounts = [(username, user_id) for user_id, username in seen.items()]
    ingest_users(
        session,
        client,
        accounts,
        perf_types=perf_types_for(cfg),
        backfill=lc.top_backfill_games,
    )


def ingest_lichess_elite(
    session: IngestSession, client: HttpClient, cfg: Config, players: PlayerIndex
) -> None:
    """Ingest every verified elite lichess account, partitioned by player_id."""
    accounts = [(handle, player_id) for player_id, handle in players.accounts("lichess")]
    ingest_users(
        session,
        client,
        accounts,
        perf_types=perf_types_for(cfg),
        backfill=cfg.ingest.lichess.elite_backfill_games,
    )
