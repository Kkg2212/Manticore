"""Chess.com public API: profiles and monthly game archives.

Requests are strictly sequential (the shared limiter guarantees it). Archive responses are
cached with their ETag / Last-Modified, and each account's cursor is the last *complete*
month ingested, so later runs only re-fetch the current month (usually answered with 304)
and any months that have appeared since.

Chess.com attaches engine ``accuracies`` to games; they are never read.
"""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime
from typing import Any

import chess

from manticore.ingest.filters import header_rejection
from manticore.ingest.game import (
    IngestGame,
    attach_moves,
    normalize_date,
    parse_time_control,
    split_pgn,
)
from manticore.ingest.http import HttpCache, HttpClient, HttpError
from manticore.ingest.session import IngestSession, PlayerIndex
from manticore.paths import check_month

log = logging.getLogger(__name__)

API = "https://api.chess.com/pub"
SOURCE = "chesscom"
_VARIANT_RESULTS = frozenset({"kingofthehill", "threecheck", "bughousepartnerlose"})


def archive_url(username: str, month: str) -> str:
    year, mon = check_month(month).split("-")
    return f"{API}/player/{username.lower()}/games/{year}/{mon}"


def shift_month(month: str, delta: int) -> str:
    year, mon = map(int, check_month(month).split("-"))
    index = year * 12 + (mon - 1) + delta
    return f"{index // 12:04d}-{index % 12 + 1:02d}"


def months_between(first: str, last: str) -> list[str]:
    """Every month from ``first`` to ``last`` inclusive."""
    months = []
    month = first
    while month <= last:
        months.append(month)
        month = shift_month(month, 1)
    return months


def plan_months(
    available: list[str], cursor: str | None, current: str, backfill_months: int
) -> list[str]:
    """Months to fetch, oldest first.

    Everything after the cursor; on a first visit, the last ``backfill_months`` months
    (0 = all). The current month is always included because it is still filling up.
    """
    months = sorted(set(available) | {current})
    if cursor:
        return [m for m in months if m > cursor]
    if backfill_months:
        earliest = shift_month(current, 1 - backfill_months)
        return [m for m in months if m >= earliest]
    return months


def fetch_profile(client: HttpClient, username: str) -> dict[str, Any] | None:
    return client.get_json(f"{API}/player/{username.lower()}", allow_404=True)


def fetch_archive_months(client: HttpClient, username: str) -> list[str]:
    data = client.get_json(f"{API}/player/{username.lower()}/games/archives", allow_404=True)
    urls = (data or {}).get("archives", [])
    return sorted(f"{url[-7:-3]}-{url[-2:]}" for url in urls)


def termination_from_results(white: str | None, black: str | None) -> str:
    """Normalise chess.com result codes to the shared termination names."""
    codes = {white or "", black or ""}
    if "abandoned" in codes:
        return "abandoned"
    if codes & _VARIANT_RESULTS:
        return "variant"
    if "timeout" in codes:
        return "time forfeit"
    return "normal"


def game_from_json(
    obj: dict[str, Any], source: str = SOURCE, with_moves: bool = True
) -> IngestGame:
    """Turn one archive entry into an IngestGame; ``with_moves=False`` skips move parsing."""
    headers, movetext = split_pgn(obj["pgn"])
    white, black = obj["white"], obj["black"]
    rules = obj.get("rules", "chess")
    setup = obj.get("initial_setup") or ""
    start_fen = None if not setup or setup == chess.STARTING_FEN else setup
    base, increment = parse_time_control(obj.get("time_control"))
    time_class = obj.get("time_class")
    keep = {
        name: headers[name]
        for name in ("UTCDate", "UTCTime", "WhiteElo", "BlackElo", "TimeControl", "Termination")
        if headers.get(name)
    }
    keep["Event"] = headers.get("Event", "Live Chess")
    keep["Site"] = obj.get("url") or headers.get("Link", "Chess.com")
    if start_fen:
        keep.update(SetUp="1", FEN=start_fen)
    game = IngestGame(
        source=source,
        platform="chesscom",
        game_id=obj.get("uuid") or obj.get("url", ""),
        white=white["username"],
        black=black["username"],
        result=headers.get("Result", "*"),
        date=normalize_date(headers.get("UTCDate") or headers.get("Date", "")),
        rated=bool(obj.get("rated")),
        variant="standard" if rules == "chess" else rules,
        white_elo=white.get("rating"),
        black_elo=black.get("rating"),
        base_seconds=base,
        increment=increment,
        speed="correspondence" if time_class == "daily" else time_class,
        termination=termination_from_results(white.get("result"), black.get("result")),
        start_fen=start_fen,
        headers=keep,
    )
    if with_moves:
        attach_moves(game, movetext)
    return game


def _consider(session: IngestSession, obj: dict[str, Any], partition: str) -> None:
    """Header filters first, so variant and bullet games never pay for move parsing."""
    if not obj.get("pgn"):
        # Some old archive entries carry no PGN at all.
        session.reject("no_moves")
        return
    try:
        game = game_from_json(obj, with_moves=False)
        reason = header_rejection(game, session.settings)
        if reason:
            session.reject(reason)
            return
        attach_moves(game, split_pgn(obj["pgn"])[1])
    except (ValueError, KeyError) as exc:
        session.error(f"chess.com game {obj.get('url')}: {exc}")
        return
    session.offer(game, partition)


def _ingest_account(
    session: IngestSession,
    client: HttpClient,
    cache: HttpCache,
    player_id: str,
    handle: str,
    current: str,
    backfill_months: int,
) -> None:
    key = (SOURCE, f"account:{handle.lower()}")
    profile = fetch_profile(client, handle)
    if profile is None:
        session.error(f"chess.com account {handle} not found (closed or renamed?)")
        return
    status = str(profile.get("status", ""))
    if status.startswith("closed"):
        session.error(f"chess.com account {handle} is {status}; skipped")
        return
    available = fetch_archive_months(client, handle)
    if not available:
        # Some accounts list no archives even though the monthly endpoints work.
        joined = profile.get("joined")
        first = datetime.fromtimestamp(joined, UTC).strftime("%Y-%m") if joined else current
        available = months_between(first, current)
        log.info("chess.com %s lists no archives; probing %d months", handle, len(available))
    months = plan_months(available, session.state.get_cursor(*key), current, backfill_months)
    before = session.summary.added
    for month in months:
        url = archive_url(handle, month)
        response = client.fetch_cached(url, cache, allow_404=True)
        if response is not None and response.changed:
            for obj in response.json().get("games", []):
                _consider(session, obj, player_id)
        session.flush({key: month} if month < current else None)
        if response is not None:
            cache.store(url, response)
    log.info(
        "chess.com %s: %d months, +%d games", handle, len(months), session.summary.added - before
    )


def ingest_chesscom(
    session: IngestSession,
    client: HttpClient,
    cache: HttpCache,
    players: PlayerIndex,
    *,
    backfill_months: int,
    today: date,
) -> None:
    """Ingest every verified chess.com account, partitioned by player_id."""
    current = today.strftime("%Y-%m")
    for player_id, handle in players.accounts("chesscom"):
        try:
            _ingest_account(session, client, cache, player_id, handle, current, backfill_months)
        except HttpError as exc:
            session.error(f"chess.com {handle}: {exc}")
