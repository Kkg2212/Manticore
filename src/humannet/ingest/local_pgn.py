"""Import PGN files you downloaded yourself (player collections, big databases).

Games go through the same parsing, cleaning, filtering and dedup as every other source and
are stored under ``data/raw/local/{partition}/{YYYY-MM}.pgn``.

Big files are mostly weak or unusable games, so each game is first screened on its raw
bytes: it goes on only if both ratings clear ``min_elo`` or an elite player appears.
Survivors are fully checked and parsed in worker processes, in bounded batches, while this
process dedups and stores the results in order.

Rules on top of the shared filters:
- correspondence games (``Mode "Correspondence"``, ICCF/LSS/IECG sites) are dropped;
- online games (by site, or a file named like ``*online*``) must state their speed, so
  bullet can't slip in unlabelled; over-the-board games may omit it;
- games with an elite player skip the rating floor, so their full careers are kept.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import re
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

from humannet.config import Player
from humannet.ingest.filters import FilterSettings, elo_ok, header_rejection
from humannet.ingest.game import (
    RESULTS,
    IngestGame,
    classify_speed,
    parse_movetext,
    parse_time_control,
    split_pgn,
)
from humannet.ingest.session import IngestSession, PlayerIndex

log = logging.getLogger(__name__)

SOURCE = "local"
_KEEP = (
    "Event",
    "Site",
    "Round",
    "WhiteElo",
    "BlackElo",
    "WhiteTitle",
    "BlackTitle",
    "WhiteFideId",
    "BlackFideId",
    "TimeControl",
    "SetUp",
    "FEN",
)
_SPEED_WORDS = {
    "ultrabullet": "ultrabullet",
    "bullet": "bullet",
    "blitz": "blitz",
    "rapid": "rapid",
    "classical": "classical",
    "standard": "classical",
    "correspondence": "correspondence",
    "daily": "correspondence",
}
_EVENT_SPEED = re.compile(
    r"^(?:rated |casual )?(ultrabullet|bullet|blitz|rapid|classical|correspondence)\b"
)
_ONLINE_SITE = re.compile(
    r"lichess|chess\.com|\bINT\b|tornelo|online|internet|\bICC\b|\bFICS\b|playchess|chess24",
    re.IGNORECASE,
)
_ONLINE_EVENT = re.compile(r"\bonline\b|lichess|chess\.com", re.IGNORECASE)
_CORRESPONDENCE_SITE = re.compile(r"\b(?:ICCF|LSS|IECG)\b|\bcorr", re.IGNORECASE)


def iter_raw_games(path: Path) -> Iterator[bytes]:
    """Yield the raw bytes of each game in a PGN file, reading it line by line."""
    lines: list[bytes] = []
    seen_moves = False
    with open(path, "rb", buffering=1 << 22) as fh:
        for line in fh:
            if seen_moves and line.startswith(b"[Event "):
                yield b"".join(lines)
                lines, seen_moves = [], False
            if lines or line.startswith(b"["):
                lines.append(line)
            if lines and not seen_moves and line[:1] not in (b"[", b"\n", b"\r"):
                seen_moves = True
    if seen_moves:
        yield b"".join(lines)


def iter_pgn_texts(path: Path) -> Iterator[str]:
    """Decoded text of each game in a PGN file."""
    for raw in iter_raw_games(path):
        yield raw.decode("utf-8", "replace")


def fix_date(value: str) -> str | None:
    """``2001.01.??`` -> ``2001-01-01``; None when even the year is unknown."""
    match = re.fullmatch(r"(\d{4})[.-]([\d?]{2})[.-]([\d?]{2})", value.strip())
    if not match:
        return None
    year, month, day = match.groups()
    month = month if month.isdigit() and month != "00" else "01"
    day = day if day.isdigit() and day != "00" else "01"
    return f"{year}-{month}-{day}"


def resolve_speed(headers: dict[str, str]) -> tuple[int | None, int, str | None]:
    """(base seconds, increment, speed) from the time control, its category or the event."""
    if headers.get("Mode", "").strip().lower() == "correspondence" or _CORRESPONDENCE_SITE.search(
        headers.get("Site", "")
    ):
        return None, 0, "correspondence"
    control = headers.get("TimeControl", "")
    base, increment = parse_time_control(control)
    if base is not None:
        return base, increment, classify_speed(base, increment)
    word = _SPEED_WORDS.get(control.strip().lower())
    if word:
        return None, 0, word
    match = _EVENT_SPEED.match(headers.get("Event", "").strip().lower())
    if match:
        return None, 0, _SPEED_WORDS[match.group(1)]
    return None, 0, None


def is_online(headers: dict[str, str]) -> bool:
    return bool(
        _ONLINE_SITE.search(headers.get("Site", ""))
        or _ONLINE_EVENT.search(headers.get("Event", ""))
    )


def _as_int(value: str | None) -> int | None:
    return int(value) if value and value.isdigit() else None


def game_from_local_pgn(
    text: str, *, online_file: bool = False, with_moves: bool = True
) -> IngestGame | None:
    """Build an IngestGame from one game's PGN text; None if it has no usable date."""
    headers, movetext = split_pgn(text)
    date = fix_date(headers.get("Date", "") or headers.get("UTCDate", ""))
    if date is None:
        return None
    base, increment, speed = resolve_speed(headers)
    result = headers.get("Result", "*")
    termination = "normal" if result in RESULTS else "unterminated"
    if headers.get("Termination", "").strip().lower() in ("abandoned", "rules infraction"):
        termination = headers["Termination"].strip().lower()
    start_fen = headers.get("FEN") if headers.get("SetUp") == "1" else None
    game = IngestGame(
        source=SOURCE,
        platform="online" if online_file or is_online(headers) else "otb",
        game_id=f"{headers.get('Event', '?')} | {headers.get('Site', '?')} | "
        f"{headers.get('Round', '?')}",
        white=headers.get("White", ""),
        black=headers.get("Black", ""),
        result=result,
        date=date,
        rated=True,
        variant=headers.get("Variant", "Standard").strip().lower().replace(" ", ""),
        white_elo=_as_int(headers.get("WhiteElo")),
        black_elo=_as_int(headers.get("BlackElo")),
        base_seconds=base,
        increment=increment,
        speed=speed,
        termination=termination,
        start_fen=start_fen,
        headers={k: headers[k] for k in _KEEP if headers.get(k)},
    )
    if with_moves:
        _attach(game, movetext)
    return game


def _attach(game: IngestGame, movetext: str) -> None:
    parsed = parse_movetext(movetext, game.start_fen)
    game.uci_moves = [m.uci() for m in parsed.moves]
    game.sans, game.clocks = parsed.sans, parsed.clocks


# Per-process state for _examine, set by _init_worker (also used in-process).
_STATE: dict[str, object] = {}


def _init_worker(settings: FilterSettings, players: list[Player], online_file: bool) -> None:
    _STATE.update(
        settings=settings,
        exempt=replace(settings, min_elo=None),
        index=PlayerIndex(players),
        online=online_file,
    )


def _examine(raw: bytes) -> tuple[str, object]:
    """Fully check and parse one screened game.

    Returns ("game", (game, elite)), ("reject", reason) or ("error", message).
    """
    text = raw.decode("utf-8", "replace")
    try:
        game = game_from_local_pgn(text, online_file=bool(_STATE["online"]), with_moves=False)
        if game is None:
            return "reject", "no_date"
        index: PlayerIndex = _STATE["index"]  # type: ignore[assignment]
        elite = bool(index.ids_for_game(game))
        settings: FilterSettings = _STATE["exempt" if elite else "settings"]  # type: ignore[assignment]
        reason = header_rejection(game, settings)
        if reason:
            return "reject", reason
        headers, movetext = split_pgn(text)
        plies = _as_int(headers.get("PlyCount"))
        if plies is not None and plies < settings.min_plies:
            return "reject", "too_short"
        _attach(game, movetext)
        return "game", (game, elite)
    except ValueError as exc:
        return "error", str(exc)


def elite_tokens(players: list[Player]) -> tuple[bytes, ...]:
    """Byte strings whose presence in a game's headers may mean an elite player took part.

    FIDE ids, surnames from over-the-board names and online handles, in their usual and
    lowercase spellings. A false hit only costs a full check; the full check decides.
    """
    tokens: set[bytes] = set()
    for player in players:
        for account in player.accounts:
            if not account.verified:
                continue
            if account.platform == "fide":
                tokens.add(b'FideId "' + account.handle.encode() + b'"')
                continue
            text = account.handle.split(",")[0] if account.platform == "otb" else account.handle
            tokens.update({text.strip().encode(), text.strip().lower().encode()})
    return tuple(sorted(tokens))


def mentions_elite(raw: bytes, tokens: tuple[bytes, ...]) -> bool:
    """True if any token appears in the game's header block."""
    end = raw.find(b"\n\n")
    end = len(raw) if end < 0 else end
    return any(raw.find(token, 0, end) >= 0 for token in tokens)


def _elo(raw: bytes, tag: bytes) -> int | None:
    i = raw.find(tag)
    if i < 0:
        return None
    start = i + len(tag)
    value = raw[start : raw.find(b'"', start)]
    return int(value) if value.isdigit() else None


def default_workers() -> int:
    return max(1, min(8, (os.cpu_count() or 2) - 2))


def ingest_file(
    session: IngestSession,
    path: Path,
    partition: str,
    players: list[Player],
    *,
    workers: int = 0,
    online: bool | None = None,
    batch: int = 8000,
    log_every: float = 30.0,
) -> int:
    """Import every useful game in ``path`` into ``partition``; returns games scanned.

    ``online`` marks every game as played online (default: when the file name says so).
    ``workers`` > 1 parses in that many processes.
    """
    online_file = "online" in path.name.lower() if online is None else online
    floor = session.settings.min_elo or 0
    tokens = elite_tokens(players)
    exempt = replace(session.settings, min_elo=None)
    init_args = (session.settings, players, online_file)
    start = time.monotonic()
    last = start
    scanned = screened = 0
    before = session.summary.added

    def consume(results: list[tuple[str, object]]) -> None:
        for status, payload in results:
            if status == "game":
                game, elite = payload  # type: ignore[misc]
                session.offer(game, partition, exempt if elite else None)
                if session.should_flush():
                    session.flush()
            elif status == "reject":
                session.reject(str(payload))
            else:
                session.error(f"{path.name}: {payload}")

    def candidates() -> Iterator[bytes]:
        nonlocal scanned, screened, last
        for raw in iter_raw_games(path):
            scanned += 1
            if elo_ok(
                _elo(raw, b'[WhiteElo "'), _elo(raw, b'[BlackElo "'), floor
            ) or mentions_elite(raw, tokens):
                screened += 1
                yield raw
            else:
                session.reject("min_elo")
            now = time.monotonic()
            if now - last >= log_every:
                last = now
                log.info(
                    "%s: scanned %s games, %s passed the screen, %s added (%.0f games/s)",
                    path.name,
                    f"{scanned:,}",
                    f"{screened:,}",
                    f"{session.summary.added + session.pending - before:,}",
                    scanned / (now - start),
                )

    if workers > 1:
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(workers, initializer=_init_worker, initargs=init_args) as pool:
            in_flight = None
            chunk: list[bytes] = []
            for raw in candidates():
                chunk.append(raw)
                if len(chunk) >= batch:
                    submitted = pool.map_async(_examine, chunk, chunksize=200)
                    if in_flight is not None:
                        consume(in_flight.get())
                    in_flight, chunk = submitted, []
            if chunk:
                submitted = pool.map_async(_examine, chunk, chunksize=200)
                if in_flight is not None:
                    consume(in_flight.get())
                in_flight = submitted
            if in_flight is not None:
                consume(in_flight.get())
    else:
        _init_worker(*init_args)
        for raw in candidates():
            consume([_examine(raw)])
    session.flush()
    log.info(
        "%s: done, scanned %s games, %s passed the screen, +%s games into %s",
        path.name,
        f"{scanned:,}",
        f"{screened:,}",
        f"{session.summary.added - before:,}",
        partition,
    )
    return scanned
