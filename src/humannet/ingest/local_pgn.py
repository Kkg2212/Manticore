"""Import PGN files you downloaded yourself (e.g. over-the-board collections).

Games go through the same parsing, cleaning, filtering and dedup as every other source and
are stored under ``data/raw/local/{player}/{YYYY-MM}.pgn``. Over-the-board files usually
lack a time control and a termination tag, so games without a time control are kept and a
finished result counts as a normal ending.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from pathlib import Path

from humannet.ingest.filters import header_rejection
from humannet.ingest.game import (
    RESULTS,
    IngestGame,
    attach_moves,
    classify_speed,
    parse_time_control,
    split_pgn,
)
from humannet.ingest.session import IngestSession

log = logging.getLogger(__name__)

SOURCE = "local"
_KEEP = ("Event", "Site", "Round", "WhiteElo", "BlackElo", "TimeControl", "SetUp", "FEN")


def iter_pgn_texts(path: Path) -> Iterator[str]:
    """Yield the text of each game in a PGN file, reading it line by line."""
    lines: list[str] = []
    seen_moves = False
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("[Event ") and seen_moves:
                yield "".join(lines)
                lines, seen_moves = [], False
            lines.append(line)
            if line.strip() and not line.startswith("["):
                seen_moves = True
    if seen_moves:
        yield "".join(lines)


def fix_date(value: str) -> str | None:
    """``2001.01.??`` -> ``2001-01-01``; None when even the year is unknown."""
    match = re.fullmatch(r"(\d{4})[.-]([\d?]{2})[.-]([\d?]{2})", value.strip())
    if not match:
        return None
    year, month, day = match.groups()
    month = month if month.isdigit() and month != "00" else "01"
    day = day if day.isdigit() and day != "00" else "01"
    return f"{year}-{month}-{day}"


def _as_int(value: str | None) -> int | None:
    return int(value) if value and value.isdigit() else None


def game_from_local_pgn(text: str, with_moves: bool = True) -> IngestGame | None:
    """Build an IngestGame from one game's PGN text; None if it has no usable date."""
    headers, movetext = split_pgn(text)
    date = fix_date(headers.get("Date", "") or headers.get("UTCDate", ""))
    if date is None:
        return None
    base, increment = parse_time_control(headers.get("TimeControl"))
    result = headers.get("Result", "*")
    termination = "normal" if result in RESULTS else "unterminated"
    if headers.get("Termination", "").strip().lower() in ("abandoned", "rules infraction"):
        termination = headers["Termination"].strip().lower()
    start_fen = headers.get("FEN") if headers.get("SetUp") == "1" else None
    event, rnd = headers.get("Event", "?"), headers.get("Round", "?")
    game = IngestGame(
        source=SOURCE,
        platform="otb",
        game_id=f"{event} | {headers.get('Site', '?')} | {rnd}",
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
        speed=classify_speed(base, increment) if base is not None else None,
        termination=termination,
        start_fen=start_fen,
        headers={k: headers[k] for k in _KEEP if headers.get(k)},
    )
    if with_moves:
        attach_moves(game, movetext)
    return game


def ingest_file(session: IngestSession, path: Path, partition: str) -> None:
    """Import every game in ``path`` into the ``partition`` folder (normally a player_id)."""
    before = session.summary.added
    for i, text in enumerate(iter_pgn_texts(path), start=1):
        try:
            game = game_from_local_pgn(text, with_moves=False)
            if game is None:
                session.reject("no_date")
                continue
            reason = header_rejection(game, session.settings)
            if reason:
                session.reject(reason)
                continue
            attach_moves(game, split_pgn(text)[1])
        except ValueError as exc:
            session.error(f"{path.name} game {i}: {exc}")
            continue
        session.offer(game, partition)
        if session.should_flush():
            session.flush()
    session.flush()
    log.info("%s: +%d games into %s", path.name, session.summary.added - before, partition)
