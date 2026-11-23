"""Monthly lichess database dumps (``.pgn.zst``), streamed and filtered on the fly.

Only games that pass the filters are written; the dump itself never touches the disk.
A cheap rating check runs on the raw bytes first, header filters next, and moves are only
parsed for games that survive both.

The files are a series of independent zstd frames (about 4.7 MB each). Progress is
checkpointed as the compressed offset of the frame the last handled game started in, plus
how many games starting in that frame were handled, so an interrupted month resumes with
an HTTP range request instead of starting over.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from datetime import date

import httpx
import zstandard

from humannet.ingest.filters import elo_ok, header_rejection
from humannet.ingest.game import (
    IngestGame,
    attach_moves,
    classify_speed,
    normalize_date,
    parse_time_control,
    split_pgn,
)
from humannet.ingest.http import HttpClient, HttpError
from humannet.ingest.session import IngestSession
from humannet.paths import check_month

log = logging.getLogger(__name__)

SOURCE = "lichess_dump"
DUMP_URL = "https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst"
PARTITION = "all"
_GAME_MARK = b"\n\n[Event "
_KEEP_HEADERS = (
    "Event",
    "Site",
    "Round",
    "UTCDate",
    "UTCTime",
    "WhiteElo",
    "BlackElo",
    "WhiteTitle",
    "BlackTitle",
    "Variant",
    "TimeControl",
    "Termination",
    "SetUp",
    "FEN",
)


def dump_url(month: str) -> str:
    return DUMP_URL.format(month=check_month(month))


def latest_complete_month(today: date) -> str:
    """The month before ``today``'s month."""
    year, month = (today.year, today.month - 1) if today.month > 1 else (today.year - 1, 12)
    return f"{year:04d}-{month:02d}"


def iter_frames(chunks: Iterable[bytes], start_offset: int = 0) -> Iterator[tuple[int, bytes]]:
    """Decompress a zstd stream frame by frame.

    Yields ``(compressed offset of the frame, decompressed bytes)``. Skippable frames give
    no output. Raises ``ValueError`` if the stream stops in the middle of a frame.
    """
    dctx = zstandard.ZstdDecompressor()
    decoder = dctx.decompressobj()
    frame_start = fed = start_offset
    pending = False
    for chunk in chunks:
        fed += len(chunk)
        data = chunk
        while data:
            pending = True
            output = decoder.decompress(data)
            if output:
                yield frame_start, output
            if not decoder.eof:
                break
            data = decoder.unused_data
            frame_start = fed - len(data)
            decoder = dctx.decompressobj()
            pending = False
    if pending:
        raise ValueError("zstd stream ended in the middle of a frame")


class GameSplitter:
    """Cuts decompressed PGN text into whole games, tagging each with the frame it starts in.

    Anything before the first game start is dropped, which is exactly what a resume from
    the start of a frame (usually mid-game) needs.
    """

    def __init__(self) -> None:
        self._buf = b"\n\n"
        self._marks: list[tuple[int, int]] = []
        self._start: int | None = None
        self._start_frame = -1
        self._scan = 0

    def _frame_at(self, pos: int) -> int:
        frame = self._marks[0][1]
        for mark_pos, mark_frame in self._marks:
            if mark_pos > pos:
                break
            frame = mark_frame
        return frame

    def feed(self, frame: int, data: bytes) -> list[tuple[int, bytes]]:
        """Add decompressed bytes from ``frame``; return the games completed by them."""
        if not data:
            return []
        self._marks.append((len(self._buf), frame))
        self._buf += data
        games = []
        while True:
            i = self._buf.find(_GAME_MARK, self._scan)
            if i < 0:
                break
            if self._start is not None:
                games.append((self._start_frame, self._buf[self._start : i + 1]))
            self._start = i + 2
            self._start_frame = self._frame_at(self._start)
            self._scan = self._start
        self._scan = max(self._scan, len(self._buf) - len(_GAME_MARK) + 1)
        self._trim()
        return games

    def _trim(self) -> None:
        if self._start is not None:
            cut = self._start
        else:
            cut = max(0, len(self._buf) - len(_GAME_MARK) + 1)
        if cut <= 0:
            return
        self._buf = self._buf[cut:]
        if self._start is not None:
            self._start -= cut
        self._scan = max(0, self._scan - cut)
        marks: list[tuple[int, int]] = []
        for pos, frame in self._marks:
            if pos <= cut:
                marks = [(0, frame)]
            else:
                marks.append((pos - cut, frame))
        self._marks = marks

    def finish(self) -> list[tuple[int, bytes]]:
        """The last game, once the stream is over."""
        if self._start is None:
            return []
        tail = self._buf[self._start :].rstrip()
        return [(self._start_frame, tail + b"\n")] if tail else []


def _int_header(raw: bytes, tag: bytes) -> int | None:
    i = raw.find(tag)
    if i < 0:
        return None
    start = i + len(tag)
    value = raw[start : raw.find(b'"', start)]
    return int(value) if value.isdigit() else None


def quick_elos(raw: bytes) -> tuple[int | None, int | None]:
    """Both ratings straight from the raw game bytes, without parsing anything else."""
    return _int_header(raw, b'[WhiteElo "'), _int_header(raw, b'[BlackElo "')


def _as_int(value: str | None) -> int | None:
    return int(value) if value and value.isdigit() else None


def game_from_lichess_pgn(text: str, source: str = SOURCE, with_moves: bool = True) -> IngestGame:
    """Build an IngestGame from lichess-style PGN; ``with_moves=False`` skips move parsing."""
    headers, movetext = split_pgn(text)
    start_fen = headers.get("FEN") if headers.get("SetUp") == "1" else None
    base, increment = parse_time_control(headers.get("TimeControl"))
    variant = headers.get("Variant", "Standard").strip().lower().replace(" ", "")
    game = IngestGame(
        source=source,
        platform="lichess",
        game_id=headers.get("Site", "").rstrip("/").rsplit("/", 1)[-1],
        white=headers.get("White", ""),
        black=headers.get("Black", ""),
        result=headers.get("Result", "*"),
        date=normalize_date(headers.get("UTCDate") or headers.get("Date", "")),
        # The "rated" dumps hold rated games only; named events such as Titled Arenas
        # don't start their Event tag with "Rated", so only an explicit "Casual" counts.
        rated=not headers.get("Event", "").lower().startswith("casual"),
        variant=variant,
        white_elo=_as_int(headers.get("WhiteElo")),
        black_elo=_as_int(headers.get("BlackElo")),
        base_seconds=base,
        increment=increment,
        speed=classify_speed(base, increment),
        termination=headers.get("Termination", "unknown").strip().lower(),
        start_fen=start_fen,
        headers={k: headers[k] for k in _KEEP_HEADERS if headers.get(k)},
    )
    if with_moves:
        attach_moves(game, movetext)
    return game


def consider(session: IngestSession, raw: bytes, min_elo: int) -> bool:
    """Run one raw dump game through the cheap checks, then the full pipeline."""
    white_elo, black_elo = quick_elos(raw)
    if not elo_ok(white_elo, black_elo, min_elo):
        session.reject("min_elo")
        return False
    text = raw.decode("utf-8", "replace")
    try:
        game = game_from_lichess_pgn(text, with_moves=False)
        reason = header_rejection(game, session.settings)
        if reason:
            session.reject(reason)
            return False
        attach_moves(game, split_pgn(text)[1])
    except ValueError as exc:
        session.error(f"unusable dump game: {exc}")
        return False
    return session.offer(game, PARTITION)


@dataclass
class DumpCursor:
    """Progress through one month's dump."""

    frame: int = 0
    skip: int = 0
    scanned: int = 0
    accepted: int = 0
    complete: bool = False
    bytes: int = 0  # furthest compressed offset streamed so far

    @classmethod
    def load(cls, text: str | None) -> DumpCursor:
        return cls(**json.loads(text)) if text else cls()

    def dumps(self) -> str:
        return json.dumps(asdict(self))


class _Progress:
    def __init__(self, month: str, start: int, every: float) -> None:
        self.month = month
        self.start = start
        self.received = 0
        self.total = 0
        self.every = every
        self.t0 = self.last = time.monotonic()

    def count(self, chunks: Iterable[bytes]) -> Iterator[bytes]:
        for chunk in chunks:
            self.received += len(chunk)
            yield chunk

    def maybe_log(self, cursor: DumpCursor, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self.last < self.every:
            return
        self.last = now
        done = self.start + self.received
        rate = self.received / max(now - self.t0, 1e-9) / 1e6
        share = cursor.accepted / max(cursor.scanned, 1)
        log.info(
            "%s: %.2f / %.2f GB, %.1f MB/s, scanned %s games, accepted %s (%.2f%%)",
            self.month,
            done / 1e9,
            self.total / 1e9,
            rate,
            f"{cursor.scanned:,}",
            f"{cursor.accepted:,}",
            100 * share,
        )


def _stream_month(
    session: IngestSession,
    client: HttpClient,
    month: str,
    cursor: DumpCursor,
    *,
    min_elo: int,
    max_games: int,
    max_bytes: int,
    chunk_size: int,
    log_every: float,
) -> None:
    """One pass over a month from the cursor; returns when done, capped or on an error."""
    key = (SOURCE, month)
    # in_frame counts games starting in `frame` that are already handled, this run or before.
    frame, in_frame, to_skip = cursor.frame, cursor.skip, cursor.skip
    headers = {"Range": f"bytes={cursor.frame}-"} if cursor.frame else None
    progress = _Progress(month, cursor.frame, log_every)

    def checkpoint() -> dict[tuple[str, str], str]:
        cursor.frame, cursor.skip = frame, in_frame
        cursor.bytes = max(cursor.bytes, progress.start + progress.received)
        return {key: cursor.dumps()}

    def handle(game_frame: int, raw: bytes) -> bool:
        nonlocal frame, in_frame, to_skip
        if game_frame != frame:
            frame, in_frame, to_skip = game_frame, 0, 0
        if to_skip:
            to_skip -= 1
            return False
        in_frame += 1
        cursor.scanned += 1
        if consider(session, raw, min_elo):
            cursor.accepted += 1
        if session.should_flush():
            session.flush(checkpoint())
        progress.maybe_log(cursor)
        if max_games and cursor.accepted >= max_games:
            log.info("%s: reached the cap of %s accepted games", month, f"{max_games:,}")
            return True
        if max_bytes and progress.start + progress.received >= max_bytes:
            log.info("%s: reached the cap of %.2f GB streamed", month, max_bytes / 1e9)
            return True
        return False

    try:
        with client.stream(dump_url(month), headers=headers, allow_404=True) as response:
            if response is None:
                session.error(f"no dump published for {month} yet")
                return
            if cursor.frame and response.status_code != 206:
                raise HttpError(f"{month}: server ignored the range request", response.status_code)
            progress.total = cursor.frame + int(response.headers.get("content-length", 0))
            splitter = GameSplitter()
            chunks = progress.count(response.iter_bytes(chunk_size))
            for frame_offset, data in iter_frames(chunks, cursor.frame):
                for game_frame, raw in splitter.feed(frame_offset, data):
                    if handle(game_frame, raw):
                        return
            for game_frame, raw in splitter.finish():
                if handle(game_frame, raw):
                    return
            cursor.complete = True
    finally:
        session.flush(checkpoint())
        progress.maybe_log(cursor, force=True)


def ingest_month(
    session: IngestSession,
    client: HttpClient,
    month: str,
    *,
    min_elo: int,
    max_games: int,
    max_bytes: int = 0,
    chunk_size: int = 1 << 20,
    log_every: float = 30.0,
    attempts: int = 5,
) -> DumpCursor:
    """Stream one month until it is complete, ``max_games`` games have been accepted or
    ``max_bytes`` compressed bytes of the file have been streamed (0 = no cap).

    Both caps are totals for the month, so a later run with the same caps adds nothing and
    a bigger cap continues where the last run stopped. Dropped connections resume from the
    last checkpoint, up to ``attempts`` times.
    """
    for attempt in range(1, attempts + 1):
        cursor = DumpCursor.load(session.state.get_cursor(SOURCE, month))
        if cursor.complete:
            log.info("%s: already complete (%s games accepted)", month, f"{cursor.accepted:,}")
            return cursor
        if max_games and cursor.accepted >= max_games:
            log.info("%s: cap of %s games reached", month, f"{max_games:,}")
            return cursor
        if max_bytes and cursor.bytes >= max_bytes:
            log.info("%s: cap of %.2f GB already streamed", month, max_bytes / 1e9)
            return cursor
        try:
            _stream_month(
                session,
                client,
                month,
                cursor,
                min_elo=min_elo,
                max_games=max_games,
                max_bytes=max_bytes,
                chunk_size=chunk_size,
                log_every=log_every,
            )
            return cursor
        except (httpx.TransportError, HttpError, ValueError) as exc:
            if attempt == attempts:
                session.error(f"{month}: giving up after {attempts} attempts: {exc}")
                return cursor
            log.warning("%s: stream broke (%s); resuming from the last checkpoint", month, exc)
    raise AssertionError("unreachable")


def ingest_dump(
    session: IngestSession,
    client: HttpClient,
    months: list[str],
    *,
    min_elo: int,
    max_games: int,
    max_bytes: int = 0,
) -> None:
    for month in months:
        ingest_month(
            session, client, month, min_elo=min_elo, max_games=max_games, max_bytes=max_bytes
        )
