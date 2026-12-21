"""Raw PGN storage, partitioned as ``data/raw/{source}/{player}/{YYYY-MM}.pgn``.

Games are written cleaned: a fixed set of headers, ``%clk`` as the only comment, no NAGs,
no evaluations. Every game carries ``[ManticoreHash]``; the state DB is the source of truth
for which games exist, so readers should skip hashes it does not know (a crash between a
file append and the DB commit can leave such orphans behind).
"""

from __future__ import annotations

import os
import re
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from manticore.ingest.game import IngestGame
from manticore.paths import Paths

HEADER_ORDER = (
    "UTCDate",
    "UTCTime",
    "WhiteElo",
    "BlackElo",
    "WhiteTitle",
    "BlackTitle",
    "WhiteFideId",
    "BlackFideId",
    "Variant",
    "TimeControl",
    "Termination",
    "SetUp",
    "FEN",
)
_UNSAFE = re.compile(r"[^a-z0-9_.-]")


def partition_name(name: str) -> str:
    """A player name turned into a safe directory name (lowercase, odd characters replaced)."""
    cleaned = _UNSAFE.sub("_", name.strip().lower()).strip(".")
    if not cleaned or not cleaned[0].isalnum():
        cleaned = "x" + cleaned
    return cleaned.replace("..", "_")


def format_clock(seconds: float) -> str:
    """Seconds as ``H:MM:SS``, with tenths only when there are some."""
    tenths = round(seconds * 10)
    whole, frac = divmod(tenths, 10)
    hours, rest = divmod(whole, 3600)
    minutes, secs = divmod(rest, 60)
    text = f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{text}.{frac}" if frac else text


def format_movetext(
    sans: list[str], clocks: list[float | None], result: str, white_first: bool = True
) -> str:
    parts = []
    ply = 0 if white_first else 1
    need_number = True
    for san, clock in zip(sans, clocks, strict=True):
        number = ply // 2 + 1
        if ply % 2 == 0:
            parts.append(f"{number}. {san}")
        elif need_number:
            parts.append(f"{number}... {san}")
        else:
            parts.append(san)
        need_number = clock is not None
        if clock is not None:
            parts.append(f"{{ [%clk {format_clock(clock)}] }}")
        ply += 1
    parts.append(result)
    return " ".join(parts)


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def format_pgn(game: IngestGame, game_hash: str) -> str:
    """Clean PGN text for one game, ending with a blank line."""
    if game.sans is None or game.clocks is None:
        raise ValueError("game has no parsed moves")
    tags = {
        "Event": game.headers.get("Event", "?"),
        "Site": game.headers.get("Site", "?"),
        "Date": game.date.replace("-", "."),
        "Round": game.headers.get("Round", "-"),
        "White": game.white,
        "Black": game.black,
        "Result": game.result,
    }
    for name in HEADER_ORDER:
        if game.headers.get(name):
            tags[name] = game.headers[name]
    tags["ManticoreSource"] = game.source
    tags["ManticoreHash"] = game_hash
    head = "\n".join(f'[{name} "{_escape(str(value))}"]' for name, value in tags.items())
    white_first = game.start_fen is None or " w " in game.start_fen
    body = format_movetext(game.sans, game.clocks, game.result, white_first)
    return f"{head}\n\n{body}\n\n"


class PgnStore:
    """Appends cleaned games to their partition files."""

    def __init__(self, paths: Paths) -> None:
        self.paths = paths

    def partition(self, source: str, player: str, month: str) -> Path:
        return self.paths.raw_pgn(source, partition_name(player), month)

    def relative(self, path: Path) -> str:
        return path.relative_to(self.paths.raw).as_posix()

    def append(self, entries: Iterable[tuple[Path, str]]) -> None:
        """Append PGN texts to their files, fsyncing each file once."""
        grouped: dict[Path, list[str]] = defaultdict(list)
        for path, text in entries:
            grouped[path].append(text)
        for path, texts in grouped.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as fh:
                fh.write("".join(texts))
                fh.flush()
                os.fsync(fh.fileno())
