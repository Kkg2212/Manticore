"""The source-independent game record every ingester produces, plus PGN parsing helpers."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

import chess

RESULTS = ("1-0", "0-1", "1/2-1/2")

_HEADER_RE = re.compile(r'^\[([A-Za-z0-9_]+)\s+"((?:[^"\\]|\\.)*)"\]\s*$')
_TOKEN_RE = re.compile(
    r"(?P<comment>\{[^}]*\})|(?P<nag>\$\d+)|(?P<number>\d+\.(?:\.\.)?)"
    r"|(?P<result>1-0|0-1|1/2-1/2|\*)|(?P<open>\()|(?P<close>\))|(?P<san>[^\s{}()$;]+)"
)
_CLK_RE = re.compile(r"\[%clk\s+(\d+):(\d{1,2}):(\d{1,2}(?:\.\d+)?)\]")
_ANNOTATION_RE = re.compile(r"[!?]+$")


@dataclass
class IngestGame:
    """One human game, normalised across sources.

    ``moves`` are legal python-chess moves and ``sans`` the matching SAN strings. ``clocks``
    holds the mover's remaining seconds after each move, where the source records it.
    Engine evaluations, NAGs and other comments are never kept.
    """

    source: str
    platform: str
    game_id: str
    white: str
    black: str
    result: str
    date: str
    rated: bool
    variant: str = "standard"
    white_elo: int | None = None
    black_elo: int | None = None
    base_seconds: int | None = None
    increment: int = 0
    speed: str | None = None
    termination: str = "unknown"
    start_fen: str | None = None
    moves: list[chess.Move] | None = None
    sans: list[str] | None = None
    clocks: list[float | None] | None = None
    headers: dict[str, str] = field(default_factory=dict)
    player_ids: tuple[str, ...] = ()
    # Moves as UCI strings, used instead of ``moves`` when games cross process boundaries.
    uci_moves: list[str] | None = None

    @property
    def plies(self) -> int | None:
        if self.moves is not None:
            return len(self.moves)
        return None if self.uci_moves is None else len(self.uci_moves)

    @property
    def month(self) -> str:
        return self.date[:7]

    def uci(self) -> list[str]:
        if self.uci_moves is not None:
            return self.uci_moves
        if self.moves is None:
            raise ValueError("game has no parsed moves")
        return [m.uci() for m in self.moves]

    def hash(self) -> str:
        return game_hash(self.date, self.white, self.black, self.uci())


@dataclass
class ParsedMoves:
    moves: list[chess.Move]
    sans: list[str]
    clocks: list[float | None]
    result: str | None


def game_hash(date: str, white: str, black: str, uci_moves: list[str]) -> str:
    """SHA-1 over date, both player names (case-insensitive) and the UCI move list.

    The same game fetched from two sources hashes the same, which is how dedup works.
    """
    key = "|".join((date, white.strip().lower(), black.strip().lower(), " ".join(uci_moves)))
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


def normalize_date(value: str) -> str:
    """``2026.10.13`` or ``2026-10-13`` -> ``2026-10-13``; raises on unknown dates."""
    text = value.strip().replace(".", "-")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        raise ValueError(f"unusable date {value!r}")
    return text


def parse_time_control(value: str | None) -> tuple[int | None, int]:
    """``180+2`` -> (180, 2) and ``600`` -> (600, 0).

    Correspondence and daily controls (``-``, ``1/86400``) give (None, 0).
    """
    if not value or value in ("-", "?") or "/" in value:
        return None, 0
    base, _, increment = value.partition("+")
    try:
        return int(base), int(increment or 0)
    except ValueError:
        return None, 0


def classify_speed(base: int | None, increment: int) -> str:
    """Lichess speed categories from the estimated game length ``base + 40 * increment``."""
    if base is None:
        return "correspondence"
    estimate = base + 40 * increment
    if estimate < 30:
        return "ultrabullet"
    if estimate < 180:
        return "bullet"
    if estimate < 480:
        return "blitz"
    if estimate < 1500:
        return "rapid"
    return "classical"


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


def parse_headers(text: str) -> dict[str, str]:
    """PGN tag pairs from the header block of one game."""
    headers: dict[str, str] = {}
    for line in text.splitlines():
        match = _HEADER_RE.match(line.strip())
        if match:
            headers[match.group(1)] = match.group(2).replace('\\"', '"').replace("\\\\", "\\")
    return headers


def split_pgn(text: str) -> tuple[dict[str, str], str]:
    """Split the text of one PGN game into its headers and its movetext."""
    head, _, movetext = text.strip().partition("\n\n")
    return parse_headers(head), movetext.strip()


def _clock_seconds(comment: str) -> float | None:
    match = _CLK_RE.search(comment)
    if not match:
        return None
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def parse_movetext(text: str, start_fen: str | None = None) -> ParsedMoves:
    """Parse PGN movetext into legal moves, keeping only ``%clk`` from the comments.

    Variations, NAGs, annotation marks and every other comment (``%eval`` included) are
    dropped. Raises ``ValueError`` on an illegal or ambiguous move.
    """
    board = chess.Board(start_fen) if start_fen else chess.Board()
    moves: list[chess.Move] = []
    sans: list[str] = []
    clocks: list[float | None] = []
    result = None
    depth = 0
    for token in _TOKEN_RE.finditer(text):
        kind = token.lastgroup
        if kind == "open":
            depth += 1
        elif kind == "close":
            depth = max(depth - 1, 0)
        elif depth:
            continue
        elif kind == "comment":
            if moves and clocks[-1] is None:
                clocks[-1] = _clock_seconds(token.group())
        elif kind == "san":
            san = _ANNOTATION_RE.sub("", token.group())
            if not san:
                continue
            move = board.parse_san(san)
            board.push(move)
            moves.append(move)
            sans.append(san)
            clocks.append(None)
        elif kind == "result":
            result = token.group()
    return ParsedMoves(moves, sans, clocks, result)


def attach_moves(game: IngestGame, movetext: str) -> None:
    """Parse PGN movetext into ``game`` (moves, SAN and clocks)."""
    parsed = parse_movetext(movetext, game.start_fen)
    game.moves, game.sans, game.clocks = parsed.moves, parsed.sans, parsed.clocks


def parse_san_list(sans: list[str], start_fen: str | None = None) -> list[chess.Move]:
    """Validate a list of SAN moves (as in lichess NDJSON) and return the moves."""
    board = chess.Board(start_fen) if start_fen else chess.Board()
    moves = []
    for san in sans:
        move = board.parse_san(san)
        board.push(move)
        moves.append(move)
    return moves
