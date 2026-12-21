"""Shared game-quality filters.

Each filter is a small named predicate. :func:`first_rejection` runs them in order and
returns the name of the first one a game fails, and ingest summaries count rejections by
that name. Header filters need no moves, so the dump streamer can run them before paying
for move parsing.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import chess

from manticore.config import Config
from manticore.ingest.game import RESULTS, IngestGame, classify_speed
from manticore.known_engines import looks_like_engine

CLEAN_TERMINATIONS = frozenset({"normal", "time forfeit"})
UNKNOWN_NAMES = frozenset({"", "?", "-", "anonymous", "unknown", "nn"})
BULLET_SPEEDS = frozenset({"bullet", "ultrabullet"})


@dataclass(frozen=True)
class FilterSettings:
    min_plies: int = 20
    min_base_seconds: int = 180
    include_bullet: bool = False
    allow_variants: bool = False
    min_elo: int | None = None
    # Over-the-board files rarely record a time control; False lets such games through.
    require_time_control: bool = True

    @classmethod
    def from_config(cls, cfg: Config, *, min_elo: int | None = None) -> FilterSettings:
        data = cfg.data
        return cls(
            min_plies=data.min_plies,
            min_base_seconds=data.min_base_seconds,
            include_bullet=data.include_bullet,
            allow_variants=data.allow_variants,
            min_elo=min_elo,
        )


Filter = Callable[[IngestGame, FilterSettings], bool]


def elo_ok(white: int | None, black: int | None, min_elo: int) -> bool:
    """Both ratings known and at least ``min_elo``."""
    return white is not None and black is not None and white >= min_elo and black >= min_elo


def has_min_elo(game: IngestGame, s: FilterSettings) -> bool:
    return s.min_elo is None or elo_ok(game.white_elo, game.black_elo, s.min_elo)


def is_standard_chess(game: IngestGame, s: FilterSettings) -> bool:
    if s.allow_variants:
        return True
    return game.variant == "standard" and game.start_fen in (None, chess.STARTING_FEN)


def is_rated(game: IngestGame, s: FilterSettings) -> bool:
    return game.rated


def is_finished(game: IngestGame, s: FilterSettings) -> bool:
    return game.result in RESULTS


def has_clean_termination(game: IngestGame, s: FilterSettings) -> bool:
    """Normal endings and time forfeits only: no abandoned games, cheating or other forfeits."""
    return game.termination in CLEAN_TERMINATIONS


def is_human(game: IngestGame, s: FilterSettings) -> bool:
    """No BOT accounts; over the board, no engine-named player without a FIDE id or title.

    Online, names are free-form handles (an engine-sounding handle is still a person) and
    engines must use BOT accounts, so only the title counts there.
    """
    for side, name in (("White", game.white), ("Black", game.black)):
        title = game.headers.get(f"{side}Title", "").strip().upper()
        if title == "BOT":
            return False
        if (
            game.platform == "otb"
            and not title
            and not game.headers.get(f"{side}FideId")
            and looks_like_engine(name)
        ):
            return False
    return True


def not_correspondence(game: IngestGame, s: FilterSettings) -> bool:
    """Correspondence and daily chess allow (or can't rule out) engine help."""
    return game.speed != "correspondence"


def has_known_speed(game: IngestGame, s: FilterSettings) -> bool:
    """Online games must say how fast they were, so bullet can't slip in unlabelled."""
    return game.platform != "online" or game.speed is not None


def has_known_players(game: IngestGame, s: FilterSettings) -> bool:
    white, black = game.white.strip().lower(), game.black.strip().lower()
    return white not in UNKNOWN_NAMES and black not in UNKNOWN_NAMES and white != black


def has_min_base_time(game: IngestGame, s: FilterSettings) -> bool:
    if game.base_seconds is None:
        return not s.require_time_control
    return game.base_seconds >= s.min_base_seconds


def is_not_bullet(game: IngestGame, s: FilterSettings) -> bool:
    if s.include_bullet:
        return True
    speed = game.speed or classify_speed(game.base_seconds, game.increment)
    return speed not in BULLET_SPEEDS


def has_min_plies(game: IngestGame, s: FilterSettings) -> bool:
    return game.plies is not None and game.plies >= s.min_plies


HEADER_FILTERS: tuple[tuple[str, Filter], ...] = (
    ("min_elo", has_min_elo),
    ("variant", is_standard_chess),
    ("unrated", is_rated),
    ("unfinished", is_finished),
    ("termination", has_clean_termination),
    ("unknown_player", has_known_players),
    ("engine", is_human),
    ("correspondence", not_correspondence),
    ("unknown_speed", has_known_speed),
    ("base_time", has_min_base_time),
    ("bullet", is_not_bullet),
)
MOVE_FILTERS: tuple[tuple[str, Filter], ...] = (("too_short", has_min_plies),)


def header_rejection(game: IngestGame, settings: FilterSettings) -> str | None:
    """Name of the first header filter the game fails, or None."""
    for name, check in HEADER_FILTERS:
        if not check(game, settings):
            return name
    return None


def first_rejection(game: IngestGame, settings: FilterSettings) -> str | None:
    """Name of the first filter (header filters, then move filters) the game fails, or None."""
    reason = header_rejection(game, settings)
    if reason:
        return reason
    for name, check in MOVE_FILTERS:
        if not check(game, settings):
            return name
    return None
