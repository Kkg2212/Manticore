"""Plumbing shared by every source: filtering, dedup, storage, cursors and counters."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from humannet.config import Player
from humannet.ingest.filters import FilterSettings, first_rejection
from humannet.ingest.game import IngestGame
from humannet.ingest.pgn_store import PgnStore, format_pgn
from humannet.ingest.state import GameRow, StateDB, utc_now

log = logging.getLogger(__name__)


def name_key(platform: str, name: str) -> str:
    """Lookup key for a player name. Online handles compare case-insensitively; OTB names
    ("Carlsen,Magnus", "Carlsen, M.", "Magnus Carlsen") reduce to surname + first initial."""
    if platform != "otb":
        return name.strip().lower()
    text = name.strip().lower()
    if "," in text:
        surname, _, first = text.partition(",")
    else:
        *firsts, surname = text.split() or [""]
        first = " ".join(firsts)
    first = first.strip(" .")
    return f"{surname.strip()} {first[:1]}".strip()


class PlayerIndex:
    """Maps verified platform accounts to elite ``player_id``s."""

    def __init__(self, players: list[Player]) -> None:
        self._by_account: dict[tuple[str, str], str] = {}
        self._accounts: dict[str, list[tuple[str, str]]] = {}
        for player in players:
            for account in player.accounts:
                if account.verified:
                    key = (account.platform, name_key(account.platform, account.handle))
                    self._by_account[key] = player.player_id
                    self._accounts.setdefault(account.platform, []).append(
                        (player.player_id, account.handle)
                    )

    def accounts(self, platform: str) -> list[tuple[str, str]]:
        """(player_id, handle) for every verified account on ``platform``."""
        return list(self._accounts.get(platform, []))

    def ids_for(self, platform: str, *names: str) -> tuple[str, ...]:
        found = (self._by_account.get((platform, name_key(platform, name))) for name in names)
        return tuple(sorted({pid for pid in found if pid}))


@dataclass
class IngestSummary:
    source: str
    added: int = 0
    duplicates: int = 0
    rejected: Counter[str] = field(default_factory=Counter)
    errors: list[str] = field(default_factory=list)
    started_at: str = field(default_factory=utc_now)

    def describe(self) -> str:
        rejected = ", ".join(f"{k} {v:,}" for k, v in self.rejected.most_common()) or "none"
        return (
            f"{self.source}: added {self.added:,}, duplicates {self.duplicates:,}, "
            f"rejected [{rejected}], errors {len(self.errors)}"
        )


class IngestSession:
    """Collects games for one source and commits them in batches.

    :meth:`flush` appends the batch to the PGN files, then inserts the rows and moves the
    cursors in a single DB transaction, so a cursor never runs ahead of the games it covers.
    """

    def __init__(
        self,
        source: str,
        state: StateDB,
        store: PgnStore,
        settings: FilterSettings,
        players: PlayerIndex,
        batch_size: int = 500,
    ) -> None:
        self.state = state
        self.store = store
        self.settings = settings
        self.players = players
        self.batch_size = batch_size
        self.summary = IngestSummary(source)
        self._pending: list[tuple[GameRow, Path, str]] = []
        self._pending_hashes: set[str] = set()

    @property
    def pending(self) -> int:
        return len(self._pending)

    def should_flush(self) -> bool:
        return len(self._pending) >= self.batch_size

    def reject(self, reason: str) -> None:
        self.summary.rejected[reason] += 1

    def error(self, message: str) -> None:
        self.summary.errors.append(message)
        log.warning(message)

    def offer(self, game: IngestGame, partition: str) -> bool:
        """Filter, dedup and queue one game; True if it will be added."""
        reason = first_rejection(game, self.settings)
        if reason:
            self.reject(reason)
            return False
        game_hash = game.hash()
        if game_hash in self._pending_hashes or self.state.has_game(game_hash):
            self.summary.duplicates += 1
            return False
        game.player_ids = self.players.ids_for(game.platform, game.white, game.black)
        path = self.store.partition(game.source, partition, game.month)
        row = GameRow(
            hash=game_hash,
            source=game.source,
            game_id=game.game_id,
            white=game.white,
            black=game.black,
            date=game.date,
            player_ids=",".join(game.player_ids),
            path=self.store.relative(path),
            plies=game.plies or 0,
            added_at=utc_now(),
        )
        self._pending.append((row, path, format_pgn(game, game_hash)))
        self._pending_hashes.add(game_hash)
        return True

    def flush(self, cursors: Mapping[tuple[str, str], str] | None = None) -> int:
        """Write queued games and move ``cursors`` ({(source, key): value}) atomically."""
        self.store.append((path, text) for _, path, text in self._pending)
        with self.state.transaction():
            added = self.state.insert_games(row for row, _, _ in self._pending)
            for (source, key), value in (cursors or {}).items():
                self.state.set_cursor(source, key, value)
        self.summary.added += added
        self._pending.clear()
        self._pending_hashes.clear()
        return added

    def finish(self) -> IngestSummary:
        """Flush anything left (without cursor moves) and log the run."""
        if self._pending:
            self.flush()
        s = self.summary
        self.state.record_run(s.source, s.started_at, s.added, s.duplicates, s.rejected, s.errors)
        log.info(s.describe())
        return s
