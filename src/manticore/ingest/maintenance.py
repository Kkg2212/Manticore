"""Housekeeping over the stored games (``manticore maintain``).

- Re-checks every stored game against the human-only rules (BOT accounts, engine-named
  players over the board) and removes the ones that fail, so a rule added later also cleans
  data ingested before it.
- Builds the cross-source dedup keys for games that have none, then removes duplicates the
  keys reveal, keeping the best copy (API sources first: they carry clocks and exact dates).
- Drops PGN texts the index does not know (left behind by an interrupted run) and repeated
  texts.

The index is updated before files are rewritten: a crash in between only leaves orphan
texts, which the next run removes.
"""

from __future__ import annotations

import logging
import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from manticore.ingest.filters import FilterSettings, is_human
from manticore.ingest.game import IngestGame, normalize_date, parse_movetext, split_pgn
from manticore.ingest.local_pgn import is_online, iter_pgn_texts
from manticore.ingest.session import PlayerIndex, dedup_keys
from manticore.ingest.state import StateDB
from manticore.paths import Paths

log = logging.getLogger(__name__)

_PLATFORMS = {
    "chesscom": "chesscom",
    "lichess_dump": "lichess",
    "lichess_top": "lichess",
    "lichess_elite": "lichess",
}
# Which copy of a duplicated game to keep: lower is better.
_KEEP_ORDER = {"chesscom": 0, "lichess_elite": 1, "lichess_top": 2, "lichess_dump": 3, "local": 4}


@dataclass
class MaintenanceReport:
    files: int = 0
    games: int = 0
    removed: Counter[str] = field(default_factory=Counter)
    duplicates: Counter[str] = field(default_factory=Counter)
    orphans: int = 0
    missing: int = 0
    keyed: int = 0
    files_rewritten: int = 0

    def describe(self) -> str:
        def fmt(counter: Counter[str]) -> str:
            return ", ".join(f"{s} {n:,}" for s, n in counter.most_common()) or "none"

        return (
            f"checked {self.games:,} games in {self.files:,} files; removed non-human games: "
            f"{fmt(self.removed)}; removed duplicates: {fmt(self.duplicates)}; orphan texts "
            f"dropped {self.orphans:,}; indexed games without a text {self.missing:,}; games "
            f"newly keyed {self.keyed:,}; files rewritten {self.files_rewritten:,}"
        )


def stored_game(text: str, source: str, path: Path) -> tuple[IngestGame, str]:
    """A header-only IngestGame for a stored text, plus its movetext."""
    headers, movetext = split_pgn(text)
    platform = _PLATFORMS.get(source, "otb")
    if source == "local" and ("online" in path.parent.name or is_online(headers)):
        platform = "online"
    game = IngestGame(
        source=source,
        platform=platform,
        game_id="",
        white=headers.get("White", ""),
        black=headers.get("Black", ""),
        result=headers.get("Result", "*"),
        date=normalize_date(headers.get("Date", "")),
        rated=True,
        start_fen=headers.get("FEN") if headers.get("SetUp") == "1" else None,
        headers=headers,
    )
    return game, movetext


def _hash_of(text: str) -> str:
    return split_pgn(text)[0].get("ManticoreHash", "")


def _rewrite(path: Path, wanted: set[str]) -> None:
    """Rewrite one file keeping the first text of each wanted game and nothing else."""
    keep, remaining = [], set(wanted)
    for text in iter_pgn_texts(path):
        game_hash = _hash_of(text)
        if game_hash in remaining:
            remaining.discard(game_hash)
            keep.append(text)
    if not keep:
        path.unlink()
        return
    tmp = path.with_suffix(".pgn.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write("".join(keep))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def maintain(paths: Paths, state: StateDB, players: PlayerIndex) -> MaintenanceReport:
    report = MaintenanceReport()
    rows = state.query("SELECT hash, source, added_at FROM games")
    sources = {h: s for h, s, _ in rows}
    added_at = {h: a for h, _, a in rows}
    keyless = state.keyless_games()
    settings = FilterSettings()
    non_human: set[str] = set()
    seen: set[str] = set()
    files_with: dict[Path, set[str]] = {}
    dirty: set[Path] = set()
    new_keys: list[tuple[str, str]] = []

    # Pass 1: read every stored game once.
    for path in sorted(paths.raw.rglob("*.pgn")):
        report.files += 1
        hashes: set[str] = set()
        for text in iter_pgn_texts(path):
            game_hash = _hash_of(text)
            if game_hash not in sources or game_hash in seen:
                report.orphans += 1
                dirty.add(path)
                continue
            seen.add(game_hash)
            hashes.add(game_hash)
            report.games += 1
            game, movetext = stored_game(text, sources[game_hash], path)
            if not is_human(game, settings):
                non_human.add(game_hash)
                report.removed[sources[game_hash]] += 1
                continue
            if game_hash in keyless:
                game.uci_moves = [m.uci() for m in parse_movetext(movetext, game.start_fen).moves]
                new_keys.extend((key, game_hash) for key in dedup_keys(game, players))
                report.keyed += 1
        files_with[path] = hashes
    report.missing = len(set(sources) - seen)

    # Index: drop non-human games, add keys, then resolve the duplicates they reveal.
    with state.transaction():
        state.delete_games(non_human)
        state.insert_keys(new_keys)
    duplicates: set[str] = set()
    for group in state.duplicate_groups():
        keeper = min(group, key=lambda h: (_KEEP_ORDER.get(sources[h], 9), added_at[h], h))
        for game_hash in group - {keeper}:
            duplicates.add(game_hash)
            report.duplicates[sources[game_hash]] += 1
    state.delete_games(duplicates)

    # Pass 2: rewrite only the files that changed.
    drop = non_human | duplicates
    for path, hashes in files_with.items():
        if path in dirty or hashes & drop:
            _rewrite(path, hashes - drop)
            report.files_rewritten += 1
    log.info(report.describe())
    return report
