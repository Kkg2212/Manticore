"""Build a small throwaway project with stored games, for prep/dataset/training tests."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

from conftest import PLAYERS_YAML, TESTS, fixture_text, split_games
from manticore.config import load_config, load_players
from manticore.ingest.local_pgn import game_from_local_pgn
from manticore.ingest.pgn_store import PgnStore, format_pgn
from manticore.ingest.state import GameRow, StateDB, utc_now
from manticore.paths import Paths
from manticore.prep.shards import PrepSummary, run_prep

GAMES = split_games(fixture_text("lichess_games.pgn"))


@dataclass
class StoredGame:
    hash: str
    source: str
    month: str
    plies: int
    player_ids: str = ""


@dataclass
class Corpus:
    paths: Paths
    games: list[StoredGame] = field(default_factory=list)

    def store(
        self,
        text: str,
        *,
        source: str,
        partition: str,
        date: str,
        player_ids: str = "",
        white: str | None = None,
        black: str | None = None,
    ) -> StoredGame:
        game = game_from_local_pgn(text)
        assert game is not None
        game.source = source
        game.date = date
        if white:
            game.white = white
        if black:
            game.black = black
        game_hash = game.hash()
        store = PgnStore(self.paths)
        path = store.partition(source, partition, game.month)
        store.append([(path, format_pgn(game, game_hash))])
        row = GameRow(
            hash=game_hash,
            source=source,
            game_id=f"g{len(self.games)}",
            white=game.white,
            black=game.black,
            date=date,
            player_ids=player_ids,
            path=store.relative(path),
            plies=game.plies or 0,
            added_at=utc_now(),
        )
        with StateDB(self.paths.state_db) as state:
            state.insert_games([row])
        stored = StoredGame(game_hash, source, game.month, game.plies or 0, player_ids)
        self.games.append(stored)
        return stored


def build_corpus(paths: Paths) -> Corpus:
    """About 40 real games spread over sources and months.

    lichess_top: 2026-07..2026-10; local online file: 2026-08..2026-09; local OTB with two
    Carlsen games (one per colour); one chesscom game for the elite source.
    """
    corpus = Corpus(paths)
    texts = iter(GAMES)
    for month in ("2026-07", "2026-08", "2026-09", "2026-10"):
        for day in (3, 4, 5, 6, 7):
            corpus.store(
                next(texts), source="lichess_top", partition="someone", date=f"{month}-{day:02d}"
            )
    for month in ("2026-08", "2026-09"):
        for day in (10, 11, 12, 13):
            corpus.store(
                next(texts), source="local", partition="big_online", date=f"{month}-{day:02d}"
            )
    for day in (1, 2, 3, 4):
        corpus.store(next(texts), source="local", partition="otb_db", date=f"2025-01-{day:02d}")
    corpus.store(
        next(texts),
        source="local",
        partition="otb_db",
        date="2025-02-01",
        player_ids="carlsen",
        white="Carlsen, Magnus",
        black="Someone, A",
    )
    corpus.store(
        next(texts),
        source="local",
        partition="otb_db",
        date="2025-03-01",
        player_ids="carlsen",
        white="Other, B",
        black="Carlsen,Magnus",
    )
    corpus.store(
        next(texts),
        source="chesscom",
        partition="praggnanandhaa",
        date="2026-10-20",
        player_ids="praggnanandhaa",
        white="rpragchess",
        black="whoever",
    )
    return corpus


def prep_corpus(paths: Paths) -> PrepSummary:
    """Run prep in-process; one month per split, since the corpus months are tiny."""
    cfg = load_config(paths=paths, overrides=["data.min_split_games=1"])
    return run_prep(cfg, paths, load_players(paths=paths), workers=1)


def prepared_project(root: Path) -> Paths:
    """A throwaway project under ``root`` with the corpus stored and turned into shards."""
    (root / "config").mkdir(parents=True, exist_ok=True)
    shutil.copy(TESTS.parent / "config" / "default.yaml", root / "config" / "default.yaml")
    (root / "config" / "players.yaml").write_text(PLAYERS_YAML, encoding="utf-8")
    paths = Paths(root)
    build_corpus(paths)
    prep_corpus(paths)
    return paths
