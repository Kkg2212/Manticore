"""`manticore maintain`: human-only re-check, orphan removal and dedup key backfill."""

from __future__ import annotations

from pathlib import Path

from manticore.config import Account, Player, load_config, load_players
from manticore.ingest.game import IngestGame, parse_movetext
from manticore.ingest.maintenance import maintain
from manticore.ingest.pgn_store import PgnStore, format_pgn
from manticore.ingest.runner import run_ingest
from manticore.ingest.session import PlayerIndex
from manticore.ingest.state import GameRow, StateDB
from manticore.paths import Paths

MOVES = "1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nf6 5. Nc3 a6 6. Be3 e5 7. Nb3 Be6 8. f3 Be7"


def legacy_game(white: str, black: str, **headers: str) -> IngestGame:
    """A game as an older run would have stored it, before the BOT filter existed."""
    parsed = parse_movetext(MOVES + " 9. Qd2 O-O 10. O-O-O Nbd7 11. g4 b5")
    return IngestGame(
        source="lichess_dump",
        platform="lichess",
        game_id="g",
        white=white,
        black=black,
        result="1-0",
        date="2026-08-01",
        rated=True,
        moves=parsed.moves,
        sans=parsed.sans,
        clocks=parsed.clocks,
        headers={"Event": "Rated Blitz game", "TimeControl": "180+0", **headers},
    )


def store_without_filters(paths: Paths, state: StateDB, game: IngestGame) -> str:
    store = PgnStore(paths)
    path = store.partition(game.source, "all", game.month)
    game_hash = game.hash()
    store.append([(path, format_pgn(game, game_hash))])
    row = GameRow(
        game_hash,
        game.source,
        game.game_id,
        game.white,
        game.black,
        game.date,
        "",
        store.relative(path),
        game.plies or 0,
        "t",
    )
    state.insert_games([row])
    return game_hash


def test_maintain_removes_bots_and_orphans_and_builds_keys(project: Paths, tmp_path: Path) -> None:
    project.ensure_dirs()
    players = PlayerIndex(load_players(paths=project))
    with StateDB(project.state_db) as state:
        human = store_without_filters(project, state, legacy_game("alice", "bob"))
        bot = store_without_filters(
            project, state, legacy_game("alice", "StockBot", BlackTitle="BOT")
        )
        path = project.raw / "lichess_dump" / "all" / "2026-08.pgn"
        orphan = format_pgn(legacy_game("carol", "dave"), "0" * 40)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(orphan)

        report = maintain(project, state, players)
        assert report.removed == {"lichess_dump": 1}
        assert report.orphans == 1 and report.missing == 0
        assert report.keyed == 1 and report.files_rewritten == 1
        assert state.has_game(human) and not state.has_game(bot)
        text = path.read_text()
        assert human in text and bot not in text and "carol" not in text

        again = maintain(project, state, players)
        assert (sum(again.removed.values()), again.orphans, again.keyed) == (0, 0, 0)
        assert again.files_rewritten == 0


def test_keys_from_maintain_catch_later_duplicates(project: Paths, tmp_path: Path) -> None:
    project.ensure_dirs()
    with StateDB(project.state_db) as state:
        store_without_filters(project, state, legacy_game("alice", "bob"))
        maintain(project, state, PlayerIndex(load_players(paths=project)))
    pgn = (
        '[Event "Blitz"]\n[Site "Lichess"]\n[Date "2026.08.01"]\n[White "Alice"]\n'
        '[Black "Bob"]\n[Result "1-0"]\n[WhiteElo "2500"]\n[BlackElo "2500"]\n'
        f'[TimeControl "180+0"]\n\n{MOVES} 9. Qd2 O-O 10. O-O-O Nbd7 11. g4 b5 1-0\n\n'
    )
    (tmp_path / "again.pgn").write_text(pgn)
    (summary,) = run_ingest(load_config(), project, "local", files=[(tmp_path / "again.pgn", "x")])
    assert summary.duplicates == 1 and summary.added == 0


def test_duplicates_across_sources_keep_the_best_copy(project: Paths) -> None:
    project.ensure_dirs()
    carlsen = Player(
        "carlsen",
        1,
        "Magnus Carlsen",
        [Account("chesscom", "MagnusCarlsen", True), Account("otb", "Carlsen, Magnus", True)],
    )
    players = PlayerIndex([carlsen])
    with StateDB(project.state_db) as state:
        online = legacy_game("MagnusCarlsen", "SomeGM")
        online.source, online.platform = "chesscom", "chesscom"
        kept = store_without_filters(project, state, online)
        # The same game in an over-the-board collection, names spelled its own way.
        copy = legacy_game("Carlsen,M", "SomeGM")
        copy.source, copy.platform, copy.headers = "local", "otb", {"Event": "Blitz match"}
        dropped = store_without_filters(project, state, copy)
        # Same players and moves two days later: a different game, so it stays.
        rematch = legacy_game("MagnusCarlsen", "SomeGM")
        rematch.source, rematch.platform, rematch.date = "chesscom", "chesscom", "2026-08-03"
        other_day = store_without_filters(project, state, rematch)

        report = maintain(project, state, players)
        assert report.duplicates == {"local": 1}
        assert state.has_game(kept) and state.has_game(other_day)
        assert not state.has_game(dropped)
        again = maintain(project, state, players)
        assert again.duplicates == {} and again.keyed == 0 and again.files_rewritten == 0
    texts = "".join(f.read_text() for f in project.raw.rglob("*.pgn"))
    assert dropped not in texts and kept in texts and other_day in texts
