"""The SQLite ingest state."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from pathlib import Path

import pytest

from manticore.ingest.state import GameRow, StateDB


def row(game_hash: str, source: str = "lichess_dump") -> GameRow:
    return GameRow(
        game_hash, source, "id", "white", "black", "2026-10-01", "", "x/all/2026-10.pgn", 40, "t"
    )


def test_cursors_round_trip(tmp_path: Path) -> None:
    with StateDB(tmp_path / "s.sqlite") as state:
        assert state.get_cursor("lichess_top", "user:a") is None
        state.set_cursor("lichess_top", "user:a", "100")
        state.set_cursor("lichess_top", "user:a", "200")
        state.set_cursor("lichess_top", "user:b", "5")
        assert state.get_cursor("lichess_top", "user:a") == "200"
        assert state.cursors("lichess_top") == {"user:a": "200", "user:b": "5"}
    with StateDB(tmp_path / "s.sqlite") as state:
        assert state.get_cursor("lichess_top", "user:a") == "200"


def test_inserting_the_same_games_twice_adds_nothing(tmp_path: Path) -> None:
    with StateDB(tmp_path / "s.sqlite") as state:
        assert state.insert_games([row("a"), row("b")]) == 2
        assert state.insert_games([row("a"), row("b", "chesscom"), row("c")]) == 1
        assert state.count_games() == 3
        assert state.count_games("lichess_dump") == 3
        assert state.has_game("a") and not state.has_game("zz")


def test_a_failed_transaction_leaves_nothing_behind(tmp_path: Path) -> None:
    with StateDB(tmp_path / "s.sqlite") as state:
        with pytest.raises(RuntimeError), state.transaction():
            state.insert_games([row("a")])
            state.set_cursor("lichess_dump", "2026-10", "{}")
            raise RuntimeError("boom")
        assert state.count_games() == 0
        assert state.get_cursor("lichess_dump", "2026-10") is None


def test_leaderboard_and_run_log(tmp_path: Path) -> None:
    with StateDB(tmp_path / "s.sqlite") as state:
        entries = [{"rank": 1, "username": "A", "title": "GM", "rating": 3000}]
        state.save_leaderboard("2026-11-23", "blitz", entries)
        assert state.query("SELECT username, rating FROM leaderboard") == [("A", 3000)]
        state.record_run("lichess_dump", "t0", 5, 1, Counter({"min_elo": 9, "base_time": 2}), [])
        (rejected,) = state.query("SELECT rejected FROM ingest_runs")[0]
        assert json.loads(rejected) == {"min_elo": 9, "base_time": 2}


def test_old_text_keys_are_converted_in_place(tmp_path: Path) -> None:
    path = tmp_path / "s.sqlite"
    with StateDB(path) as state:
        state.insert_games([row("ab" * 20)])
    conn = sqlite3.connect(path)
    conn.executescript(
        "DROP TABLE game_keys; "
        "CREATE TABLE game_keys (key TEXT NOT NULL, hash TEXT NOT NULL, PRIMARY KEY (key, hash));"
    )
    conn.execute("INSERT INTO game_keys VALUES (?, ?)", ("cd" * 20, "ab" * 20))
    conn.commit()
    conn.close()
    with StateDB(path) as state:
        (sql,) = state.query("SELECT sql FROM sqlite_master WHERE name = 'game_keys'")[0]
        assert "WITHOUT ROWID" in sql
        assert state.has_key("cd" * 20) and not state.has_key("ef" * 20)
        assert state.keyless_games() == set()
        state.insert_keys([("ef" * 20, "ab" * 20), ("ef" * 20, "12" * 20)])
        assert state.duplicate_groups() == [{"ab" * 20, "12" * 20}]
        assert state.delete_games(["ab" * 20]) == 1
        assert not state.has_key("cd" * 20)
