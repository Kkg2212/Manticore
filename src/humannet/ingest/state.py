"""SQLite ingest state: per-source cursors, the deduplicated game index, HTTP cache
validators, leaderboard snapshots and a log of ingest runs."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import astuple, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    source TEXT NOT NULL,
    key TEXT NOT NULL,
    cursor TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (source, key)
);
CREATE TABLE IF NOT EXISTS games (
    hash TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    game_id TEXT NOT NULL,
    white TEXT NOT NULL,
    black TEXT NOT NULL,
    date TEXT NOT NULL,
    player_ids TEXT NOT NULL DEFAULT '',
    path TEXT NOT NULL,
    plies INTEGER NOT NULL,
    added_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS games_by_source_date ON games (source, date);
CREATE TABLE IF NOT EXISTS game_keys (
    key BLOB NOT NULL,
    hash BLOB NOT NULL,
    PRIMARY KEY (key, hash)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS game_keys_by_hash ON game_keys (hash);
CREATE TABLE IF NOT EXISTS http_cache (
    url TEXT PRIMARY KEY,
    etag TEXT,
    last_modified TEXT,
    filename TEXT NOT NULL,
    fetched_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS leaderboard (
    snapshot TEXT NOT NULL,
    perf TEXT NOT NULL,
    rank INTEGER NOT NULL,
    username TEXT NOT NULL,
    title TEXT,
    rating INTEGER,
    PRIMARY KEY (snapshot, perf, rank)
);
CREATE TABLE IF NOT EXISTS ingest_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT NOT NULL,
    added INTEGER NOT NULL,
    duplicates INTEGER NOT NULL,
    rejected TEXT NOT NULL,
    errors TEXT NOT NULL
);
"""


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(frozen=True)
class GameRow:
    hash: str
    source: str
    game_id: str
    white: str
    black: str
    date: str
    player_ids: str
    path: str
    plies: int
    added_at: str


class StateDB:
    """Thin wrapper over the state database. Writes commit on their own unless they run
    inside :meth:`transaction`, which commits once at the end (or rolls back)."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.conn = sqlite3.connect(path)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self._migrate_keys()
        self.conn.executescript(SCHEMA)
        self._depth = 0

    def _migrate_keys(self) -> None:
        """Older databases kept dedup keys as hex text in a rowid table; convert in place."""
        row = self.conn.execute("SELECT sql FROM sqlite_master WHERE name = 'game_keys'").fetchone()
        if row is None or "WITHOUT ROWID" in row[0]:
            return
        self.conn.executescript(
            """
            BEGIN;
            CREATE TABLE game_keys_new (
                key BLOB NOT NULL, hash BLOB NOT NULL, PRIMARY KEY (key, hash)
            ) WITHOUT ROWID;
            INSERT OR IGNORE INTO game_keys_new SELECT unhex(key), unhex(hash) FROM game_keys;
            DROP TABLE game_keys;
            ALTER TABLE game_keys_new RENAME TO game_keys;
            COMMIT;
            """
        )
        self.conn.commit()
        self.conn.execute("VACUUM")

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> StateDB:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        self._depth += 1
        try:
            yield self.conn
        except BaseException:
            self._depth -= 1
            if self._depth == 0:
                self.conn.rollback()
            raise
        self._depth -= 1
        if self._depth == 0:
            self.conn.commit()

    def get_cursor(self, source: str, key: str) -> str | None:
        row = self.conn.execute(
            "SELECT cursor FROM sources WHERE source = ? AND key = ?", (source, key)
        ).fetchone()
        return None if row is None else row[0]

    def set_cursor(self, source: str, key: str, cursor: str) -> None:
        with self.transaction():
            self.conn.execute(
                "INSERT INTO sources (source, key, cursor, updated_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT (source, key) DO UPDATE SET cursor = excluded.cursor, "
                "updated_at = excluded.updated_at",
                (source, key, cursor, utc_now()),
            )

    def cursors(self, source: str) -> dict[str, str]:
        rows = self.conn.execute("SELECT key, cursor FROM sources WHERE source = ?", (source,))
        return dict(rows.fetchall())

    def has_game(self, game_hash: str) -> bool:
        row = self.conn.execute("SELECT 1 FROM games WHERE hash = ?", (game_hash,)).fetchone()
        return row is not None

    def insert_games(self, rows: Iterable[GameRow]) -> int:
        """Insert games, silently skipping hashes already present; returns how many were new."""
        with self.transaction():
            cur = self.conn.executemany(
                "INSERT OR IGNORE INTO games VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (astuple(row) for row in rows),
            )
        return cur.rowcount

    def has_key(self, key: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM game_keys WHERE key = ?", (bytes.fromhex(key),)
        ).fetchone()
        return row is not None

    def insert_keys(self, pairs: Iterable[tuple[str, str]]) -> None:
        """Record cross-source dedup keys as (key, game hash), both hex SHA-1 digests."""
        rows = ((bytes.fromhex(key), bytes.fromhex(h)) for key, h in pairs)
        with self.transaction():
            self.conn.executemany("INSERT OR IGNORE INTO game_keys VALUES (?, ?)", rows)

    def keyless_games(self) -> set[str]:
        """Hashes of stored games that have no dedup key yet."""
        rows = self.conn.execute(
            "SELECT hash FROM games g WHERE NOT EXISTS "
            "(SELECT 1 FROM game_keys k WHERE k.hash = unhex(g.hash))"
        )
        return {h for (h,) in rows}

    def duplicate_groups(self) -> list[set[str]]:
        """Sets of stored games that share a dedup key (directly or through each other)."""
        parent: dict[str, str] = {}

        def find(h: str) -> str:
            while parent.setdefault(h, h) != h:
                parent[h] = parent[parent[h]]
                h = parent[h]
            return h

        rows = self.conn.execute(
            "SELECT GROUP_CONCAT(lower(hex(hash))) FROM game_keys GROUP BY key HAVING COUNT(*) > 1"
        )
        for (joined,) in rows:
            first, *rest = joined.split(",")
            for other in rest:
                parent[find(other)] = find(first)
        groups: dict[str, set[str]] = {}
        for h in parent:
            groups.setdefault(find(h), set()).add(h)
        return [g for g in groups.values() if len(g) > 1]

    def delete_games(self, hashes: Iterable[str]) -> int:
        """Remove games and their dedup keys from the index; returns how many were removed."""
        rows = [(h,) for h in hashes]
        with self.transaction():
            self.conn.executemany("DELETE FROM game_keys WHERE hash = unhex(?)", rows)
            cur = self.conn.executemany("DELETE FROM games WHERE hash = ?", rows)
        return cur.rowcount

    def count_games(self, source: str | None = None) -> int:
        if source is None:
            return self.conn.execute("SELECT COUNT(*) FROM games").fetchone()[0]
        query = "SELECT COUNT(*) FROM games WHERE source = ?"
        return self.conn.execute(query, (source,)).fetchone()[0]

    def http_cache_get(self, url: str) -> tuple[str | None, str | None, str] | None:
        row = self.conn.execute(
            "SELECT etag, last_modified, filename FROM http_cache WHERE url = ?", (url,)
        ).fetchone()
        return None if row is None else (row[0], row[1], row[2])

    def http_cache_put(
        self, url: str, etag: str | None, last_modified: str | None, filename: str
    ) -> None:
        with self.transaction():
            self.conn.execute(
                "INSERT OR REPLACE INTO http_cache VALUES (?, ?, ?, ?, ?)",
                (url, etag, last_modified, filename, utc_now()),
            )

    def save_leaderboard(self, snapshot: str, perf: str, entries: list[dict[str, Any]]) -> None:
        with self.transaction():
            self.conn.executemany(
                "INSERT OR REPLACE INTO leaderboard VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (snapshot, perf, e["rank"], e["username"], e.get("title"), e.get("rating"))
                    for e in entries
                ],
            )

    def record_run(
        self,
        source: str,
        started_at: str,
        added: int,
        duplicates: int,
        rejected: Counter[str],
        errors: list[str],
    ) -> None:
        with self.transaction():
            self.conn.execute(
                "INSERT INTO ingest_runs (source, started_at, finished_at, added, duplicates, "
                "rejected, errors) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    source,
                    started_at,
                    utc_now(),
                    added,
                    duplicates,
                    json.dumps(dict(rejected.most_common())),
                    json.dumps({"count": len(errors), "first": errors[:50]}),
                ),
            )

    def query(self, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        return self.conn.execute(sql, params).fetchall()
