"""`humannet stats` output."""

from __future__ import annotations

from collections import Counter

import pytest

from humannet.cli import main
from humannet.ingest.state import GameRow, StateDB
from humannet.paths import Paths
from humannet.stats import format_table, report


def test_format_table_aligns_columns() -> None:
    text = format_table(["name", "games"], [["a", 5], ["bbb", 12345]])
    assert text.splitlines() == ["name   games", "a          5", "bbb   12,345"]


def test_report_on_a_small_database(project: Paths) -> None:
    assert "no ingest state yet" in report(project)
    project.ensure_dirs()
    with StateDB(project.state_db) as state:
        rows = [
            GameRow("h1", "chesscom", "1", "a", "b", "2026-10-03", "carlsen", "p", 80, "t"),
            GameRow(
                "h2", "chesscom", "2", "a", "b", "2026-11-01", "carlsen,firouzja", "p", 60, "t"
            ),
            GameRow("h3", "lichess_dump", "3", "c", "d", "2026-10-02", "", "p", 100, "t"),
        ]
        state.insert_games(rows)
        state.record_run("chesscom", "t0", 2, 0, Counter({"base_time": 7}), [])
    text = report(project)
    assert "games 3   positions 240" in text
    assert "carlsen" in text and "firouzja" in text
    assert "2026-10" in text and "2026-11" in text
    assert "base_time 7" in text
    assert "none trained yet" in text


def test_stats_command(project: Paths, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setenv("HUMANNET_ROOT", str(project.root))
    assert main(["stats"]) == 0
    assert "no ingest state yet" in capsys.readouterr().out


def test_error_counts_are_not_truncated(project: Paths) -> None:
    project.ensure_dirs()
    with StateDB(project.state_db) as state:
        state.record_run("chesscom", "t0", 0, 0, Counter(), [f"bad game {i}" for i in range(120)])
    line = next(row for row in report(project).splitlines() if "chesscom" in row)
    assert "120" in line.split()
