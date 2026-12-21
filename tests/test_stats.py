"""`manticore stats` output."""

from __future__ import annotations

from collections import Counter

import pytest

from manticore.cli import main
from manticore.ingest.state import GameRow, StateDB
from manticore.paths import Paths
from manticore.stats import format_table, report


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
    assert "promoted models: none yet" in text


def test_stats_command(project: Paths, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setenv("MANTICORE_ROOT", str(project.root))
    assert main(["stats"]) == 0
    assert "no ingest state yet" in capsys.readouterr().out


def test_error_counts_are_not_truncated(project: Paths) -> None:
    project.ensure_dirs()
    with StateDB(project.state_db) as state:
        state.record_run("chesscom", "t0", 0, 0, Counter(), [f"bad game {i}" for i in range(120)])
    line = next(row for row in report(project).splitlines() if "chesscom" in row)
    assert "120" in line.split()


def test_report_shows_shards_and_the_latest_run(project: Paths) -> None:
    import json

    from prep_helpers import build_corpus, prep_corpus

    assert "shards: none yet" in report(project)
    build_corpus(project)
    prep_corpus(project)
    run = project.runs / "pretrain-x"
    run.mkdir(parents=True)
    rows = [
        {"kind": "train", "step": 100, "positions_per_s": 3000.0},
        {
            "kind": "val",
            "step": 100,
            "top1": 0.31,
            "top3": 0.55,
            "by_source": {"elite": {"top1": 0.3, "positions": 50}},
        },
    ]
    (run / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    text = report(project)
    assert "shards (positions)" in text
    assert "lichess_top" in text.split("shards (positions)")[1]
    assert "latest training run: pretrain-x, step 100" in text
    assert "val top-1 0.3100" in text
