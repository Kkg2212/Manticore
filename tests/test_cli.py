"""The ``humannet`` command line."""

from __future__ import annotations

import subprocess
import sys

import pytest
import yaml

from humannet.cli import build_parser, main


def test_ingest_arguments() -> None:
    args = build_parser().parse_args(
        ["ingest", "--source", "lichess_dump", "--months", "2026-09", "2026-10", "--max-games", "9"]
    )
    assert (args.source, args.months, args.max_games) == ("lichess_dump", ["2026-09", "2026-10"], 9)
    assert build_parser().parse_args(["ingest"]).source == "all"
    local = build_parser().parse_args(["ingest", "--source", "local", "--file", "x.pgn"])
    assert (local.file.name, local.player) == ("x.pgn", None)
    assert build_parser().parse_args(["ingest", "--max-gb", "1.5"]).max_gb == 1.5
    for bad in (["ingest", "--months", "2026-13"], ["ingest", "--source", "twitter"]):
        with pytest.raises(SystemExit):
            build_parser().parse_args(bad)


def test_config_command_prints_effective_yaml(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["config", "--set", "train.batch_size=256"]) == 0
    printed = yaml.safe_load(capsys.readouterr().out)
    assert printed["train"]["batch_size"] == 256
    assert printed["seed"] == 1234


def test_config_command_reports_bad_overrides(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["config", "--set", "search.nodes=0"]) == 2
    assert "search.nodes" in capsys.readouterr().err


def test_module_entry_point_runs() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "humannet.cli", "config", "--set", "device=cpu"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert yaml.safe_load(result.stdout)["device"] == "cpu"


def test_eval_arguments() -> None:
    args = build_parser().parse_args(
        ["eval", "ladder", "--elos", "1500", "2500", "--games", "10", "--movetime", "100"]
    )
    assert (args.what, args.elos, args.games, args.movetime) == ("ladder", [1500, 2500], 10, 100)
    args = build_parser().parse_args(["eval", "match", "--human", "--player", "carlsen"])
    assert args.human and args.player == "carlsen" and args.opponent == "bench"
    args = build_parser().parse_args(["eval", "move-match", "--max-positions", "0"])
    assert args.max_positions == 0 and args.model is None
    with pytest.raises(SystemExit):
        build_parser().parse_args(["eval", "everything"])
