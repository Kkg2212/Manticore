"""The ``manticore`` command line."""

from __future__ import annotations

import argparse
import subprocess
import sys

import pytest
import yaml

from manticore.cli import build_parser, main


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
        [sys.executable, "-m", "manticore.cli", "config", "--set", "device=cpu"],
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
    args = build_parser().parse_args(["eval", "match", "--nodes", "800"])
    assert args.nodes == 800 and args.opponent == "bench"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["eval", "match", "--human"])
    args = build_parser().parse_args(["eval", "move-match", "--max-positions", "0"])
    assert args.max_positions == 0 and args.model is None
    with pytest.raises(SystemExit):
        build_parser().parse_args(["eval", "everything"])


def test_continuous_learning_arguments() -> None:
    parser = build_parser()
    args = parser.parse_args(["gate", "--candidate", "c.pt", "--promote"])
    assert args.candidate.name == "c.pt" and args.promote and args.baseline is None
    with pytest.raises(SystemExit):
        parser.parse_args(["gate"])
    args = parser.parse_args(["cycle", "--force", "--skip-ingest", "--set", "cycle.steps=10"])
    assert args.force and args.skip_ingest and args.overrides == ["cycle.steps=10"]
    assert not parser.parse_args(["cycle"]).force
    args = parser.parse_args(["promote", "--model", "m.pt"])
    assert args.model.name == "m.pt" and not args.force
    args = parser.parse_args(["export", "--out", "x.onnx"])
    assert args.model is None and args.out.name == "x.onnx"


def test_promote_refuses_to_replace_a_best_model_without_force(
    project, monkeypatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from manticore.registry import Registry, save_registry

    monkeypatch.setenv("MANTICORE_ROOT", str(project.root))
    save_registry(project, Registry(versions=[{"version": 1, "name": "v0001"}], best="v0001"))
    model = project.root / "m.pt"
    model.write_bytes(b"")
    assert main(["promote", "--model", str(model)]) == 2
    assert "already the best model" in capsys.readouterr().err


def test_time_control_argument() -> None:
    from manticore.cli import _time_control

    assert _time_control("10+0.1") == (10.0, 0.1)
    assert _time_control("60") == (60.0, 0.0)
    for bad in ("x+1", "0+1", "5+-1"):
        with pytest.raises(argparse.ArgumentTypeError):
            _time_control(bad)
