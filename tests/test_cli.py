"""The ``humannet`` command line."""

from __future__ import annotations

import subprocess
import sys

import pytest
import yaml

from humannet.cli import main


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
