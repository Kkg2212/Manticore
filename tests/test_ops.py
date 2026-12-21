"""The launchd template and the nightly cycle script (never installed by the tests)."""

from __future__ import annotations

import os
import plistlib
import subprocess

from manticore.paths import get_paths

OPS = get_paths().ops


def test_plist_template_fills_in_to_a_nightly_job() -> None:
    text = (OPS / "com.manticore.cycle.plist.template").read_text(encoding="utf-8")
    assert "__ROOT__" in text and "__HOME__" in text
    filled = text.replace("__ROOT__", "/Users/someone/Engine").replace("__HOME__", "/Users/someone")
    job = plistlib.loads(filled.encode())
    assert job["Label"] == "com.manticore.cycle"
    assert job["StartCalendarInterval"] == {"Hour": 3, "Minute": 0}
    assert job["ProgramArguments"] == ["/bin/sh", "/Users/someone/Engine/ops/run_cycle.sh"]
    assert job["WorkingDirectory"] == "/Users/someone/Engine"
    assert "RunAtLoad" not in job


def test_cycle_script_is_valid_shell_and_keeps_the_mac_awake() -> None:
    script = OPS / "run_cycle.sh"
    assert os.access(script, os.X_OK)
    subprocess.run(["sh", "-n", str(script)], check=True)
    text = script.read_text(encoding="utf-8")
    assert "caffeinate -i" in text and "manticore cycle" in text and "runs/logs" in text
