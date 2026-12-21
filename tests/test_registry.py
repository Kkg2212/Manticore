"""Model registry: versions, the best pointer, data windows, installing and pruning."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from manticore.paths import Paths
from manticore.registry import (
    Registry,
    install_best,
    load_registry,
    prune_cycle_checkpoints,
    relative,
    save_registry,
    seen_shards,
    version_name,
    write_data_window,
)


def test_empty_registry_before_any_promotion(project: Paths) -> None:
    registry = load_registry(project)
    assert registry.versions == [] and registry.best is None
    assert registry.best_entry() is None and registry.next_number() == 1
    assert seen_shards(project) is None


def test_registry_round_trip(project: Paths) -> None:
    registry = Registry()
    registry.versions.append({"version": 1, "name": version_name(1), "parent": None})
    registry.versions.append({"version": 2, "name": version_name(2), "parent": "v0001"})
    registry.best = "v0002"
    save_registry(project, registry)
    assert not project.registry.with_name("registry.json.tmp").exists()
    loaded = load_registry(project)
    assert loaded.best == "v0002" and loaded.next_number() == 3
    assert loaded.best_entry()["parent"] == "v0001"
    assert json.loads(project.registry.read_text())["format"] == 1
    with pytest.raises(KeyError):
        loaded.get("v0009")


def test_a_registry_in_another_format_is_refused(project: Paths) -> None:
    project.registry.parent.mkdir(parents=True)
    project.registry.write_text("[]")
    with pytest.raises(ValueError, match="format"):
        load_registry(project)


def test_install_best_copies_every_file_and_the_data_window(project: Paths) -> None:
    version = project.version_dir("v0001")
    version.mkdir(parents=True)
    (version / "model.pt").write_bytes(b"weights")
    (version / "model.onnx").write_bytes(b"graph")
    write_data_window(version / "data.json", "abc", ["b/2026-01/shard-00000.npz", "a/x"])
    install_best(project, version)
    assert (project.best / "model.pt").read_bytes() == b"weights"
    assert (project.best / "model.onnx").read_bytes() == b"graph"
    assert seen_shards(project) == {"a/x", "b/2026-01/shard-00000.npz"}
    assert not list(project.best.glob("*.tmp"))


def test_pruning_keeps_recent_promoted_and_unrelated_runs(project: Paths) -> None:
    names = [f"cycle-2026110{i}-030000" for i in range(1, 8)] + ["pretrain-full", "mine"]
    for name in names:
        (project.checkpoints / name).mkdir(parents=True)
        (project.checkpoints / name / "best.pt").write_bytes(b"x")
    registry = Registry(versions=[{"name": "v0002", "run_id": "cycle-20261102-030000"}])
    deleted = prune_cycle_checkpoints(project, 3, registry)
    left = sorted(p.name for p in project.checkpoints.iterdir())
    assert sorted(p.name for p in deleted) == [
        "cycle-20261101-030000",
        "cycle-20261103-030000",
        "cycle-20261104-030000",
    ]
    assert left == [
        "cycle-20261102-030000",  # promoted
        "cycle-20261105-030000",
        "cycle-20261106-030000",
        "cycle-20261107-030000",
        "mine",
        "pretrain-full",
    ]


def test_relative_paths(project: Paths, tmp_path: Path) -> None:
    assert relative(project, project.best_model) == "models/best/model.pt"
    outside = tmp_path.parent / "elsewhere.pt"
    assert relative(project, outside) == str(outside.resolve())
