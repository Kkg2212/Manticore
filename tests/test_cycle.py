"""The continuous-learning cycle: lock, waiting for data, fine-tune, gate, promotion."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch

from conftest import save_tiny_model
from manticore.config import load_config
from manticore.cycle import (
    CycleResult,
    baseline_window,
    config_for_model,
    cycle_lock,
    describe,
    ingest_sources,
    promote_model,
    run_cycle,
)
from manticore.eval.gate import Check, GateReport
from manticore.model.checkpoint import load_model
from manticore.paths import Paths
from manticore.prep.shards import load_manifest, manifest_entries
from manticore.registry import load_registry, seen_shards
from manticore.train.replay import train_shards
from prep_helpers import GAMES, Corpus, prepared_project

CPU = ["--set", "device=cpu"]
CYCLE_TEST = [
    "device=cpu",
    "data.min_split_games=1",
    "model.blocks=1",
    "model.filters=16",
    "train.batch_size=32",
    "train.warmup_steps=1",
    "train.num_workers=0",
    "train.val_positions=100",
    "train.checkpoint_every=2",
    "train.val_every=2",
    "data.shuffle_buffer=128",
    "cycle.min_new_positions=1",
    "cycle.steps=4",
    "gate.smoke_positions=2",
    "gate.smoke_nodes=8",
    "gate.parity_positions=16",
    "gate.movetime_ms=20",
    "gate.sprt.max_games=2",
    "eval.max_plies=24",
    "eval.batch_size=256",
]
QUIET = {"log": lambda _m: None}


def promoted_project(root: Path) -> tuple[Paths, Path]:
    """A prepared project whose best model is a tiny network that saw every train shard."""
    paths = prepared_project(root)
    cfg = load_config(paths=paths, overrides=CYCLE_TEST)
    start = save_tiny_model(paths.checkpoints / "pretrain-tiny" / "best.pt")
    shards, digest, _ = baseline_window(paths, start)
    promote_model(
        cfg, paths, start, kind="manual", train_shards=shards, manifest_hash=digest, **QUIET
    )
    return paths, start


def add_train_games(paths: Paths, count: int = 3) -> None:
    """New games in a month that is already training data."""
    corpus = Corpus(paths)
    for i, text in enumerate(GAMES[35 : 35 + count]):
        corpus.store(text, source="lichess_top", partition="late", date=f"2026-07-{20 + i}")


def test_promote_makes_a_version_and_installs_it(tmp_path: Path) -> None:
    paths, start = promoted_project(tmp_path)
    registry = load_registry(paths)
    assert registry.best == "v0001" and len(registry.versions) == 1
    entry = registry.best_entry()
    assert entry["kind"] == "manual" and entry["parent"] is None
    assert entry["onnx_parity"]["max_abs_diff"] < 1e-3
    assert entry["files"]["onnx"] == "models/versions/v0001/model.onnx"
    for name in ("model.pt", "model.onnx", "data.json"):
        assert (paths.version_dir("v0001") / name).is_file()
        assert (paths.best / name).is_file()
    model, payload = load_model(paths.best_model, safe=True)
    reference, _ = load_model(start)
    assert payload["version"] == "v0001"
    for key, value in reference.state_dict().items():
        assert torch.equal(value, model.state_dict()[key])
    entries = manifest_entries(load_manifest(paths))
    assert seen_shards(paths) == set(train_shards(entries))
    assert not list(paths.versions.glob(".*tmp"))


def test_without_a_promoted_model_the_cycle_says_how_to_start(tmp_path: Path) -> None:
    paths = prepared_project(tmp_path)
    cfg = load_config(paths=paths, overrides=CYCLE_TEST)
    result = run_cycle(cfg, paths, skip_ingest=True, **QUIET)
    assert result.status == "no_model" and not result.ok
    assert "manticore promote" in result.summary


def test_a_second_cycle_is_skipped_while_one_runs(tmp_path: Path) -> None:
    paths = prepared_project(tmp_path)
    cfg = load_config(paths=paths, overrides=CYCLE_TEST)
    with cycle_lock(paths) as first:
        assert first
        result = run_cycle(cfg, paths, skip_ingest=True, **QUIET)
        assert result.status == "locked" and result.ok
    with cycle_lock(paths) as again:
        assert again
    history = paths.cycle_history.read_text().splitlines()
    assert json.loads(history[-1])["status"] == "locked"


def test_the_cycle_waits_for_enough_new_data(tmp_path: Path) -> None:
    paths, _ = promoted_project(tmp_path)
    cfg = load_config(paths=paths, overrides=CYCLE_TEST)
    result = run_cycle(cfg, paths, skip_ingest=True, run_id="cycle-wait", **QUIET)
    assert result.status == "waiting" and result.details["new_positions"] == 0
    assert "Not enough new training data" in result.summary
    assert not paths.run_dir("cycle-wait").exists()
    assert json.loads(paths.cycle_history.read_text().splitlines()[-1])["status"] == "waiting"


def test_a_full_cycle_trains_gates_and_reports(tmp_path: Path) -> None:
    paths, _ = promoted_project(tmp_path)
    add_train_games(paths)
    cfg = load_config(paths=paths, overrides=CYCLE_TEST)
    result = run_cycle(
        cfg, paths, skip_ingest=True, engine_args=CPU, workers=0, run_id="cycle-full", **QUIET
    )
    assert result.status in ("promoted", "rejected"), result.summary
    d = result.details
    assert d["prep"]["added_games"] == 3 and d["new_positions"] > 0
    assert d["new_by_source"].keys() == {"lichess_top"}
    assert d["finetune"]["steps"] == 4
    run_dir = paths.run_dir("cycle-full")
    for name in ("gate.json", "gate.md", "summary.md", "summary.json", "metrics.jsonl"):
        assert (run_dir / name).is_file(), name
    gate = json.loads((run_dir / "gate.json").read_text())
    assert gate["checks"][0]["status"] == "pass"
    ckpt = torch.load(paths.checkpoints / "cycle-full" / "best.pt", weights_only=False)
    assert ckpt["mode"] == "finetune" and ckpt["replay"]["new_shards"]
    assert ckpt["init"] == str(paths.best_model)
    assert "Fine-tuned for 4 steps" in result.summary


def test_a_passing_gate_promotes_the_candidate(tmp_path: Path, monkeypatch) -> None:
    paths, _ = promoted_project(tmp_path)
    add_train_games(paths)
    cfg = load_config(paths=paths, overrides=CYCLE_TEST)
    before = seen_shards(paths)

    def fake_gate(cfg, paths, candidate, baseline, run_dir, **kwargs):
        checks = [Check("sanity", passed=True), Check("move-match", passed=True)]
        checks.append(Check("sprt", passed=True, details={}))
        report = GateReport(str(candidate), str(baseline), kwargs["baseline_name"], checks)
        report.candidate_metrics = {"top1": 0.5}
        (run_dir / "gate.json").write_text("{}")
        return report

    monkeypatch.setattr("manticore.eval.gate.run_gate", fake_gate)
    for i in range(6):  # old cycle runs, to be pruned
        (paths.checkpoints / f"cycle-2025010{i}-030000").mkdir(parents=True)
    result = run_cycle(cfg, paths, skip_ingest=True, run_id="cycle-zz-pass", **QUIET)
    assert result.status == "promoted", result.summary
    registry = load_registry(paths)
    assert registry.best == "v0002"
    entry = registry.best_entry()
    assert entry["parent"] == "v0001" and entry["kind"] == "cycle"
    assert entry["run_id"] == "cycle-zz-pass" and entry["metrics"]["test"] == {"top1": 0.5}
    assert entry["data"]["new_positions"] == result.details["new_positions"]
    after = seen_shards(paths)
    assert before < after and "lichess_top/2026-07/shard-00001.npz" in after
    _, payload = load_model(paths.best_model, safe=True)
    assert payload["version"] == "v0002" and payload["parent"] == "v0001"
    left = sorted(p.name for p in paths.checkpoints.iterdir() if p.name.startswith("cycle-"))
    assert len(left) == cfg.cycle.keep_checkpoints and "cycle-zz-pass" in left
    assert "Promoted as v0002" in result.summary
    # nothing new since: the next cycle waits
    again = run_cycle(cfg, paths, skip_ingest=True, **QUIET)
    assert again.status == "waiting"


def test_ingest_runs_the_configured_sources_in_order(project: Paths, monkeypatch) -> None:
    calls = []

    def fake_ingest(cfg, paths, source):
        calls.append(source)
        return [SimpleNamespace(source=source, added=2, duplicates=1, errors=[], describe=str)]

    monkeypatch.setattr("manticore.ingest.runner.run_ingest", fake_ingest)
    cfg = load_config(
        paths=project, overrides=["cycle.sources=[lichess_top, chesscom, lichess_dump]"]
    )
    added = ingest_sources(cfg, project, log=lambda _m: None)
    assert calls == ["chesscom", "lichess_top"]  # elite accounts first; no dump months listed
    assert added["chesscom"] == {"added": 2, "duplicates": 1, "errors": 0}
    calls.clear()
    cfg = load_config(
        paths=project, overrides=["cycle.sources=[lichess_dump]", "ingest.dump.months=[2026-10]"]
    )
    ingest_sources(cfg, project, log=lambda _m: None)
    assert calls == ["lichess_dump"]


def test_summary_paragraph() -> None:
    result = CycleResult(
        "cycle-x",
        "rejected",
        details={
            "best": "v0003",
            "ingest": {"chesscom": {"added": 120}, "lichess_top": {"added": 3000}},
            "prep": {"added_positions": 250_000, "moved_months": 2},
            "new_positions": 900_000,
            "min_new_positions": 200_000,
            "finetune": {"steps": 2605, "new_share": 0.3, "best_val_top1": 0.551},
            "gate": {"summary": "gate failed: SPRT inconclusive after 600 games"},
            "seconds": 600,
        },
    )
    text = describe(result)
    assert text.startswith("Cycle cycle-x (best model v0003), ingested 3,120 new games")
    assert "moved 2 month folders" in text and "900,000 training positions are new" in text
    assert "Fine-tuned for 2,605 steps with 30% new data (best val top-1 0.5510)." in text
    assert "The gate failed: SPRT inconclusive after 600 games." in text
    assert text.endswith("The current best stays. Took 10 min.")


def test_cycle_preserves_optional_checkpoint_heads() -> None:
    from dataclasses import asdict

    from manticore.model.net import NetShape

    cfg = load_config()
    shape = NetShape(value_rating_diff=True, moves_left_head=True, reply_head=True)
    tuned = config_for_model(cfg, asdict(shape))
    assert NetShape.from_config(tuned.model, tuned.data.history_plies) == shape
