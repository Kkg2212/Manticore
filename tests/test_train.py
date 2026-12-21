"""Training: losses, a step lowers the loss, OOM fallback, exact resume, the smoke run."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch

from conftest import save_tiny_model
from manticore.config import load_config
from manticore.model.net import Manticore, NetShape
from manticore.paths import Paths
from manticore.prep.dataset import SampleOptions, ShardDataset, group_shards
from manticore.prep.shards import load_manifest, manifest_entries
from manticore.train.metrics import policy_nll, read_metrics, value_target
from manticore.train.replay import plan_replay, train_shards
from manticore.train.train import Trainer, find_checkpoint, load_model, lr_factor, train
from prep_helpers import prepared_project

TINY = [
    "device=cpu",
    "model.blocks=1",
    "model.filters=16",
    "train.batch_size=32",
    "train.warmup_steps=2",
    "train.num_workers=0",
    "train.val_positions=100",
    "data.shuffle_buffer=128",
]


@pytest.fixture(scope="module")
def prepped(tmp_path_factory: pytest.TempPathFactory) -> Paths:
    return prepared_project(tmp_path_factory.mktemp("train"))


def fixed_batch(paths: Paths, n: int = 32) -> dict[str, torch.Tensor]:
    sources = group_shards(paths.shards, manifest_entries(load_manifest(paths)), "train")
    dataset = ShardDataset(
        sources,
        {"lichess_top": 1.0},
        batch_size=n,
        shuffle_buffer=n,
        options=SampleOptions(),
        seed=1,
    )
    return next(iter(dataset))


def test_value_target_maps_results_to_wdl_order() -> None:
    assert value_target(torch.tensor([0, 1, 2])).tolist() == [2, 1, 0]


def test_policy_loss_ignores_illegal_moves() -> None:
    logits = torch.tensor([[2.0, 1.0, 50.0, 0.0]])
    legal = torch.tensor([[True, True, False, True]])
    target = torch.tensor([0])
    plain = policy_nll(logits, legal, target)
    expected = -torch.log_softmax(torch.tensor([2.0, 1.0, 0.0]), 0)[0]
    assert torch.allclose(plain, expected[None])
    smooth = policy_nll(logits, legal, target, smoothing=0.1)
    assert torch.isfinite(smooth).all() and smooth.item() > plain.item()


def test_lr_schedule_warms_up_then_decays_to_zero() -> None:
    assert lr_factor(0, 10, 100) == pytest.approx(0.1)
    assert lr_factor(9, 10, 100) == pytest.approx(1.0)
    assert lr_factor(10, 10, 100) == pytest.approx(1.0)
    assert lr_factor(55, 10, 100) == pytest.approx(0.5)
    assert lr_factor(100, 10, 100) == pytest.approx(0.0)


def test_training_steps_lower_the_loss_on_a_fixed_batch(prepped: Paths) -> None:
    cfg = load_config(paths=prepped, overrides=TINY + ["train.warmup_steps=0"])
    torch.manual_seed(0)
    model = Manticore(NetShape.from_config(cfg.model, 0))
    trainer = Trainer(model, cfg, torch.device("cpu"), lr=3e-3, total_steps=1000)
    batch = fixed_batch(prepped)
    first = trainer.step(batch)["loss"].item()
    for _ in range(15):
        last = trainer.step(batch)["loss"].item()
    assert math.isfinite(first) and last < first - 0.5


def test_out_of_memory_halves_the_micro_batch(prepped: Paths, monkeypatch) -> None:
    cfg = load_config(paths=prepped, overrides=TINY)
    trainer = Trainer(
        Manticore(NetShape.from_config(cfg.model, 0)), cfg, torch.device("cpu"), 1e-3, 10
    )
    real_step = trainer._step

    def flaky(batch):
        if trainer.micro_batch == 32:
            raise RuntimeError("MPS backend out of memory (fake)")
        return real_step(batch)

    monkeypatch.setattr(trainer, "_step", flaky)
    sums = trainer.step(fixed_batch(prepped))
    assert trainer.micro_batch == 16
    assert math.isfinite(sums["loss"].item())


def test_resume_reproduces_the_next_losses(prepped: Paths) -> None:
    cfg = load_config(
        paths=prepped,
        overrides=TINY + ["train.checkpoint_every=3", "train.val_every=100", "train.log_every=1"],
    )
    first = train(cfg, prepped, run_id="full", steps=6)
    assert first.steps == 6
    full = {r["step"]: r["loss"] for r in read_metrics(first.run_dir / "metrics.jsonl", "train")}

    ckpt = find_checkpoint(prepped.checkpoints, "full")
    assert ckpt.name == "ckpt-0000006.pt"
    resumed = train(
        cfg, prepped, run_id="again", resume=str(first.checkpoint_dir / "ckpt-0000003.pt")
    )
    again = {r["step"]: r["loss"] for r in read_metrics(resumed.run_dir / "metrics.jsonl", "train")}
    assert sorted(again) == [4, 5, 6]
    for step in (4, 5, 6):
        assert again[step] == pytest.approx(full[step], rel=1e-6, abs=1e-7)

    model, payload = load_model(first.checkpoint_dir / "best.pt")
    assert payload["kind"] == "model" and isinstance(model, Manticore)


def test_smoke_run_trains_end_to_end(project: Paths) -> None:
    cfg = load_config(paths=project, overrides=["device=cpu"])
    cfg = replace(cfg, train=replace(cfg.train, num_workers=1))
    result = train(cfg, project, smoke=True)
    assert result.steps == 200
    rows = read_metrics(result.run_dir / "metrics.jsonl")
    train_rows = [r for r in rows if r["kind"] == "train"]
    assert train_rows[-1]["loss"] < train_rows[0]["loss"]
    assert [r["step"] for r in rows if r["kind"] == "val"] == [100, 200]
    assert result.best_val_top1 is not None and result.best_val_top1 > 0
    assert sorted(p.name for p in result.checkpoint_dir.glob("*.pt")) == [
        "best.pt",
        "ckpt-0000100.pt",
        "ckpt-0000200.pt",
    ]
    assert not project.shards.exists() or not any(project.shards.iterdir())


def test_finetune_on_a_replay_mix_resumes_exactly(prepped: Paths) -> None:
    cfg = load_config(
        paths=prepped,
        overrides=TINY + ["train.checkpoint_every=2", "train.val_every=100", "train.log_every=1"],
    )
    start = save_tiny_model(prepped.root / "start.pt", seed=3)
    entries = manifest_entries(load_manifest(prepped))
    seen = {rel for rel in train_shards(entries) if not rel.startswith("lichess_top/2026-08")}
    plan = plan_replay(
        prepped.shards, entries, seen, new_fraction=0.5, source_weights=cfg.data.source_weights
    )
    assert plan.new_positions > 0 and plan.new_share == pytest.approx(0.5)
    first = train(cfg, prepped, mode="finetune", run_id="ft", steps=4, init=start, replay=plan)
    full = {r["step"]: r["loss"] for r in read_metrics(first.run_dir / "metrics.jsonl", "train")}
    payload = torch.load(first.checkpoint_dir / "ckpt-0000002.pt", weights_only=False)
    assert payload["mode"] == "finetune" and payload["init"] == str(start)
    assert payload["replay"]["new_shards"] == list(plan.new_shards)

    resumed = train(
        cfg, prepped, run_id="ft-again", resume=str(first.checkpoint_dir / "ckpt-0000002.pt")
    )
    again = {r["step"]: r["loss"] for r in read_metrics(resumed.run_dir / "metrics.jsonl", "train")}
    assert sorted(again) == [3, 4]
    for step in (3, 4):
        assert again[step] == pytest.approx(full[step], rel=1e-6, abs=1e-7)


def test_finetune_needs_a_matching_network(prepped: Paths) -> None:
    cfg = load_config(paths=prepped, overrides=TINY)
    other = save_tiny_model(prepped.root / "wide.pt", filters=24)
    with pytest.raises(ValueError, match="different network shape"):
        train(cfg, prepped, mode="finetune", run_id="ft-bad", steps=1, init=other)


def test_finetune_default_inherits_promoted_model_shape(prepped: Paths) -> None:
    cfg = load_config(paths=prepped, overrides=TINY)
    save_tiny_model(prepped.best_model, filters=24)
    result = train(cfg, prepped, mode="finetune", run_id="implicit-parent", steps=1)
    payload = torch.load(result.checkpoint_dir / "best.pt", weights_only=True)
    assert payload["shape"]["filters"] == payload["config"]["model"]["filters"] == 24
