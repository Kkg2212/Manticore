"""Pretraining and fine-tuning, resumable.

``pretrain`` starts from random weights; ``finetune`` starts from a checkpoint (by default
``models/best/model.pt``) with the lower ``finetune_lr``. Both read the train shards with
the configured source weights, unless a :class:`~manticore.train.replay.ReplayPlan` says how
to mix new and replayed data (that is what ``manticore cycle`` does).

Training is split into segments that end at each checkpoint. Every segment restarts the
data stream from the saved per-source cursor, so ``--resume`` from a checkpoint replays
exactly the batches the original run saw after it (same config, same shards).

Checkpoints go to ``models/checkpoints/<run_id>/`` (``ckpt-0002000.pt`` and so on, plus
``best.pt`` with the best validation top-1); metrics go to ``runs/<run_id>/metrics.jsonl``.
"""

from __future__ import annotations

import json
import logging
import math
import random
import time
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from manticore.config import (
    Config,
    build,
    config_for_model,
    config_hash,
    dump_yaml,
    resolve_device,
    to_dict,
)
from manticore.model.checkpoint import load_checkpoint, load_model
from manticore.model.net import Manticore, NetShape, count_parameters
from manticore.paths import Paths
from manticore.prep.dataset import (
    FixedSample,
    SampleOptions,
    ShardDataset,
    fixed_sample,
    group_shards,
)
from manticore.prep.shards import SOURCE_IDS, manifest_entries, manifest_hash
from manticore.train.metrics import MetricsLog, compute_losses, policy_nll, topk_correct
from manticore.train.replay import ReplayPlan, plan_from_payload
from manticore.train.sfdata import LabelDataset, holdout_batches, load_label_chunk, split_chunks

log = logging.getLogger(__name__)

MODES = ("pretrain", "finetune")
SOURCE_NAMES = {0: "synthetic", **{i: name for name, i in SOURCE_IDS.items()}}
_CKPT_GLOB = "ckpt-*.pt"


def new_run_id(mode: str, smoke: bool = False) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return f"{mode}-{stamp}" + ("-smoke" if smoke else "")


def smoke_config(cfg: Config) -> Config:
    """A tiny model and short schedule, so the whole pipeline runs in well under 2 minutes."""
    return replace(
        cfg,
        model=replace(cfg.model, blocks=2, filters=32),
        data=replace(cfg.data, shuffle_buffer=4096),
        train=replace(
            cfg.train,
            batch_size=64,
            steps=200,
            warmup_steps=20,
            checkpoint_every=100,
            val_every=100,
            log_every=20,
            val_positions=1000,
            num_workers=min(cfg.train.num_workers, 1),
        ),
    )


def sample_options(cfg: Config, train: bool) -> SampleOptions:
    return SampleOptions(
        history_plies=cfg.data.history_plies,
        skip_plies=cfg.data.skip_plies,
        min_rating=cfg.data.min_train_rating if train else 0,
        decided_weight=cfg.data.decided_weight if train else 1.0,
        decided_material=cfg.data.decided_material,
        player_dropout=cfg.train.player_dropout if train else 0.0,
        rating_diff_dropout=cfg.train.rating_diff_dropout if train else 0.0,
        policy_result_weights=tuple(cfg.train.policy_result_weights) if train else (1.0,) * 3,
    )


def lr_factor(step: int, warmup: int, total: int) -> float:
    """Linear warmup to 1, then cosine decay to 0 at ``total``."""
    if warmup and step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))


def make_optimizer(model: torch.nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """AdamW with weight decay on conv/linear weights only (not biases, norms, embeddings)."""
    decay, plain = [], []
    for name, param in model.named_parameters():
        if param.ndim >= 2 and "embed" not in name:
            decay.append(param)
        else:
            plain.append(param)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": plain, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr)


def _is_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower()


def _empty_cache(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


class Trainer:
    """Optimisation steps and evaluation for one model on one device."""

    def __init__(
        self,
        model: Manticore,
        cfg: Config,
        device: torch.device,
        lr: float,
        total_steps: int,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.device = device
        self.optimizer = make_optimizer(model, lr, cfg.train.weight_decay)
        warmup = cfg.train.warmup_steps
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda s: lr_factor(s, warmup, total_steps)
        )
        self.micro_batch = cfg.train.batch_size
        use_amp = cfg.train.precision == "bf16" and device.type in ("mps", "cuda")
        self.amp_dtype = torch.bfloat16 if use_amp else None

    def _forward(
        self, batch: Mapping[str, torch.Tensor], aux: bool = False
    ) -> dict[str, torch.Tensor]:
        args = (batch["planes"], batch["player"], batch["rating"], batch.get("rating_diff"))
        if self.amp_dtype is None:
            return self.model.forward_all(*args, aux=aux)
        with torch.autocast(self.device.type, dtype=self.amp_dtype):
            return self.model.forward_all(*args, aux=aux)

    def to_device(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

    def step(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """One optimiser step. Halves the micro-batch and retries if the device runs out of
        memory, so the effective batch size never changes. Returns detached sums."""
        while True:
            try:
                return self._step(batch)
            except (RuntimeError, torch.OutOfMemoryError) as exc:
                if not _is_oom(exc) or self.micro_batch <= 16:
                    raise
                self.optimizer.zero_grad(set_to_none=True)
                _empty_cache(self.device)
                self.micro_batch //= 2
                log.warning("out of memory; micro-batch now %d", self.micro_batch)

    def _step(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        n = len(batch["move"])
        total_weight = batch["weight"].sum().clamp(min=1e-8)
        sums = {"loss": 0.0, "policy": 0.0, "value": 0.0, "correct": 0.0}
        for lo in range(0, n, self.micro_batch):
            part = {k: v[lo : lo + self.micro_batch] for k, v in batch.items()}
            share = part["weight"].sum() / total_weight
            out = self._forward(part, aux=True)
            losses = compute_losses(
                out["policy"],
                out["value"],
                part,
                value_weight=self.cfg.train.value_weight,
                smoothing=self.cfg.train.label_smoothing,
                teacher_mix=self.cfg.train.sf_policy_mix,
                moves_left=out.get("moves_left"),
                reply=out.get("reply"),
                moves_left_weight=self.cfg.train.moves_left_weight,
                reply_weight=self.cfg.train.reply_weight,
            )
            (losses.total * share).backward()
            sums["loss"] += losses.total.detach() * share
            sums["policy"] += losses.policy.detach() * share
            sums["value"] += losses.value.detach() * share
            sums["correct"] += losses.correct
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.train.grad_clip)
        self.optimizer.step()
        self.scheduler.step()
        return sums  # type: ignore[return-value]

    @torch.no_grad()
    def evaluate(self, batches: Iterable[Mapping[str, torch.Tensor]]) -> dict[str, Any]:
        """Policy NLL (no smoothing), value CE, top-1/top-3, overall and per source."""
        self.model.eval()
        per: dict[int, torch.Tensor] = {}
        for raw in batches:
            batch = self.to_device(raw)
            out = self._forward(batch)
            policy_logits, value_logits = out["policy"], out["value"]
            nll = policy_nll(policy_logits, batch["legal"], batch["move"])
            value = torch.nn.functional.cross_entropy(
                value_logits.float(), 2 - batch["result"], reduction="none"
            )
            top1 = topk_correct(policy_logits, batch["legal"], batch["move"], 1)
            top3 = topk_correct(policy_logits, batch["legal"], batch["move"], 3)
            stats = torch.stack([torch.ones_like(nll), nll, value, top1.float(), top3.float()], 1)
            for sid in batch["source"].unique().tolist():
                rows = stats[batch["source"] == sid].sum(0)
                per[sid] = per[sid] + rows if sid in per else rows
        return _summarise(per, self.cfg.train.value_weight)

    @torch.no_grad()
    def evaluate_sf(self, batches: Iterable[Mapping[str, torch.Tensor]]) -> dict[str, float]:
        """Value head against Stockfish: soft cross-entropy and the mean squared error of
        the expected score (win + draw / 2)."""
        self.model.eval()
        n = ce = se = 0.0
        teacher_n = teacher_ce = teacher_correct = 0.0
        for raw in batches:
            batch = self.to_device(raw)
            outputs = self._forward(batch)
            if "teacher_move" in batch:
                moves = batch["teacher_move"]
                logits, legal = outputs["policy"], batch["legal"]
                teacher_ce += float(policy_nll(logits, legal, moves).sum())
                teacher_correct += float(topk_correct(logits, legal, moves, 1).sum())
                teacher_n += len(moves)
            logv = torch.log_softmax(outputs["value"].float(), dim=1)
            target = batch["value_soft"]
            ce += float(-(target * logv).sum())
            score = logv.exp() @ torch.tensor([1.0, 0.5, 0.0], device=logv.device)
            se += float(
                ((score - target @ torch.tensor([1.0, 0.5, 0.0], device=logv.device)) ** 2).sum()
            )
            n += len(target)
        result = {"sf_value_ce": ce / max(n, 1.0), "sf_score_mse": se / max(n, 1.0)}
        if teacher_n:
            result.update(
                sf_policy_ce=teacher_ce / teacher_n, sf_policy_top1=teacher_correct / teacher_n
            )
        return result


def _summarise(per: Mapping[int, torch.Tensor], value_weight: float) -> dict[str, Any]:
    def describe(row: torch.Tensor) -> dict[str, float]:
        n, nll, value, top1, top3 = row.tolist()
        n = max(n, 1.0)
        return {
            "positions": int(n),
            "policy_loss": nll / n,
            "value_loss": value / n,
            "loss": (nll + value_weight * value) / n,
            "top1": top1 / n,
            "top3": top3 / n,
        }

    out: dict[str, Any] = {}
    if per:
        out = describe(sum(per.values()))  # type: ignore[arg-type]
    out["by_source"] = {SOURCE_NAMES.get(s, str(s)): describe(r) for s, r in sorted(per.items())}
    return out


@dataclass
class TrainResult:
    run_id: str
    run_dir: Path
    checkpoint_dir: Path
    steps: int
    positions_per_s: float
    best_val_top1: float | None
    last_val: dict[str, Any] = field(default_factory=dict)


def _rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.backends.mps.is_available():
        state["mps"] = torch.mps.get_rng_state()
    return state


def _set_rng_state(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "mps" in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["mps"])


def _save(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(dict(payload), tmp)
    tmp.replace(path)


def find_checkpoint(checkpoints: Path, resume: str) -> Path:
    """``resume`` is a checkpoint file, a run id, or ``latest`` (newest run)."""
    candidate = Path(resume)
    if candidate.suffix == ".pt" and candidate.is_file():
        return candidate
    if resume == "latest":
        runs = [d for d in checkpoints.iterdir() if d.is_dir() and any(d.glob(_CKPT_GLOB))]
        if not runs:
            raise FileNotFoundError(f"no checkpoints under {checkpoints}")
        run = max(runs, key=lambda d: max(p.stat().st_mtime for p in d.glob(_CKPT_GLOB)))
    else:
        run = checkpoints / resume
    found = sorted(run.glob(_CKPT_GLOB))
    if not found:
        raise FileNotFoundError(f"no checkpoints in {run}")
    return found[-1]


def _prune_checkpoints(directory: Path, keep: int) -> None:
    for old in sorted(directory.glob(_CKPT_GLOB))[:-keep]:
        old.unlink()


def _loader(dataset: ShardDataset | LabelDataset, workers: int) -> DataLoader:
    if workers == 0:
        return DataLoader(dataset, batch_size=None)
    return DataLoader(
        dataset,
        batch_size=None,
        num_workers=workers,
        prefetch_factor=4,
        multiprocessing_context="spawn",
    )


def train(
    cfg: Config,
    paths: Paths,
    *,
    mode: str = "pretrain",
    run_id: str | None = None,
    resume: str | None = None,
    steps: int | None = None,
    smoke: bool = False,
    init: Path | None = None,
    shards_root: Path | None = None,
    checkpoint_root: Path | None = None,
    replay: ReplayPlan | None = None,
) -> TrainResult:
    """Run (or resume) a training run and return where its outputs went.

    ``shards_root`` and ``checkpoint_root`` default to ``data/shards`` and
    ``models/checkpoints``; smoke runs keep both inside their run directory. ``replay``
    replaces the plain source weights with a new/replayed mix; a resumed run gets its plan
    back from the checkpoint.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    checkpoint_root = checkpoint_root or paths.checkpoints
    payload: dict[str, Any] | None = None
    if resume:
        ckpt_path = find_checkpoint(checkpoint_root, resume)
        payload = load_checkpoint(ckpt_path)
        cfg = build(Config, payload["config"])
        mode = payload["mode"]
        smoke = payload.get("smoke", False)
        run_id = run_id or payload["run_id"]
        log.info("resuming %s from %s (step %d)", run_id, ckpt_path, payload["step"])
    elif smoke:
        cfg = smoke_config(cfg)
    run_id = run_id or new_run_id(mode, smoke)
    run_dir = paths.run_dir(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    if smoke:
        checkpoint_root = run_dir / "checkpoints"
    ckpt_dir = checkpoint_root / run_id

    if smoke:
        from manticore.train.smoke import build_smoke_shards

        smoke_paths = Paths(run_dir / "smoke")
        if not smoke_paths.shard_manifest.exists():
            build_smoke_shards(smoke_paths, paths, cfg.seed)
        shards_root = smoke_paths.shards
    shards_root = shards_root or paths.shards
    manifest = _read_manifest(shards_root)
    entries = manifest_entries(manifest)
    data_hash = manifest_hash(manifest)
    if payload and payload.get("manifest_hash") != data_hash:
        log.warning("the shard set changed since this checkpoint; data order will differ")

    total_steps = steps or (payload["total_steps"] if payload else cfg.train.steps)
    if payload and payload.get("replay"):
        replay = plan_from_payload(shards_root, entries, payload["replay"])
    weights = dict(cfg.data.source_weights)
    if smoke:
        weights = {e.source: 1.0 for e in entries}
    device = resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)
    lr = cfg.train.lr if mode == "pretrain" else cfg.train.finetune_lr
    init_path: Path | None = None
    if mode == "finetune" and payload is None:
        start_from = init or paths.best_model
        init_path = Path(start_from)
        model, base_payload = load_model(start_from)
        if init is None:
            cfg = config_for_model(cfg, base_payload["shape"])
        elif model.shape != NetShape.from_config(cfg.model, cfg.data.history_plies):
            raise ValueError(f"{start_from} has a different network shape than the config")
        log.info("fine-tuning from %s", start_from)
    else:
        model = Manticore(NetShape.from_config(cfg.model, cfg.data.history_plies))
    shape = model.shape
    model.to(device)
    trainer = Trainer(model, cfg, device, lr, total_steps)

    step, cursor, best_top1 = 0, {}, None
    best_sf: float | None = None  # Stockfish-label runs: lowest policy + weighted sf value loss
    if payload:
        model.load_state_dict(payload["model"])
        trainer.optimizer.load_state_dict(payload["optimizer"])
        trainer.scheduler.load_state_dict(payload["scheduler"])
        trainer.micro_batch = payload.get("micro_batch", trainer.micro_batch)
        step, cursor, best_top1 = payload["step"], dict(payload["cursor"]), payload["best_top1"]
        best_sf = payload.get("best_sf")
        _set_rng_state(payload["rng"])
    if not (run_dir / "config.yaml").exists():
        (run_dir / "config.yaml").write_text(dump_yaml(cfg), encoding="utf-8")

    metrics = MetricsLog(run_dir / "metrics.jsonl")
    params = count_parameters(model)
    log.info(
        "run %s: %s, %s parameters, device %s, %s steps of %d",
        run_id,
        mode,
        f"{params:,}",
        device,
        f"{total_steps:,}",
        cfg.train.batch_size,
    )
    print(f"model: {params:,} parameters ({shape.blocks}x{shape.filters}, se={shape.se})")

    train_sources = group_shards(shards_root, entries, "train")
    if replay is not None:
        train_sources, weights = dict(replay.sources), dict(replay.weights)
        log.info(
            "replay mix: %.0f%% new data (%s new positions in %d shards), the rest replayed",
            100 * replay.new_share,
            f"{replay.new_positions:,}",
            len(replay.new_shards),
        )
    val_sources = group_shards(shards_root, entries, "val")
    val_set: FixedSample | None = None
    if val_sources:
        started = time.monotonic()
        val_set = fixed_sample(
            val_sources, cfg.train.val_positions, cfg.seed, sample_options(cfg, False)
        )
        log.info(
            "validation set: %s positions (%.0fs)", f"{len(val_set):,}", time.monotonic() - started
        )

    label_train: list[Path] = []
    sf_holdout = []
    if cfg.train.sf_labels:
        label_train, held = split_chunks(
            paths.root / cfg.train.sf_labels, cfg.train.sf_holdout_chunks
        )
        budget = cfg.train.sf_val_positions
        for i, path in enumerate(held):
            if budget == 0:
                break
            limit = math.ceil(budget / (len(held) - i))
            chunk = load_label_chunk(path, limit)
            if cfg.train.sf_policy_mix and chunk.teacher_move is None:
                raise ValueError("sf_policy_mix requires label --policy")
            sf_holdout.append(chunk)
            budget -= len(chunk)
        log.info(
            "Stockfish labels: %d train chunks, %s holdout positions, value mix %.2f",
            len(label_train),
            f"{sum(map(len, sf_holdout)):,}",
            cfg.train.sf_value_mix,
        )

    def checkpoint_payload() -> dict[str, Any]:
        return {
            "kind": "checkpoint",
            "run_id": run_id,
            "mode": mode,
            "smoke": smoke,
            "step": step,
            "total_steps": total_steps,
            "model": model.state_dict(),
            "optimizer": trainer.optimizer.state_dict(),
            "scheduler": trainer.scheduler.state_dict(),
            "micro_batch": trainer.micro_batch,
            "shape": asdict(shape),
            "config": to_dict(cfg),
            "config_hash": config_hash(cfg),
            "manifest_hash": data_hash,
            "cursor": dict(cursor),
            "best_top1": best_top1,
            "best_sf": best_sf,
            "rng": _rng_state(),
            "replay": replay.to_payload() if replay is not None else None,
            "init": str(init_path) if init_path else (payload or {}).get("init"),
            "saved_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }

    def validate() -> dict[str, Any]:
        nonlocal best_top1, best_sf
        if val_set is None or not len(val_set):
            return {}
        started = time.monotonic()
        result = trainer.evaluate(val_set.batches(cfg.train.batch_size, sample_options(cfg, False)))
        sf_note = ""
        if sf_holdout:
            batches = (
                batch
                for chunk in sf_holdout
                for batch in holdout_batches(
                    chunk, cfg.train.batch_size, sample_options(cfg, False)
                )
            )
            result.update(trainer.evaluate_sf(batches))
            sf_note = f" sf_ce {result['sf_value_ce']:.4f} sf_mse {result['sf_score_mse']:.4f}"
        result.update(kind="val", step=step, seconds=round(time.monotonic() - started, 1))
        metrics.write(result)
        print(
            f"val step {step}: top1 {result['top1']:.4f} top3 {result['top3']:.4f} "
            f"policy {result['policy_loss']:.4f} value {result['value_loss']:.4f}{sf_note}"
        )
        improved = best_top1 is None or result["top1"] > best_top1
        if improved:
            best_top1 = result["top1"]
        if sf_holdout:  # best.pt follows the combined loss against Stockfish
            mix = cfg.train.sf_policy_mix
            policy = (1 - mix) * result["policy_loss"] + mix * result.get("sf_policy_ce", 0.0)
            combined = policy + cfg.train.value_weight * result["sf_value_ce"]
            improved = best_sf is None or combined < best_sf
            best_sf = combined if improved else best_sf
        if improved:
            best = checkpoint_payload()
            for key in ("optimizer", "scheduler", "rng"):
                best.pop(key)
            best.update(kind="model", val=result)
            _save(ckpt_dir / "best.pt", best)
        return result

    options = sample_options(cfg, True)
    window = {"loss": 0.0, "policy": 0.0, "value": 0.0, "correct": 0.0}
    window_n, window_start = 0, time.monotonic()
    run_start, run_positions = time.monotonic(), 0
    last_val: dict[str, Any] = {}
    every = cfg.train.checkpoint_every
    drawn: Counter[str] = Counter()
    try:
        while step < total_steps:
            segment_end = min(total_steps, (step // every + 1) * every)
            dataset: ShardDataset | LabelDataset
            if label_train:
                dataset = LabelDataset(
                    label_train,
                    batch_size=cfg.train.batch_size,
                    options=options,
                    mix=cfg.train.sf_value_mix,
                    seed=cfg.seed,
                    segment=step,
                )
            else:
                dataset = ShardDataset(
                    train_sources,
                    weights,
                    batch_size=cfg.train.batch_size,
                    shuffle_buffer=cfg.data.shuffle_buffer,
                    options=options,
                    seed=cfg.seed,
                    cursor=cursor,
                    segment=step,
                )
            drawn = Counter()
            for raw in _loader(dataset, cfg.train.num_workers):
                batch = trainer.to_device(raw)
                sums = trainer.step(batch)
                step += 1
                ids, counts = np.unique(raw["source"].numpy(), return_counts=True)
                for sid, count in zip(ids.tolist(), counts.tolist(), strict=True):
                    drawn[SOURCE_NAMES.get(sid, str(sid))] += count
                for key in window:
                    window[key] += sums[key]
                window_n += 1
                run_positions += len(raw["move"])
                if step % cfg.train.log_every == 0 or step == segment_end:
                    elapsed = time.monotonic() - window_start
                    values = {k: float(v) for k, v in window.items()}
                    record = {
                        "kind": "train",
                        "step": step,
                        "loss": values["loss"] / window_n,
                        "policy_loss": values["policy"] / window_n,
                        "value_loss": values["value"] / window_n,
                        "top1": values["correct"] / (window_n * cfg.train.batch_size),
                        "lr": trainer.scheduler.get_last_lr()[0],
                        "positions_per_s": window_n * cfg.train.batch_size / max(elapsed, 1e-9),
                        "elapsed_s": round(time.monotonic() - run_start, 1),
                    }
                    metrics.write(record)
                    log.info(
                        "step %d loss %.4f top1 %.3f lr %.2e %.0f pos/s",
                        step,
                        record["loss"],
                        record["top1"],
                        record["lr"],
                        record["positions_per_s"],
                    )
                    window = dict.fromkeys(window, 0.0)
                    window_n, window_start = 0, time.monotonic()
                if step % cfg.train.val_every == 0:
                    last_val = validate()
                if step >= segment_end:
                    break
            for name, count in drawn.items():
                cursor[name] = cursor.get(name, 0) + count
            drawn = Counter()
            _save(ckpt_dir / f"ckpt-{step:07d}.pt", checkpoint_payload())
            _prune_checkpoints(ckpt_dir, cfg.train.keep_checkpoints)
    except KeyboardInterrupt:
        # Resuming from here is deterministic but no longer matches an uninterrupted run.
        log.warning("interrupted at step %d; saving a checkpoint", step)
        for name, count in drawn.items():
            cursor[name] = cursor.get(name, 0) + count
        _save(ckpt_dir / f"ckpt-{step:07d}.pt", checkpoint_payload())
        raise
    if not last_val or last_val.get("step") != step:
        last_val = validate()
    seconds = time.monotonic() - run_start
    result = TrainResult(
        run_id=run_id,
        run_dir=run_dir,
        checkpoint_dir=ckpt_dir,
        steps=step,
        positions_per_s=run_positions / max(seconds, 1e-9),
        best_val_top1=best_top1,
        last_val=last_val,
    )
    metrics.write(
        {
            "kind": "summary",
            "step": step,
            "seconds": round(seconds, 1),
            "positions": run_positions,
            "positions_per_s": result.positions_per_s,
            "best_val_top1": best_top1,
        }
    )
    return result


def _read_manifest(shards_root: Path) -> dict[str, Any]:
    path = shards_root / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"no shard manifest at {path}; run `manticore prep` first")
    return json.loads(path.read_text(encoding="utf-8"))
