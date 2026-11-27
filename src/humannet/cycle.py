"""One continuous-learning cycle: ingest, prep, fine-tune on a replay mix, gate, promote.

``humannet cycle`` (nightly via ``ops/``) does, in order:

1. take ``data/cycle.lock`` (an flock, so a crashed run never leaves a stale lock); if
   another cycle holds it, log that and stop.
2. ingest new games from every source in ``cycle.sources`` since their stored cursors.
3. prep the new games into shards; months roll from test to val to train on their own.
4. count train positions the current best has never learned from; below
   ``cycle.min_new_positions`` the cycle stops here.
5. fine-tune from ``models/best/`` on the replay mix (see :mod:`humannet.train.replay`).
6. gate the candidate against the current best (see :mod:`humannet.eval.gate`).
7. promote it if the gate passed: a new ``models/versions/vNNNN/`` (weights, checked ONNX
   export, data window), a copy in ``models/best/`` and a registry entry. Old cycle
   checkpoints are pruned, promoted ones never.
8. release the lock and log a one-paragraph summary, also appended to ``runs/cycles.jsonl``.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import shutil
import time
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from humannet.config import Config, load_players
from humannet.paths import Paths
from humannet.registry import (
    CYCLE_PREFIX,
    install_best,
    load_registry,
    prune_cycle_checkpoints,
    relative,
    save_registry,
    seen_shards,
    utc_now,
    version_name,
    write_data_window,
)

log = logging.getLogger(__name__)

INGEST_ORDER = ("chesscom", "lichess_elite", "lichess_top", "lichess_dump", "local")


@contextmanager
def cycle_lock(paths: Paths) -> Iterator[bool]:
    """Hold the cycle lock for the duration of the block; yields False if it is taken."""
    paths.cycle_lock.parent.mkdir(parents=True, exist_ok=True)
    fh = open(paths.cycle_lock, "a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        fh.seek(0)
        fh.truncate()
        fh.write(f"pid {os.getpid()} since {utc_now()}\n")
        fh.flush()
        try:
            yield True
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
    finally:
        fh.close()


def config_for_model(cfg: Config, shape: Mapping[str, Any]) -> Config:
    """``cfg`` with the network shape of an existing checkpoint, so fine-tuning it works
    whatever the model section of the config says now."""
    model = replace(
        cfg.model,
        blocks=shape["blocks"],
        filters=shape["filters"],
        se=shape["se"],
        se_ratio=shape["se_ratio"],
        player_embed_dim=shape["player_embed_dim"],
        num_players=shape["num_players"],
        rating_conditioning=shape["rating_conditioning"],
    )
    data = replace(cfg.data, history_plies=shape["history_plies"])
    return replace(cfg, model=model, data=data)


def promote_model(
    cfg: Config,
    paths: Paths,
    model_path: Path,
    *,
    kind: str,
    train_shards: Collection[str],
    manifest_hash: str,
    run_id: str | None = None,
    gate: Mapping[str, Any] | None = None,
    metrics: Mapping[str, Any] | None = None,
    data: Mapping[str, Any] | None = None,
    log: Callable[[str], None] = log.info,
) -> dict[str, Any]:
    """Make ``model_path`` the new best version and return its registry entry.

    The ONNX export is checked against PyTorch before anything becomes visible; if parity
    fails nothing is promoted.
    """
    from humannet.model.checkpoint import is_trusted, load_model
    from humannet.model.export import check_parity, export_onnx, parity_inputs

    registry = load_registry(paths)
    name = version_name(registry.next_number())
    final = paths.version_dir(name)
    if final.exists():
        raise FileExistsError(f"{final} already exists but is not in the registry")
    staging = paths.versions / f".{name}.tmp"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    try:
        model, payload = load_model(model_path, safe=not is_trusted(model_path, paths))
        promoted_at = utc_now()
        torch.save(
            {
                "kind": "model",
                "version": name,
                "parent": registry.best,
                "shape": payload["shape"],
                "model": model.state_dict(),
                "config": payload.get("config"),
                "step": payload.get("step"),
                "run_id": payload.get("run_id"),
                "manifest_hash": payload.get("manifest_hash"),
                "val": payload.get("val"),
                "promoted_at": promoted_at,
            },
            staging / "model.pt",
        )
        export_onnx(model, staging / "model.onnx")
        inputs = parity_inputs(model, cfg.gate.parity_positions, cfg.seed, paths)
        parity = check_parity(model, staging / "model.onnx", inputs, cfg.gate.parity_tolerance)
        log(parity.describe())
        if not parity.ok:
            raise RuntimeError(f"not promoting {model_path}: {parity.describe()}")
        write_data_window(staging / "data.json", manifest_hash, train_shards)
        os.replace(staging, final)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    install_best(paths, final)
    entry = {
        "version": int(name[1:]),
        "name": name,
        "parent": registry.best,
        "created_at": promoted_at,
        "kind": kind,
        "run_id": run_id or payload.get("run_id"),
        "source": relative(paths, model_path),
        "step": payload.get("step"),
        "files": {
            "model": relative(paths, final / "model.pt"),
            "onnx": relative(paths, final / "model.onnx"),
            "data_window": relative(paths, final / "data.json"),
        },
        "onnx_parity": {
            "max_abs_diff": parity.max_abs_diff,
            "positions": parity.positions,
            "inputs": parity.inputs_from,
        },
        "data": {"manifest_hash": manifest_hash, "train_shards": len(train_shards), **(data or {})},
        "metrics": {"val": payload.get("val"), **({"test": dict(metrics)} if metrics else {})},
        "gate": dict(gate) if gate else None,
    }
    registry.versions.append(entry)
    registry.best = name
    save_registry(paths, registry)
    log(f"promoted {model_path} as {name}; models/best now holds it")
    return entry


def baseline_window(paths: Paths, model_path: Path) -> tuple[list[str], str, str]:
    """Data window for a model promoted by hand: ``(train shards, manifest hash, note)``.

    A checkpoint records the hash of the shard set it was trained on. When that is still
    the current set, the window is exactly its train shards; otherwise it can't be
    reconstructed, so every current train shard counts as seen (the next cycle then waits
    for genuinely new data rather than retraining on old data as if it were new).
    """
    from humannet.model.checkpoint import load_checkpoint
    from humannet.prep.shards import load_manifest, manifest_entries, manifest_hash
    from humannet.train.replay import train_shards

    manifest = load_manifest(paths)
    current = manifest_hash(manifest)
    shards = train_shards(manifest_entries(manifest))
    payload = load_checkpoint(model_path, safe=True)
    if payload.get("manifest_hash") == current:
        note = "trained on the current shard set"
    else:
        note = "shard set changed since training; every current train shard counts as seen"
    return shards, current, note


def ingest_sources(
    cfg: Config, paths: Paths, log: Callable[[str], None] = log.info
) -> dict[str, dict[str, int]]:
    """Ingest every source in ``cycle.sources``; returns games added per source."""
    from humannet.ingest.runner import run_ingest

    added: dict[str, dict[str, int]] = {}
    for name in (s for s in INGEST_ORDER if s in cfg.cycle.sources):
        if name == "lichess_dump" and not cfg.ingest.dump.months:
            log("ingest: skipping lichess_dump (no months listed in ingest.dump.months)")
            continue
        for summary in run_ingest(cfg, paths, name):
            log("ingest: " + summary.describe())
            added[summary.source] = {
                "added": summary.added,
                "duplicates": summary.duplicates,
                "errors": len(summary.errors),
            }
    return added


@dataclass
class CycleResult:
    run_id: str
    status: str  # locked, no_model, waiting, promoted, rejected or failed
    summary: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status not in ("failed", "no_model")


def new_cycle_id(now: datetime | None = None) -> str:
    return CYCLE_PREFIX + (now or datetime.now(UTC)).strftime("%Y%m%d-%H%M%S")


def run_cycle(
    cfg: Config,
    paths: Paths,
    *,
    force: bool = False,
    skip_ingest: bool = False,
    engine_args: Sequence[str] = (),
    workers: int = 3,
    run_id: str | None = None,
    log: Callable[[str], None] = log.info,
) -> CycleResult:
    """One full cycle (see the module docstring). ``force`` fine-tunes even when too few
    new positions arrived; ``skip_ingest`` works with the games already stored."""
    run_id = run_id or new_cycle_id()
    with cycle_lock(paths) as acquired:
        if not acquired:
            result = CycleResult(run_id, "locked", "another cycle is running; skipped")
            log(f"{run_id}: {result.summary}")
            _append_history(paths, result)
            return result
        started = time.monotonic()
        details: dict[str, Any] = {"started_at": utc_now(), "force": force}
        result = CycleResult(run_id, "failed", details=details)
        try:
            _cycle(cfg, paths, result, force, skip_ingest, engine_args, workers, log)
        except Exception as exc:
            logging.getLogger(__name__).exception("cycle %s failed", run_id)
            result.status = "failed"
            details["error"] = f"{type(exc).__name__}: {exc}"
        details["seconds"] = round(time.monotonic() - started, 1)
        result.summary = describe(result)
        log(result.summary)
        _append_history(paths, result)
        run_dir = paths.run_dir(run_id)
        if run_dir.is_dir():
            (run_dir / "summary.json").write_text(
                json.dumps(_history_row(result), indent=1, default=str), encoding="utf-8"
            )
            (run_dir / "summary.md").write_text(
                f"# {run_id}\n\n{result.summary}\n", encoding="utf-8"
            )
        return result


def _cycle(
    cfg: Config,
    paths: Paths,
    result: CycleResult,
    force: bool,
    skip_ingest: bool,
    engine_args: Sequence[str],
    workers: int,
    log: Callable[[str], None],
) -> None:
    from humannet.eval.gate import run_gate
    from humannet.model.checkpoint import load_checkpoint
    from humannet.prep.shards import load_manifest, manifest_entries, manifest_hash, run_prep
    from humannet.train.replay import finetune_steps, plan_replay, train_shards
    from humannet.train.train import train

    details = result.details
    registry = load_registry(paths)
    best = registry.best_entry()
    if best is None or not paths.best_model.is_file():
        result.status = "no_model"
        details["error"] = (
            "no promoted model yet; promote a starting point first, e.g. "
            "`humannet promote --model models/checkpoints/<run>/best.pt`"
        )
        return
    details["best"] = best["name"]
    paths.ensure_dirs()

    if skip_ingest:
        log("ingest: skipped (--skip-ingest)")
        details["ingest"] = None
    else:
        details["ingest"] = ingest_sources(cfg, paths, log)

    prep = run_prep(cfg, paths, load_players(paths=paths), workers=cfg.data.prep_workers)
    log(prep.describe())
    details["prep"] = {
        "added_games": prep.added_games,
        "added_positions": prep.added_positions,
        "moved_months": prep.moved_months,
    }

    manifest = load_manifest(paths)
    entries = manifest_entries(manifest)
    seen = seen_shards(paths)
    if seen is None:
        log("the best model has no data window; counting every current train shard as seen")
        seen = set(train_shards(entries))
    plan = plan_replay(
        paths.shards,
        entries,
        seen,
        new_fraction=cfg.cycle.new_fraction,
        source_weights=cfg.data.source_weights,
        replay_weights=cfg.cycle.replay_weights or None,
    )
    details["new_positions"] = plan.new_positions
    details["new_by_source"] = plan.new_by_source
    details["min_new_positions"] = cfg.cycle.min_new_positions
    if plan.new_positions < cfg.cycle.min_new_positions and not force:
        result.status = "waiting"
        return

    best_payload = load_checkpoint(paths.best_model, safe=True)
    ft_cfg = config_for_model(cfg, best_payload["shape"])
    steps = finetune_steps(
        plan.new_positions,
        new_fraction=plan.new_share,
        batch_size=ft_cfg.train.batch_size,
        new_epochs=cfg.cycle.new_epochs,
        max_steps=cfg.cycle.steps,
    )
    details["finetune"] = {"steps": steps, "new_share": plan.new_share}
    log(
        f"fine-tuning {best['name']} for {steps:,} steps, {100 * plan.new_share:.0f}% new data "
        f"({plan.new_positions:,} new positions)"
    )
    trained = train(
        ft_cfg,
        paths,
        mode="finetune",
        run_id=result.run_id,
        steps=steps,
        init=paths.best_model,
        replay=plan,
    )
    candidate = trained.checkpoint_dir / "best.pt"
    details["finetune"]["best_val_top1"] = trained.best_val_top1
    details["candidate"] = relative(paths, candidate)

    report = run_gate(
        cfg,
        paths,
        candidate,
        paths.best_model,
        trained.run_dir,
        baseline_name=f"Best {best['name']}",
        engine_args=engine_args,
        workers=workers,
        log=log,
    )
    details["gate"] = {
        "passed": report.passed,
        "reasons": report.reasons,
        "summary": report.summary(),
        "report": relative(paths, trained.run_dir / "gate.md"),
    }
    if report.passed:
        sprt = report.check("sprt")
        entry = promote_model(
            cfg,
            paths,
            candidate,
            kind="cycle",
            run_id=result.run_id,
            train_shards=train_shards(entries),
            manifest_hash=manifest_hash(manifest),
            gate={
                "passed": True,
                "report": relative(paths, trained.run_dir / "gate.json"),
                "sprt": sprt.details.get("sprt") if sprt else None,
                "summary": report.summary(),
            },
            metrics=report.candidate_metrics,
            data={
                "new_positions": plan.new_positions,
                "new_shards": len(plan.new_shards),
                "new_share": plan.new_share,
                "date_range": manifest.get("date_range"),
            },
            log=log,
        )
        details["promoted"] = entry["name"]
        result.status = "promoted"
    else:
        result.status = "rejected"
    deleted = prune_cycle_checkpoints(paths, cfg.cycle.keep_checkpoints, load_registry(paths))
    details["pruned"] = [p.name for p in deleted]


def describe(result: CycleResult) -> str:
    """The one-paragraph summary of a cycle."""
    d = result.details
    if result.status == "locked":
        return f"{result.run_id}: {result.summary}"
    parts = [f"Cycle {result.run_id}"]
    if d.get("best"):
        parts[0] += f" (best model {d['best']})"
    ingest = d.get("ingest")
    if ingest:
        total = sum(v["added"] for v in ingest.values())
        each = ", ".join(f"{k} {v['added']:,}" for k, v in ingest.items())
        parts.append(f"ingested {total:,} new games ({each})")
    elif "ingest" in d:
        parts.append("skipped ingest")
    prep = d.get("prep")
    if prep:
        text = f"prep added {prep['added_positions']:,} positions"
        if prep["moved_months"]:
            text += f" and moved {prep['moved_months']} month folders between splits"
        parts.append(text)
    if "new_positions" in d:
        parts.append(
            f"{d['new_positions']:,} training positions are new to the best model "
            f"(threshold {d['min_new_positions']:,})"
        )
    sentence = ", ".join(parts) + "."
    if result.status == "waiting":
        sentence += (
            " Not enough new training data, so no fine-tune this time (games from the newest "
            "months sit in the test and val splits until a newer month starts)."
        )
    ft = d.get("finetune")
    if ft:
        val = ft.get("best_val_top1")
        sentence += (
            f" Fine-tuned for {ft['steps']:,} steps with {100 * ft['new_share']:.0f}% new data"
            + (f" (best val top-1 {val:.4f})" if val is not None else "")
            + "."
        )
    gate = d.get("gate")
    if gate:
        sentence += f" The {gate['summary']}."
    if result.status == "promoted":
        sentence += f" Promoted as {d['promoted']}."
    elif result.status == "rejected":
        sentence += " The current best stays."
    if d.get("pruned"):
        sentence += f" Pruned {len(d['pruned'])} old cycle checkpoint folder(s)."
    if result.status in ("failed", "no_model"):
        sentence += f" Stopped: {d.get('error', 'unknown error')}."
    if "seconds" in d:
        took = d["seconds"]
        sentence += f" Took {took:.0f} s." if took < 120 else f" Took {took / 60:.0f} min."
    return sentence


def _history_row(result: CycleResult) -> dict[str, Any]:
    return {
        "run_id": result.run_id,
        "status": result.status,
        "summary": result.summary,
        **result.details,
    }


def _append_history(paths: Paths, result: CycleResult) -> None:
    paths.cycle_history.parent.mkdir(parents=True, exist_ok=True)
    with open(paths.cycle_history, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(_history_row(result), default=str) + "\n")
