"""Value-head calibration: are the W/D/L predictions right as often as they claim?

Scored against the real results of the held-out ``test`` games:

- Brier score over the three outcomes (0 is perfect, 2 the worst possible), next to the
  Brier score of always predicting the base rates, and the skill score 1 - Brier / base.
- Log loss of the actual outcome.
- Expected calibration error (ECE) of the expected score W + D/2 against the actual score
  (1, 0.5, 0), over 15 equal-width bins, plus the same per outcome averaged over
  W, D and L ("classwise").
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from manticore.config import Config, resolve_device
from manticore.eval.common import markdown_table, write_json
from manticore.eval.testdata import PHASES, Predictions, predict, split_items
from manticore.model.checkpoint import is_trusted, load_model
from manticore.paths import Paths
from manticore.prep.shards import SOURCE_IDS

BINS = 15
SOURCE_NAMES = {i: name for name, i in SOURCE_IDS.items()}


def one_hot(result: np.ndarray) -> np.ndarray:
    """Results (0 loss, 1 draw, 2 win) -> (N, 3) indicators in W/D/L order."""
    out = np.zeros((len(result), 3), dtype=np.float64)
    out[np.arange(len(result)), 2 - result.astype(np.int64)] = 1.0
    return out


def brier(wdl: np.ndarray, result: np.ndarray) -> float:
    return float(((wdl - one_hot(result)) ** 2).sum(axis=1).mean())


def log_loss(wdl: np.ndarray, result: np.ndarray) -> float:
    p = wdl[np.arange(len(result)), 2 - result.astype(np.int64)]
    return float(-np.log(np.clip(p, 1e-12, 1.0)).mean())


def reliability(
    predicted: np.ndarray, actual: np.ndarray, bins: int = BINS
) -> tuple[float, list[dict[str, float]]]:
    """ECE of ``predicted`` probabilities/scores in [0, 1] against ``actual`` outcomes, and
    the per-bin table (empty bins left out)."""
    which = np.minimum((predicted * bins).astype(np.int64), bins - 1)
    table, ece = [], 0.0
    for b in range(bins):
        mask = which == b
        n = int(mask.sum())
        if not n:
            continue
        mean_p, mean_a = float(predicted[mask].mean()), float(actual[mask].mean())
        ece += n / len(predicted) * abs(mean_p - mean_a)
        table.append(
            {
                "low": b / bins,
                "high": (b + 1) / bins,
                "positions": n,
                "predicted": mean_p,
                "actual": mean_a,
            }
        )
    return ece, table


def calibration(wdl: np.ndarray, result: np.ndarray) -> dict[str, Any]:
    """All scores for one set of predictions."""
    wdl = wdl.astype(np.float64)
    truth = one_hot(result)
    base = np.broadcast_to(truth.mean(axis=0), truth.shape)
    expected = wdl[:, 0] + 0.5 * wdl[:, 1]
    actual = result.astype(np.float64) / 2.0
    ece, table = reliability(expected, actual)
    classwise = float(np.mean([reliability(wdl[:, k], truth[:, k])[0] for k in range(3)]))
    score = brier(wdl, result)
    base_score = float(((base - truth) ** 2).sum(axis=1).mean())
    return {
        "positions": len(result),
        "brier": score,
        "brier_base_rate": base_score,
        "skill": 1.0 - score / base_score if base_score else 0.0,
        "log_loss": log_loss(wdl, result),
        "ece": ece,
        "ece_classwise": classwise,
        "predicted_wdl": wdl.mean(axis=0).tolist(),
        "actual_wdl": truth.mean(axis=0).tolist(),
        "reliability": table,
    }


def summarise(pred: Predictions) -> dict[str, Any]:
    out = calibration(pred.wdl, pred.result)
    out["by_source"] = {
        SOURCE_NAMES.get(int(s), str(int(s))): calibration(
            pred.wdl[pred.source == s], pred.result[pred.source == s]
        )
        for s in np.unique(pred.source)
    }
    phase = pred.phase
    out["by_phase"] = {
        PHASES[p]: calibration(pred.wdl[phase == p], pred.result[phase == p])
        for p in np.unique(phase)
    }
    return out


def _row(name: str, c: Mapping[str, Any]) -> list[object]:
    w, d, loss = c["predicted_wdl"]
    aw, ad, al = c["actual_wdl"]
    return [
        name,
        c["positions"],
        f"{c['brier']:.4f}",
        f"{c['brier_base_rate']:.4f}",
        f"{c['skill']:.3f}",
        f"{c['log_loss']:.4f}",
        f"{c['ece']:.4f}",
        f"{c['ece_classwise']:.4f}",
        f"{w:.2f}/{d:.2f}/{loss:.2f}",
        f"{aw:.2f}/{ad:.2f}/{al:.2f}",
    ]


def format_report(summary: Mapping[str, Any], model: str = "") -> str:
    headers = [
        "group",
        "positions",
        "Brier",
        "base-rate Brier",
        "skill",
        "log loss",
        "ECE",
        "classwise ECE",
        "predicted W/D/L",
        "actual W/D/L",
    ]
    rows = [_row("all", summary)]
    rows += [_row(k, v) for k, v in summary["by_source"].items()]
    rows += [_row(k, v) for k, v in summary["by_phase"].items()]
    bins = [
        [
            f"{b['low']:.2f}-{b['high']:.2f}",
            b["positions"],
            f"{b['predicted']:.3f}",
            f"{b['actual']:.3f}",
        ]
        for b in summary["reliability"]
    ]
    parts = [
        "# Value calibration on the test split",
        "",
        f"Model `{model}`." if model else "",
        "",
        markdown_table(headers, rows),
        "",
        "## Reliability of the expected score (W + D/2)",
        "",
        markdown_table(["predicted", "positions", "mean predicted", "mean actual"], bins),
    ]
    return "\n".join(parts) + "\n"


def write_reports(summary: dict[str, Any], run_dir: Path, model: str) -> None:
    write_json(run_dir / "calibration.json", {"model": model, **summary})
    (run_dir / "calibration.md").write_text(format_report(summary, model), encoding="utf-8")


def run_calibration(
    cfg: Config,
    paths: Paths,
    model_path: Path,
    *,
    run_dir: Path,
    max_positions: int,
    workers: int = 2,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Score the value head on the test split; writes ``calibration.{json,md}``."""
    device = resolve_device(cfg.device)
    model, _ = load_model(model_path, device, safe=not is_trusted(model_path, paths))
    started = time.monotonic()
    pred = predict(
        model,
        device,
        split_items(paths, max_positions, cfg.seed),
        batch_size=cfg.eval.batch_size,
        workers=workers,
    )
    log(f"calibration: {len(pred):,} positions in {time.monotonic() - started:.0f}s")
    summary = summarise(pred)
    write_reports(summary, run_dir, str(model_path))
    return summary
