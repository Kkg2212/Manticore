"""Losses, accuracy and the metrics log of a training run."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from humannet.model.net import masked_logits


@dataclass
class Losses:
    total: torch.Tensor
    policy: torch.Tensor
    value: torch.Tensor
    correct: torch.Tensor  # number of positions where the top move was the move played


def value_target(result: torch.Tensor) -> torch.Tensor:
    """Result codes (0 loss, 1 draw, 2 win) -> value logit index (0 win, 1 draw, 2 loss)."""
    return 2 - result


def policy_nll(
    logits: torch.Tensor, legal: torch.Tensor, target: torch.Tensor, smoothing: float = 0.0
) -> torch.Tensor:
    """Per-position cross-entropy over legal moves only.

    Label smoothing spreads ``smoothing`` of the target mass evenly over the legal moves
    (never over illegal ones, whose log-probability is -inf).
    """
    logp = F.log_softmax(masked_logits(logits.float(), legal), dim=1)
    nll = -logp.gather(1, target[:, None]).squeeze(1)
    if smoothing <= 0:
        return nll
    spread = -logp.masked_fill(~legal, 0.0).sum(1) / legal.sum(1).clamp(min=1)
    return (1 - smoothing) * nll + smoothing * spread


def compute_losses(
    policy_logits: torch.Tensor,
    value_logits: torch.Tensor,
    batch: Mapping[str, torch.Tensor],
    *,
    value_weight: float,
    smoothing: float,
) -> Losses:
    """Weighted mean losses for a batch: policy CE + ``value_weight`` x value CE."""
    weight = batch["weight"]
    norm = weight.sum().clamp(min=1e-8)
    policy = (policy_nll(policy_logits, batch["legal"], batch["move"], smoothing) * weight).sum()
    value = F.cross_entropy(value_logits.float(), value_target(batch["result"]), reduction="none")
    value = (value * weight).sum()
    policy, value = policy / norm, value / norm
    top = masked_logits(policy_logits.detach().float(), batch["legal"]).argmax(1)
    correct = (top == batch["move"]).sum()
    return Losses(policy + value_weight * value, policy, value, correct)


def topk_correct(
    logits: torch.Tensor, legal: torch.Tensor, target: torch.Tensor, k: int
) -> torch.Tensor:
    """Bool per position: the move played is among the ``k`` most likely legal moves."""
    top = masked_logits(logits.float(), legal).topk(k, dim=1).indices
    return (top == target[:, None]).any(1)


class MetricsLog:
    """Appends one JSON object per line to ``runs/<run_id>/metrics.jsonl``."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: Mapping[str, Any]) -> None:
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, separators=(",", ":")) + "\n")


def read_metrics(path: Path, kind: str | None = None) -> list[dict[str, Any]]:
    """Records of a metrics log, optionally only those of one ``kind``."""
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return [r for r in rows if kind is None or r.get("kind") == kind]
