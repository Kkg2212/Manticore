"""Losses, accuracy and the metrics log of a training run."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from manticore.model.net import masked_logits


@dataclass
class Losses:
    total: torch.Tensor
    policy: torch.Tensor
    value: torch.Tensor
    correct: torch.Tensor  # number of positions where the top move was the move played
    moves_left: torch.Tensor | None = None
    reply: torch.Tensor | None = None


def value_target(result: torch.Tensor) -> torch.Tensor:
    """Result codes (0 loss, 1 draw, 2 win) -> value logit index (0 win, 1 draw, 2 loss)."""
    return 2 - result


def policy_nll(
    logits: torch.Tensor,
    legal: torch.Tensor,
    target: torch.Tensor,
    smoothing: float = 0.0,
    *,
    teacher: torch.Tensor | None = None,
    teacher_mix: float = 0.0,
) -> torch.Tensor:
    """Per-position cross-entropy over legal moves only.

    When a teacher is enabled, its move receives ``teacher_mix`` of the target mass.
    Label smoothing spreads ``smoothing`` of the target mass evenly over the legal moves
    (never over illegal ones, whose log-probability is -inf).
    """
    logp = F.log_softmax(masked_logits(logits.float(), legal), dim=1)
    nll = -logp.gather(1, target[:, None]).squeeze(1)
    if teacher_mix:
        if teacher is None:
            raise ValueError("sf_policy_mix requires teacher moves from label --policy")
        teacher_nll = -logp.gather(1, teacher[:, None]).squeeze(1)
        nll = torch.lerp(nll, teacher_nll, teacher_mix)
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
    teacher_mix: float = 0.0,
    moves_left: torch.Tensor | None = None,
    reply: torch.Tensor | None = None,
    moves_left_weight: float = 0.0,
    reply_weight: float = 0.0,
) -> Losses:
    """Weighted mean losses for a batch: policy CE + ``value_weight`` x value CE, plus the
    auxiliary heads' losses when their outputs are given. The value target is the game
    result, or ``batch["value_soft"]`` (B, 3 probabilities) when the batch carries one.

    ``batch["policy_weight"]`` (if present) scales each position's policy loss on top of
    ``weight``; the policy term is normalised by the combined weights, so it only shifts
    emphasis between positions. Moves-left is a Huber loss on plies / 20; reply is plain
    cross-entropy over all 4672 moves for positions that have a reply.
    """
    weight = batch["weight"]
    norm = weight.sum().clamp(min=1e-8)
    pw = weight * batch["policy_weight"] if "policy_weight" in batch else weight
    nll = policy_nll(
        policy_logits,
        batch["legal"],
        batch["move"],
        smoothing,
        teacher=batch.get("teacher_move"),
        teacher_mix=teacher_mix,
    )
    policy = (nll * pw).sum() / pw.sum().clamp(min=1e-8)
    if "value_soft" in batch:  # Stockfish-labelled positions: soft WDL target
        logv = F.log_softmax(value_logits.float(), dim=1)
        value = -(batch["value_soft"] * logv).sum(1)
    else:
        value = F.cross_entropy(
            value_logits.float(), value_target(batch["result"]), reduction="none"
        )
    value = (value * weight).sum() / norm
    total = policy + value_weight * value
    ml_loss = reply_loss = None
    if moves_left is not None and "remaining" in batch:
        target = batch["remaining"].float() / 20.0
        ml = F.huber_loss(moves_left.float(), target, reduction="none", delta=1.0)
        ml_loss = (ml * weight).sum() / norm
        total = total + moves_left_weight * ml_loss
    if reply is not None and "reply" in batch:
        has = batch["reply"] >= 0
        rw = weight * has
        ce = F.cross_entropy(reply.float(), batch["reply"].clamp(min=0), reduction="none")
        reply_loss = (ce * rw).sum() / rw.sum().clamp(min=1e-8)
        total = total + reply_weight * reply_loss
    top = masked_logits(policy_logits.detach().float(), batch["legal"]).argmax(1)
    correct = (top == batch["move"]).sum()
    return Losses(total, policy, value, correct, ml_loss, reply_loss)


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
