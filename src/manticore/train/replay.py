"""Mixing new and replayed data for continuous learning.

A fine-tune in the cycle draws ``new_fraction`` of every batch from train shards the parent
model has never learned from, and the rest from the shards it has, across every source.
Replaying old data is what keeps the network from forgetting.

The two groups become separate streams for :class:`manticore.prep.dataset.ShardDataset`,
named ``new/<source>`` and ``old/<source>``. The new share is spread over the new shards
in proportion to their positions, so every new position is drawn about equally often; the
replayed share follows the source weights, as in pretraining. Sources with a zero weight
are left out of both groups.

"Never learned from" means a shard not listed in the parent's data window (see
:func:`manticore.registry.seen_shards`). Splits are by month, so this covers games added to
old months and the val month that becomes training data once a new month begins.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from manticore.prep.dataset import SourceShards, group_shards
from manticore.prep.shards import ShardEntry

NEW, OLD = "new", "old"


@dataclass(frozen=True)
class ReplayPlan:
    """Streams and their sampling weights for one fine-tune."""

    sources: dict[str, SourceShards]
    weights: dict[str, float]
    new_shards: tuple[str, ...]
    new_fraction: float
    new_positions: int = 0
    old_positions: int = 0
    new_by_source: dict[str, int] = field(default_factory=dict)

    @property
    def new_share(self) -> float:
        """Share of each batch actually drawn from new data."""
        return sum(w for name, w in self.weights.items() if name.startswith(NEW + "/"))

    def to_payload(self) -> dict[str, Any]:
        """What a checkpoint needs to rebuild this plan on resume."""
        return {
            "new_shards": list(self.new_shards),
            "new_fraction": self.new_fraction,
            "weights": dict(self.weights),
        }


def train_shards(entries: Sequence[ShardEntry]) -> list[str]:
    """``source/month/shard-NNNNN.npz`` of every non-empty train shard."""
    return sorted(e.rel for e in entries if e.split == "train" and e.positions)


def _prefixed(groups: Mapping[str, SourceShards], prefix: str) -> dict[str, SourceShards]:
    return {
        f"{prefix}/{name}": SourceShards(f"{prefix}/{name}", s.paths, s.sizes)
        for name, s in groups.items()
    }


def _normalised(weights: Mapping[str, float], total: float) -> dict[str, float]:
    norm = sum(weights.values())
    if norm <= 0 or total <= 0:
        return {}
    return {k: total * w / norm for k, w in weights.items() if w > 0}


def plan_replay(
    root: Path,
    entries: Sequence[ShardEntry],
    seen: Collection[str],
    *,
    new_fraction: float,
    source_weights: Mapping[str, float],
    replay_weights: Mapping[str, float] | None = None,
) -> ReplayPlan:
    """Split the train shards under ``root`` into new (not in ``seen``) and old streams.

    With no new data every batch is replayed; with nothing old (a parent that saw no train
    shard at all) every batch is new.
    """
    seen = set(seen)
    train = [e for e in entries if e.split == "train" and e.positions]
    enabled = {s for s, w in source_weights.items() if w > 0}
    new = [e for e in train if e.rel not in seen and e.source in enabled]
    old = [e for e in train if e.rel in seen]
    new_groups = _prefixed(group_shards(root, new, "train"), NEW)
    old_groups = _prefixed(group_shards(root, old, "train"), OLD)

    replay = dict(replay_weights or source_weights)
    old_raw = {
        name: replay.get(name.split("/", 1)[1], 0.0)
        for name, s in old_groups.items()
        if s.positions
    }
    old_raw = {k: v for k, v in old_raw.items() if v > 0}
    new_raw = {name: float(s.positions) for name, s in new_groups.items() if s.positions}
    new_share = new_fraction if new_raw and old_raw else (1.0 if new_raw else 0.0)
    weights = {**_normalised(new_raw, new_share), **_normalised(old_raw, 1.0 - new_share)}
    if not weights:
        raise ValueError("no train shards with a positive weight to fine-tune on")
    sources = {**new_groups, **old_groups}
    sources = {k: v for k, v in sources.items() if k in weights}
    new_by_source: dict[str, int] = {}
    for e in new:
        new_by_source[e.source] = new_by_source.get(e.source, 0) + e.positions
    return ReplayPlan(
        sources=sources,
        weights=weights,
        new_shards=tuple(sorted(e.rel for e in new)),
        new_fraction=new_fraction,
        new_positions=sum(e.positions for e in new),
        old_positions=sum(e.positions for e in old),
        new_by_source=dict(sorted(new_by_source.items())),
    )


def plan_from_payload(
    root: Path, entries: Sequence[ShardEntry], saved: Mapping[str, Any]
) -> ReplayPlan:
    """Rebuild a checkpoint's plan: its new shards stay new, every other train shard is old,
    and the saved weights are reused (streams that no longer exist simply drop out)."""
    new_set = set(saved["new_shards"])
    train = [e for e in entries if e.split == "train" and e.positions]
    groups = {
        **_prefixed(group_shards(root, [e for e in train if e.rel in new_set], "train"), NEW),
        **_prefixed(group_shards(root, [e for e in train if e.rel not in new_set], "train"), OLD),
    }
    weights = {k: float(w) for k, w in saved["weights"].items() if k in groups}
    if not weights:
        raise ValueError("none of the checkpoint's replay streams exist any more")
    return ReplayPlan(
        sources={k: groups[k] for k in weights},
        weights=weights,
        new_shards=tuple(sorted(new_set)),
        new_fraction=float(saved["new_fraction"]),
        new_positions=sum(e.positions for e in train if e.rel in new_set),
        old_positions=sum(e.positions for e in train if e.rel not in new_set),
    )


def finetune_steps(
    new_positions: int, *, new_fraction: float, batch_size: int, new_epochs: float, max_steps: int
) -> int:
    """Steps for a cycle fine-tune: enough to see every new position ``new_epochs`` times at
    ``new_fraction`` of each batch, capped at ``max_steps``. Without new data (a forced
    cycle) it is ``max_steps``."""
    if new_positions <= 0 or new_fraction <= 0:
        return max_steps
    wanted = math.ceil(new_epochs * new_positions / (new_fraction * batch_size))
    return max(1, min(max_steps, wanted))
