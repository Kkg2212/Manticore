"""Replay mixing: which shards are new, how batches are split, fine-tune length."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from manticore.paths import Paths
from manticore.prep.dataset import SampleOptions, ShardDataset
from manticore.prep.shards import SOURCE_IDS, ShardEntry, load_manifest, manifest_entries
from manticore.train.replay import finetune_steps, plan_from_payload, plan_replay, train_shards
from prep_helpers import prepared_project

WEIGHTS = {"elite": 0.2, "lichess_top": 0.2, "local_otb": 0.6, "lichess_dump": 0.0}
ROOT = Path("/shards")


def entry(source: str, month: str, index: int, positions: int, split: str = "train") -> ShardEntry:
    return ShardEntry(split, source, month, index, positions, positions // 50)


ENTRIES = [
    entry("elite", "2026-01", 0, 1000),
    entry("elite", "2026-02", 0, 3000),  # new
    entry("lichess_top", "2026-01", 0, 5000),
    entry("lichess_top", "2026-01", 1, 1000),  # new: added to an old month
    entry("local_otb", "2025-01", 0, 8000),
    entry("lichess_dump", "2026-01", 0, 9000),  # weight 0
    entry("elite", "2026-03", 0, 700, split="val"),
    entry("elite", "2026-04", 0, 700, split="test"),
]
SEEN = {
    "elite/2026-01/shard-00000.npz",
    "lichess_top/2026-01/shard-00000.npz",
    "local_otb/2025-01/shard-00000.npz",
    "lichess_dump/2026-01/shard-00000.npz",
}


def test_new_shards_are_the_unseen_train_shards() -> None:
    plan = plan_replay(ROOT, ENTRIES, SEEN, new_fraction=0.3, source_weights=WEIGHTS)
    assert plan.new_shards == (
        "elite/2026-02/shard-00000.npz",
        "lichess_top/2026-01/shard-00001.npz",
    )
    assert plan.new_positions == 4000 and plan.new_by_source == {"elite": 3000, "lichess_top": 1000}
    assert plan.old_positions == 1000 + 5000 + 8000 + 9000
    assert sum(plan.weights.values()) == pytest.approx(1.0)
    assert plan.new_share == pytest.approx(0.3)
    # new data is spread by positions, replayed data by source weight
    assert plan.weights["new/elite"] == pytest.approx(0.3 * 3000 / 4000)
    assert plan.weights["new/lichess_top"] == pytest.approx(0.3 * 1000 / 4000)
    assert plan.weights["old/elite"] == pytest.approx(0.7 * 0.2)
    assert plan.weights["old/local_otb"] == pytest.approx(0.7 * 0.6)
    assert "old/lichess_dump" not in plan.weights and "old/lichess_dump" not in plan.sources
    assert plan.sources["new/elite"].paths == (ROOT / "train/elite/2026-02/shard-00000.npz",)


def test_replay_weights_override_the_source_weights() -> None:
    plan = plan_replay(
        ROOT,
        ENTRIES,
        SEEN,
        new_fraction=0.5,
        source_weights=WEIGHTS,
        replay_weights={"elite": 1.0},
    )
    assert plan.weights["old/elite"] == pytest.approx(0.5)
    assert set(plan.weights) == {"new/elite", "new/lichess_top", "old/elite"}


def test_without_new_data_everything_is_replayed() -> None:
    every = set(train_shards(ENTRIES))
    plan = plan_replay(ROOT, ENTRIES, every, new_fraction=0.3, source_weights=WEIGHTS)
    assert plan.new_positions == 0 and plan.new_shards == ()
    assert plan.new_share == 0 and sum(plan.weights.values()) == pytest.approx(1.0)
    fresh = plan_replay(ROOT, ENTRIES, set(), new_fraction=0.3, source_weights=WEIGHTS)
    assert fresh.new_share == pytest.approx(1.0) and fresh.old_positions == 0


def test_a_disabled_source_never_counts_as_new() -> None:
    seen = SEEN - {"lichess_dump/2026-01/shard-00000.npz"}
    plan = plan_replay(ROOT, ENTRIES, seen, new_fraction=0.3, source_weights=WEIGHTS)
    assert plan.new_positions == 4000


def test_plan_survives_a_checkpoint_round_trip() -> None:
    plan = plan_replay(ROOT, ENTRIES, SEEN, new_fraction=0.3, source_weights=WEIGHTS)
    again = plan_from_payload(ROOT, ENTRIES, plan.to_payload())
    assert again.weights == plan.weights and again.new_shards == plan.new_shards
    assert {k: v.paths for k, v in again.sources.items()} == {
        k: v.paths for k, v in plan.sources.items()
    }


def test_finetune_length_follows_the_new_data() -> None:
    kwargs = {"new_fraction": 0.3, "batch_size": 512, "new_epochs": 2.0, "max_steps": 10_000}
    assert finetune_steps(200_000, **kwargs) == 2605  # ceil(2 * 200000 / (0.3 * 512))
    assert finetune_steps(50_000_000, **kwargs) == 10_000
    assert finetune_steps(0, **kwargs) == 10_000
    assert finetune_steps(10, **kwargs) == 1


@pytest.fixture(scope="module")
def prepped(tmp_path_factory: pytest.TempPathFactory) -> Paths:
    return prepared_project(tmp_path_factory.mktemp("replay"))


def test_batches_follow_the_new_fraction(prepped: Paths) -> None:
    entries = manifest_entries(load_manifest(prepped))
    seen = {rel for rel in train_shards(entries) if not rel.startswith("lichess_top/")}
    weights = {"lichess_top": 1.0, "local_otb": 1.0, "elite": 1.0}
    plan = plan_replay(prepped.shards, entries, seen, new_fraction=0.3, source_weights=weights)
    assert {name.split("/")[0] for name in plan.sources} == {"new", "old"}
    dataset = ShardDataset(
        plan.sources,
        plan.weights,
        batch_size=64,
        shuffle_buffer=256,
        options=SampleOptions(),
        seed=7,
    )
    sources = []
    for i, batch in enumerate(dataset):
        sources.append(batch["source"].numpy())
        if i == 80:
            break
    share = float(np.mean(np.concatenate(sources) == SOURCE_IDS["lichess_top"]))
    assert share == pytest.approx(0.3, abs=0.05)
