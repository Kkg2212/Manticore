"""Streaming dataset: batch shapes and dtypes, determinism, weighting, history, cursors."""

from __future__ import annotations

import itertools
import shutil
from pathlib import Path

import chess
import numpy as np
import pytest
import torch

from conftest import PLAYERS_YAML, TESTS
from manticore.ingest.game import parse_movetext, split_pgn
from manticore.paths import Paths
from manticore.prep.dataset import (
    SampleOptions,
    ShardDataset,
    SourceShards,
    _Stream,
    cursor_to_shard,
    fixed_sample,
    group_shards,
    history_for,
    sample_weights,
    shard_order,
)
from manticore.prep.encode import RECORD_DTYPE, encode_game, history_window, num_planes
from manticore.prep.moves import POLICY_SIZE
from manticore.prep.shards import SOURCE_IDS, load_manifest, manifest_entries
from prep_helpers import GAMES, build_corpus, prep_corpus


@pytest.fixture(scope="module")
def prepped(tmp_path_factory: pytest.TempPathFactory) -> Paths:
    root = tmp_path_factory.mktemp("prepped")
    (root / "config").mkdir()
    shutil.copy(TESTS.parent / "config" / "default.yaml", root / "config" / "default.yaml")
    (root / "config" / "players.yaml").write_text(PLAYERS_YAML, encoding="utf-8")
    paths = Paths(root)
    build_corpus(paths)
    prep_corpus(paths)
    return paths


def train_sources(paths: Paths) -> dict[str, SourceShards]:
    return group_shards(paths.shards, manifest_entries(load_manifest(paths)), "train")


def make_dataset(paths: Paths, **kwargs) -> ShardDataset:
    defaults = dict(
        weights={"lichess_top": 0.7, "elite": 0.3},
        batch_size=32,
        shuffle_buffer=200,
        options=SampleOptions(),
        seed=7,
    )
    defaults.update(kwargs)
    weights = defaults.pop("weights")
    return ShardDataset(train_sources(paths), weights, **defaults)


def take(dataset: ShardDataset, n: int) -> list[dict[str, torch.Tensor]]:
    return list(itertools.islice(iter(dataset), n))


def test_batches_have_the_documented_shapes_and_dtypes(prepped: Paths) -> None:
    batch = take(make_dataset(prepped), 1)[0]
    assert batch["planes"].shape == (32, num_planes(0), 8, 8)
    assert batch["planes"].dtype == torch.float32
    assert batch["legal"].shape == (32, POLICY_SIZE) and batch["legal"].dtype == torch.bool
    for key in ("move", "result", "player", "rating", "source"):
        assert batch[key].shape == (32,) and batch[key].dtype == torch.int64
    assert batch["weight"].dtype == torch.float32
    assert batch["legal"][torch.arange(32), batch["move"]].all()
    assert set(batch["result"].tolist()) <= {0, 1, 2}
    assert batch["legal"].sum(1).min() >= 1


def test_same_cursor_and_segment_give_the_same_batches(prepped: Paths) -> None:
    a = take(make_dataset(prepped, cursor={"lichess_top": 300}, segment=5), 3)
    b = take(make_dataset(prepped, cursor={"lichess_top": 300}, segment=5), 3)
    c = take(make_dataset(prepped, cursor={"lichess_top": 300}, segment=6), 3)
    for x, y in zip(a, b, strict=True):
        assert all(torch.equal(x[k], y[k]) for k in x)
    assert not all(torch.equal(x["move"], z["move"]) for x, z in zip(a, c, strict=True))


def test_sources_are_sampled_by_weight(prepped: Paths) -> None:
    only_top = take(make_dataset(prepped, weights={"lichess_top": 1.0, "elite": 0.0}), 4)
    ids = torch.cat([b["source"] for b in only_top])
    assert set(ids.tolist()) == {SOURCE_IDS["lichess_top"]}
    mixed = take(make_dataset(prepped, batch_size=64, shuffle_buffer=64), 20)
    ids = torch.cat([b["source"] for b in mixed])
    elite_share = (ids == SOURCE_IDS["elite"]).float().mean().item()
    assert 0.2 < elite_share < 0.4


def test_player_dropout_only_zeroes_player_ids(prepped: Paths) -> None:
    keep = take(make_dataset(prepped, weights={"elite": 1.0}), 4)
    drop = take(
        make_dataset(prepped, weights={"elite": 1.0}, options=SampleOptions(player_dropout=1.0)),
        4,
    )
    assert torch.cat([b["player"] for b in keep]).max() > 0
    assert torch.cat([b["player"] for b in drop]).max() == 0


def test_history_for_matches_history_window() -> None:
    headers, movetext = split_pgn(GAMES[3])
    moves = parse_movetext(movetext).moves
    records = encode_game(moves, headers["Result"])
    starts = np.zeros(len(records), dtype=np.int64)
    for depth in (1, 3, 7):
        expected = history_window(records, depth)
        got = history_for(records, starts, np.arange(len(records)), depth)
        assert np.array_equal(got, expected)


def test_history_stops_at_game_boundaries() -> None:
    a = encode_game([chess.Move.from_uci(m) for m in ("e2e4", "e7e5", "g1f3")], "1-0")
    b = encode_game([chess.Move.from_uci(m) for m in ("d2d4", "d7d5")], "0-1")
    records = np.concatenate([a, b])
    starts = np.array([0, 0, 0, 3, 3])
    hist = history_for(records, starts, np.array([3, 4]), 2)
    assert (hist[0] == np.zeros((), RECORD_DTYPE)).all()
    assert hist[1, 0] == records[3] and hist[1, 1] == np.zeros((), RECORD_DTYPE)


def test_history_planes_reach_the_batch(prepped: Paths) -> None:
    batch = take(make_dataset(prepped, options=SampleOptions(history_plies=2)), 1)[0]
    assert batch["planes"].shape[1] == num_planes(2)


def test_skip_plies_drops_opening_positions(prepped: Paths) -> None:
    # every corpus game starts from the standard position, so ply == index within the game
    options = SampleOptions(skip_plies=10)
    source = train_sources(prepped)["lichess_top"]
    stream = _Stream(source, 7, 0, 1, np.random.default_rng(0), options)
    records, _, _ = stream.take(source.positions)
    assert records["ply"].min() >= 10
    sample = fixed_sample(train_sources(prepped), 200, 1, options)
    assert sample.records["ply"].min() >= 10


def test_min_rating_keeps_only_stronger_movers(prepped: Paths) -> None:
    source = train_sources(prepped)["lichess_top"]
    everything = _Stream(source, 7, 0, 1, np.random.default_rng(0), SampleOptions())
    ratings = everything.take(source.positions)[0]["rating"]
    known = np.unique(ratings[ratings > 0])
    assert len(known) > 1, "corpus needs movers of several ratings"
    cut = int(known[len(known) // 2]) * 100
    options = SampleOptions(min_rating=cut)
    stream = _Stream(source, 7, 0, 1, np.random.default_rng(0), options)
    kept = stream.take(source.positions)[0]["rating"]
    assert ((kept == 0) | (kept >= cut // 100)).all()
    sample = fixed_sample(train_sources(prepped), 200, 1, options)
    assert (sample.records["rating"] < cut // 100).any()  # fixed samples are not filtered


def test_decided_positions_get_the_configured_weight() -> None:
    records = np.zeros(2, dtype=RECORD_DTYPE)
    records["pieces"][0, :2] = [5, 11]  # rook vs rook
    records["pieces"][1, :3] = [5, 5, 11]  # two rooks vs one
    options = SampleOptions(decided_weight=0.25, decided_material=5)
    assert sample_weights(records, options).tolist() == [1.0, 0.25]
    assert sample_weights(records, SampleOptions()).tolist() == [1.0, 1.0]


def test_shard_order_covers_every_shard_each_epoch() -> None:
    source = SourceShards("x", tuple(Path(f"s{i}") for i in range(4)), (10, 20, 30, 40))
    order = shard_order(source, 3, 0, 12)
    for epoch in range(3):
        assert sorted(order[epoch * 4 : epoch * 4 + 4]) == [0, 1, 2, 3]
    assert order[:4] != order[4:8] or order[4:8] != order[8:12]


def test_cursor_maps_positions_to_the_shard_being_read() -> None:
    source = SourceShards("x", tuple(Path(f"s{i}") for i in range(4)), (10, 20, 30, 40))
    first = shard_order(source, 3, 0, 4)
    sizes = [source.sizes[i] for i in first]
    assert cursor_to_shard(source, 3, 0) == 0
    assert cursor_to_shard(source, 3, sizes[0] - 1) == 0
    assert cursor_to_shard(source, 3, sizes[0]) == 1
    assert cursor_to_shard(source, 3, sum(sizes[:3])) == 3
    assert cursor_to_shard(source, 3, 100) == 4
    # every shard holds at least 10 positions, so position 5 of epoch 1 is in its first shard
    assert cursor_to_shard(source, 3, 100 + 5) == 4


def test_fixed_sample_is_deterministic_with_correct_legal_moves(prepped: Paths) -> None:
    sources = group_shards(prepped.shards, manifest_entries(load_manifest(prepped)), "val")
    a = fixed_sample(sources, 150, 9, SampleOptions())
    b = fixed_sample(sources, 150, 9, SampleOptions())
    assert np.array_equal(a.records, b.records)
    batches = list(a.batches(64, SampleOptions()))
    assert sum(len(x["move"]) for x in batches) == len(a)
    for batch in batches:
        assert batch["legal"][torch.arange(len(batch["move"])), batch["move"]].all()
