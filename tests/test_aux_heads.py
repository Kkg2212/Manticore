"""Step-2 network extras: game-context targets, auxiliary heads, rating-diff value input,
result-weighted policy loss, and compatibility with older checkpoints."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import chess
import numpy as np
import pytest
import torch

from conftest import save_tiny_model
from manticore.config import ConfigError, load_config
from manticore.engine.evaluator import Evaluator, fold_batch_norm
from manticore.model.checkpoint import load_model
from manticore.model.net import Manticore, NetShape
from manticore.paths import Paths
from manticore.prep.dataset import (
    RATING_DIFF_CLIP,
    RATING_DIFF_EVEN,
    RATING_DIFF_UNKNOWN,
    SampleOptions,
    ShardDataset,
    fixed_sample,
    game_bounds,
    game_context,
    group_shards,
    make_batch,
)
from manticore.prep.encode import encode_board, encode_game
from manticore.prep.shards import load_manifest, manifest_entries
from manticore.train.metrics import compute_losses
from manticore.train.train import Trainer
from prep_helpers import prepared_project
from test_train import TINY

FULL = dict(value_rating_diff=True, moves_left_head=True, reply_head=True)


@pytest.fixture(scope="module")
def prepped(tmp_path_factory: pytest.TempPathFactory) -> Paths:
    return prepared_project(tmp_path_factory.mktemp("aux"))


def _two_games() -> tuple[np.ndarray, np.ndarray]:
    a = [chess.Move.from_uci(m) for m in ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"]]
    b = [chess.Move.from_uci(m) for m in ["d2d4", "d7d5", "c2c4"]]
    ra = encode_game(a, "1-0", ratings=(2700, 2500))
    rb = encode_game(b, "0-1", ratings=(None, 2400))
    return np.concatenate([ra, rb]), np.array([0, len(ra), len(ra) + len(rb)])


def test_game_context_targets() -> None:
    records, offsets = _two_games()
    starts, ends = game_bounds(offsets)
    ctx = game_context(records, starts, ends, np.arange(len(records)))
    assert ctx[:, 0].tolist() == [5, 4, 3, 2, 1, 3, 2, 1]
    # the reply is the next record's move, -1 on each game's last move
    assert ctx[:4, 1].tolist() == records["move"][1:5].tolist()
    assert ctx[4, 1] == -1 and ctx[7, 1] == -1
    assert ctx[5, 1] == records["move"][6]
    # 2700 vs 2500: +2 buckets for White, -2 for Black; unknown rating -> 0
    assert ctx[0, 2] == RATING_DIFF_EVEN + 2 and ctx[1, 2] == RATING_DIFF_EVEN - 2
    assert ctx[4, 2] == RATING_DIFF_EVEN + 2  # last move: opponent from the previous record
    assert (ctx[5:, 2] == RATING_DIFF_UNKNOWN).all()


def test_rating_diff_is_clipped() -> None:
    moves = [chess.Move.from_uci(m) for m in ["e2e4", "e7e5"]]
    records = encode_game(moves, "1-0", ratings=(3000, 1000))
    starts, ends = game_bounds(np.array([0, 2]))
    ctx = game_context(records, starts, ends, np.arange(2))
    assert ctx[:, 2].tolist() == [RATING_DIFF_EVEN + RATING_DIFF_CLIP, 1]


def test_batches_carry_the_context(prepped: Paths) -> None:
    sources = group_shards(prepped.shards, manifest_entries(load_manifest(prepped)), "train")
    options = SampleOptions(rating_diff_dropout=0.5, policy_result_weights=(0.5, 1.0, 2.0))
    batch = next(
        iter(
            ShardDataset(
                sources,
                {"lichess_top": 1.0},
                batch_size=64,
                shuffle_buffer=64,
                options=options,
                seed=3,
            )
        )
    )
    assert (batch["remaining"] >= 1).all()
    assert ((batch["reply"] >= -1) & (batch["reply"] < 4672)).all()
    assert (batch["rating_diff"] == RATING_DIFF_UNKNOWN).any()
    expected = torch.tensor([0.5, 1.0, 2.0])[batch["result"]]
    assert torch.equal(batch["policy_weight"], expected)
    sample = fixed_sample(sources, 40, 1, SampleOptions())
    val = next(sample.batches(16, SampleOptions()))
    assert (val["remaining"] >= 1).all() and torch.equal(val["policy_weight"], torch.ones(16))


def test_make_batch_without_context_has_neutral_targets() -> None:
    records, _ = _two_games()
    batch = make_batch(records, None, SampleOptions())
    assert (batch["reply"] == -1).all() and (batch["rating_diff"] == RATING_DIFF_UNKNOWN).all()


def test_heads_shapes_and_rating_diff_changes_only_the_value() -> None:
    torch.manual_seed(0)
    model = Manticore(NetShape(blocks=1, filters=16, **FULL)).eval()
    torch.nn.init.normal_(model.diff_embed.weight)
    x = torch.from_numpy(np.stack([encode_board(chess.Board())] * 2))
    out = model.forward_all(x)
    assert out["policy"].shape == (2, 4672) and out["value"].shape == (2, 3)
    assert out["moves_left"].shape == (2,) and out["reply"].shape == (2, 4672)
    p, v = model(x)
    assert torch.equal(p, out["policy"]) and torch.equal(v, out["value"])
    even = torch.full((2,), RATING_DIFF_EVEN)
    assert torch.equal(model(x, rating_diff=even)[1], v)  # even is the default
    ahead = torch.full((2,), RATING_DIFF_EVEN + 4)
    p2, v2 = model(x, rating_diff=ahead)
    assert torch.equal(p2, p) and not torch.allclose(v2, v)
    # a fresh network's rating embedding starts at zero: no effect until trained
    fresh = Manticore(NetShape(blocks=1, filters=16, **FULL)).eval()
    assert torch.equal(fresh(x, rating_diff=ahead)[1], fresh(x)[1])


def test_old_checkpoints_load_and_new_ones_round_trip(tmp_path: Path) -> None:
    old = save_tiny_model(tmp_path / "old.pt")
    payload = torch.load(old, weights_only=True)
    for key in FULL:
        payload["shape"].pop(key)
    torch.save(payload, old)
    model, _ = load_model(old, torch.device("cpu"))
    assert not model.shape.reply_head and model.diff_embed is None
    new = save_tiny_model(tmp_path / "new.pt", **FULL)
    model, _ = load_model(new, torch.device("cpu"))
    assert model.shape.moves_left_head and model.shape.reply_head


def test_engine_side_matches_the_network(tmp_path: Path) -> None:
    model, _ = load_model(save_tiny_model(tmp_path / "m.pt", **FULL), torch.device("cpu"))
    torch.nn.init.normal_(model.diff_embed.weight)
    x = torch.from_numpy(np.stack([encode_board(chess.Board())]))
    with torch.no_grad():
        p, v = model(x)
        fp, fv = fold_batch_norm(model)(x)
    assert torch.allclose(p, fp, atol=1e-4) and torch.allclose(v, fv, atol=1e-4)
    evaluator = Evaluator(model, "cpu", batch_size=4)
    e = evaluator.evaluate([chess.Board()], [0])[0]
    assert np.allclose(e.wdl, torch.softmax(v, 1)[0].numpy(), atol=1e-4)


def test_compute_losses_with_aux_and_policy_weights() -> None:
    torch.manual_seed(0)
    n = 6
    legal = torch.zeros(n, 4672, dtype=torch.bool)
    legal[:, :20] = True
    batch = {
        "legal": legal,
        "move": torch.arange(n),
        "result": torch.tensor([0, 1, 2, 2, 1, 0]),
        "weight": torch.ones(n),
        "remaining": torch.tensor([40, 30, 20, 10, 5, 1]),
        "reply": torch.tensor([3, 4, 5, -1, 6, -1]),
        "policy_weight": torch.ones(n),
    }
    policy, value = torch.randn(n, 4672), torch.randn(n, 3)
    ml, reply = torch.randn(n), torch.randn(n, 4672)
    base = compute_losses(policy, value, batch, value_weight=0.5, smoothing=0.0)
    assert base.moves_left is None and base.reply is None
    full = compute_losses(
        policy,
        value,
        batch,
        value_weight=0.5,
        smoothing=0.0,
        moves_left=ml,
        reply=reply,
        moves_left_weight=0.1,
        reply_weight=0.25,
    )
    assert full.total.item() == pytest.approx(
        base.total.item() + 0.1 * full.moves_left.item() + 0.25 * full.reply.item(), rel=1e-5
    )
    has = batch["reply"] >= 0
    ce = torch.nn.functional.cross_entropy(reply[has], batch["reply"][has])
    assert full.reply.item() == pytest.approx(ce.item(), rel=1e-5)
    # only wins count: the policy loss becomes the mean over the won positions
    wins = dict(batch, policy_weight=(batch["result"] == 2).float())
    only = compute_losses(policy, value, wins, value_weight=0.5, smoothing=0.0)
    nll = -torch.log_softmax(policy.masked_fill(~legal, -math.inf), 1)
    expect = nll[[2, 3], [2, 3]].mean()
    assert only.policy.item() == pytest.approx(expect.item(), rel=1e-5)
    assert only.value.item() == pytest.approx(base.value.item())


def test_trainer_learns_with_every_head(prepped: Paths) -> None:
    overrides = TINY + [
        "train.warmup_steps=0",
        "model.value_rating_diff=true",
        "model.moves_left_head=true",
        "model.reply_head=true",
        "train.policy_result_weights=[0.5, 1.0, 1.5]",
    ]
    cfg = load_config(paths=prepped, overrides=overrides)
    torch.manual_seed(0)
    model = Manticore(NetShape.from_config(cfg.model, 0))
    trainer = Trainer(model, cfg, torch.device("cpu"), lr=3e-3, total_steps=1000)
    sources = group_shards(prepped.shards, manifest_entries(load_manifest(prepped)), "train")
    batch = next(
        iter(
            ShardDataset(
                sources,
                {"lichess_top": 1.0},
                batch_size=32,
                shuffle_buffer=32,
                options=SampleOptions(),
                seed=1,
            )
        )
    )
    first = trainer.step(batch)["loss"].item()
    for _ in range(15):
        last = trainer.step(batch)["loss"].item()
    assert math.isfinite(first) and last < first - 0.5
    assert model.diff_embed.weight.abs().sum() > 0  # the value head used the rating gap


def test_policy_result_weights_are_validated(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(overrides=["train.policy_result_weights=[1.0, 1.0]"])
    with pytest.raises(ConfigError):
        load_config(overrides=["train.policy_result_weights=[0, 0, 0]"])
    assert dataclasses.asdict(load_config().train)["policy_result_weights"] == [1.0, 1.0, 1.0]
