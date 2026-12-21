"""Stockfish value labels: sampling plan, chunk files, soft value targets and the loss."""

from __future__ import annotations

from pathlib import Path

import chess
import numpy as np
import pytest
import torch

from manticore.prep import sflabel
from manticore.prep.dataset import SampleOptions
from manticore.prep.encode import RECORD_DTYPE, encode_game
from manticore.prep.moves import index_to_move, legal_indices
from manticore.prep.shards import ShardEntry
from manticore.train.metrics import compute_losses, policy_nll
from manticore.train.sfdata import (
    LabelDataset,
    holdout_batches,
    label_batch,
    load_label_chunk,
    split_chunks,
)


def _entry(source: str, month: str, positions: int, split: str = "train") -> ShardEntry:
    return ShardEntry(split, source, month, 0, positions, positions // 50, {})


def test_plan_quotas_follow_weights_caps_and_skip_other_splits() -> None:
    entries = [
        _entry("a", "2020-01", 100_000),
        _entry("a", "2020-02", 300_000),
        _entry("b", "2020-01", 10_000),
        _entry("a", "2020-03", 50_000, split="val"),
    ]
    quotas = sflabel.plan_quotas(entries, {"a": 0.5, "b": 0.5}, 20_000, seed=1, max_share=0.25)
    by_source: dict[str, int] = {}
    for q in quotas:
        assert q.entry.split == "train"
        assert 0 < q.count <= q.entry.positions
        by_source[q.entry.source] = by_source.get(q.entry.source, 0) + q.count
    assert by_source["a"] == 10_000
    assert by_source["b"] == 2_500  # capped at 25% of the source
    again = sflabel.plan_quotas(entries, {"a": 0.5, "b": 0.5}, 20_000, seed=1, max_share=0.25)
    assert again == quotas


def test_plan_chunks_groups_consecutive_quotas() -> None:
    quotas = [sflabel.ShardQuota(_entry("a", f"2020-{m:02d}", 1000), 60) for m in range(1, 11)]
    chunks = sflabel.plan_chunks(quotas, size=100)
    assert [sum(q.count for q in c) for c in chunks] == [120, 120, 120, 120, 120]
    assert [q for c in chunks for q in c] == quotas


def test_pick_positions_skips_opening_plies() -> None:
    starts = np.repeat([0, 10], 10)
    idx = sflabel.pick_positions(np.zeros(20, RECORD_DTYPE), starts, 50, seed=3, skip_plies=6)
    assert list(idx) == [6, 7, 8, 9, 16, 17, 18, 19]


def _records(n: int) -> np.ndarray:
    board, moves = chess.Board(), []
    for uci in ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6"]:
        moves.append(chess.Move.from_uci(uci))
        board.push(moves[-1])
    game = encode_game(moves, "1-0", ratings=(2500, 2400), source=1)
    return np.resize(game, n)


def _write_chunk(path: Path, n: int) -> None:
    recs = _records(n)
    wdl = np.tile(np.array([[600, 300, 100]], np.uint16), (n, 1))
    data = {name: recs[name] for name in RECORD_DTYPE.names}
    data.update(
        history=np.zeros((n, sflabel.HISTORY), RECORD_DTYPE),
        context=np.zeros((n, 3), np.int64),
        wdl=wdl,
        cp=np.full(n, 50, np.int16),
    )
    np.savez_compressed(path, **data)


def test_label_batch_mixes_stockfish_and_result(tmp_path: Path) -> None:
    _write_chunk(tmp_path / "chunk-00000.npz", 8)
    chunk = load_label_chunk(tmp_path / "chunk-00000.npz")
    np.testing.assert_allclose(chunk.wdl.sum(1), 1.0)
    batch = label_batch(chunk, np.arange(8), SampleOptions(), mix=0.75)
    assert batch["value_soft"].shape == (8, 3)
    for row, result in zip(batch["value_soft"], batch["result"], strict=True):
        played = torch.zeros(3)
        played[2 - int(result)] = 1.0
        torch.testing.assert_close(row, 0.75 * torch.tensor([0.6, 0.3, 0.1]) + 0.25 * played)
    hold = next(holdout_batches(chunk, 8, SampleOptions()))
    torch.testing.assert_close(hold["value_soft"][0], torch.tensor([0.6, 0.3, 0.1]))


def test_label_dataset_yields_full_batches_with_history(tmp_path: Path) -> None:
    for k in range(3):
        _write_chunk(tmp_path / f"chunk-{k:05d}.npz", 40)
    train, held = split_chunks(tmp_path, 1)
    assert [p.name for p in held] == ["chunk-00002.npz"]
    options = SampleOptions(history_plies=2)
    data = LabelDataset(train, batch_size=16, options=options, mix=0.8, seed=0)
    batches = [b for _, b in zip(range(6), iter(data), strict=False)]
    assert len(batches) == 6  # endless: wraps to a new epoch
    assert all(b["planes"].shape[0] == 16 and "value_soft" in b for b in batches)
    with pytest.raises(FileNotFoundError):
        split_chunks(tmp_path, 3)


def test_soft_value_loss_matches_hard_loss_for_one_hot_targets() -> None:
    torch.manual_seed(0)
    n = 6
    batch = {
        "weight": torch.ones(n),
        "legal": torch.ones(n, 4672, dtype=torch.bool),
        "move": torch.zeros(n, dtype=torch.long),
        "result": torch.tensor([0, 1, 2, 2, 1, 0]),
    }
    policy, value = torch.randn(n, 4672), torch.randn(n, 3)
    hard = compute_losses(policy, value, batch, value_weight=0.5, smoothing=0.0)
    soft_batch = dict(batch, value_soft=torch.eye(3)[2 - batch["result"]])
    soft = compute_losses(policy, value, soft_batch, value_weight=0.5, smoothing=0.0)
    torch.testing.assert_close(hard.value, soft.value)


@pytest.mark.skipif(
    not sflabel.DEFAULT_STOCKFISH.is_file(), reason="native Stockfish not installed"
)
def test_stockfish_scores_from_the_side_to_move() -> None:
    sflabel._init_worker(str(sflabel.find_stockfish()), 2000, 16)
    try:
        # white is a queen up; then the same position with black to move after a pass
        fens = ["4k3/8/8/8/8/8/8/3QK3 w - - 0 1", "4k3/8/8/8/8/8/8/3QK3 b - - 0 1"]
        _, wdl, cp, moves = sflabel.score_move_fens((0, fens))
    finally:
        assert sflabel._engine is not None
        sflabel._engine.quit()
    for fen, move in zip(fens, moves, strict=True):
        board = chess.Board(fen)
        assert board.is_legal(index_to_move(board, int(move)))
    assert wdl[0, 0] > 900 and cp[0] > 500
    assert wdl[1, 2] > 900 and cp[1] < -500


def test_teacher_move_loss_mixes_only_legal_targets(tmp_path: Path) -> None:
    from manticore.prep.encode import record_to_board

    path = tmp_path / "chunk-00000.npz"
    _write_chunk(path, 8)
    records = _records(8)
    labels = [next(m for m in legal_indices(record_to_board(r)) if m != r["move"]) for r in records]
    with np.load(path) as data:
        contents = dict(data)
    np.savez(path, **contents, teacher_move=np.array(labels, np.int16))
    batch = label_batch(load_label_chunk(path), np.arange(8), SampleOptions(), mix=1.0)
    moves = batch["teacher_move"]
    assert batch["legal"].gather(1, moves[:, None]).all()
    policy = torch.randn(8, 4672)
    human = policy_nll(policy, batch["legal"], batch["move"], smoothing=0.02)
    engine = policy_nll(policy, batch["legal"], moves, smoothing=0.02)
    both = compute_losses(
        policy, torch.zeros(8, 3), batch, value_weight=1.0, smoothing=0.02, teacher_mix=0.9
    )
    torch.testing.assert_close(both.policy, (0.1 * human + 0.9 * engine).mean())
    del batch["teacher_move"]
    with pytest.raises(ValueError, match="label --policy"):
        compute_losses(policy, torch.zeros(8, 3), batch, value_weight=1, smoothing=0, teacher_mix=1)


def test_small_chunks_fill_a_batch_across_epochs(tmp_path: Path) -> None:
    paths = [tmp_path / f"chunk-{i:05d}.npz" for i in range(2)]
    for path in paths:
        _write_chunk(path, 3)
    dataset = LabelDataset(paths, batch_size=8, options=SampleOptions(), mix=0.8, seed=17)
    batch = next(iter(dataset))
    assert batch["planes"].shape[0] == len(batch["move"]) == len(batch["value_soft"]) == 8
