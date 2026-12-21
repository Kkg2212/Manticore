"""ONNX export: parity with PyTorch, dynamic batch size, optional inputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

from conftest import save_tiny_model
from manticore.model.checkpoint import load_model
from manticore.model.export import (
    check_parity,
    export_model,
    export_onnx,
    onnx_outputs,
    parity_inputs,
    random_positions,
    torch_outputs,
)
from manticore.model.net import Manticore, NetShape
from prep_helpers import prepared_project


def trained_looking(shape: NetShape, seed: int = 0) -> Manticore:
    """A random network with non-trivial batch-norm statistics, like a trained one."""
    torch.manual_seed(seed)
    model = Manticore(shape)
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.running_mean.uniform_(-0.5, 0.5)
            module.running_var.uniform_(0.5, 2.0)
    return model.eval()


@pytest.mark.parametrize(
    "shape",
    [
        NetShape(blocks=2, filters=16),
        NetShape(blocks=1, filters=16, rating_conditioning=True),
        NetShape(blocks=1, filters=8, se=False, history_plies=2),
    ],
    ids=["plain", "rating", "history"],
)
def test_onnx_matches_pytorch(shape: NetShape, tmp_path: Path) -> None:
    model = trained_looking(shape)
    path = export_onnx(model, tmp_path / "net.onnx")
    inputs = parity_inputs(model, 256, seed=5)
    assert inputs.source == "random play" and inputs.planes.shape[0] == 256
    result = check_parity(model, path, inputs)
    assert result.ok and result.max_abs_diff < 1e-3, result.describe()
    names = [i.name for i in ort.InferenceSession(str(path)).get_inputs()]
    assert names == ["planes", "player"] + (["rating"] if shape.rating_conditioning else [])


def test_batch_size_is_dynamic(tmp_path: Path) -> None:
    model = trained_looking(NetShape(blocks=1, filters=16))
    path = export_onnx(model, tmp_path / "net.onnx")
    for n in (1, 7):
        inputs = parity_inputs(model, n, seed=n)
        policy, value = onnx_outputs(path, inputs)
        assert policy.shape == (n, 4672) and value.shape == (n, 3)
        ref_policy, ref_value = torch_outputs(model, inputs)
        assert np.abs(policy - ref_policy).max() < 1e-3
        assert np.abs(value - ref_value).max() < 1e-3


def test_a_broken_export_fails_the_parity_check(tmp_path: Path) -> None:
    model = trained_looking(NetShape(blocks=1, filters=16))
    other = trained_looking(NetShape(blocks=1, filters=16), seed=1)
    path = export_onnx(other, tmp_path / "other.onnx")
    result = check_parity(model, path, parity_inputs(model, 32))
    assert not result.ok and "FAILED" in result.describe()


def test_export_model_writes_next_to_the_checkpoint(tmp_path: Path) -> None:
    ckpt = save_tiny_model(tmp_path / "run" / "best.pt")
    result = export_model(ckpt, positions=64)
    assert result.path == tmp_path / "run" / "best.onnx" and result.path.is_file()
    assert result.ok and result.positions == 64


def test_parity_uses_real_test_positions_when_there_are_shards(tmp_path: Path) -> None:
    paths = prepared_project(tmp_path / "project")
    model, _ = load_model(save_tiny_model(tmp_path / "m.pt"))
    inputs = parity_inputs(model, 40, paths=paths)
    assert inputs.source == "test shards" and len(inputs.planes) == 40
    assert inputs.player.max() < model.shape.num_players


def test_random_positions_are_unfinished_and_reproducible() -> None:
    boards = random_positions(20, seed=3)
    assert len(boards) == 20 and not any(b.is_game_over() for b in boards)
    assert [b.fen() for b in boards] == [b.fen() for b in random_positions(20, seed=3)]
