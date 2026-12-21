"""ONNX export of a trained network, with a parity check against PyTorch.

The exported graph takes ``planes`` (B, C, 8, 8) float32 and ``player`` (B,) int64, plus
``rating`` (B,) int64 when the network uses rating conditioning, and returns ``policy``
(B, 4672) and ``value`` (B, 3) logits, the same as :meth:`Manticore.forward`. The batch
dimension is dynamic.

Parity is checked on real positions from the held-out shards when there are any (random
legal positions otherwise), with random player ids so the embedding is exercised too.
"""

from __future__ import annotations

import random
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import chess
import numpy as np
import torch
from torch import nn

from manticore.model.checkpoint import load_model
from manticore.model.net import Manticore
from manticore.paths import Paths
from manticore.prep.dataset import SampleOptions, fixed_sample, group_shards
from manticore.prep.encode import encode_board, records_to_planes
from manticore.prep.shards import load_manifest, manifest_entries

OPSET = 17


class _Graph(nn.Module):
    """Fixed-signature wrapper, so the exported inputs match the network's options."""

    def __init__(self, model: Manticore) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, planes: torch.Tensor, player: torch.Tensor, rating: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model(planes, player, rating)


def input_names(model: Manticore) -> list[str]:
    return ["planes", "player"] + (["rating"] if model.shape.rating_conditioning else [])


def export_onnx(model: Manticore, path: Path | BinaryIO, opset: int = OPSET) -> Path | BinaryIO:
    """Write ``model`` as ONNX (float32, traced on the CPU) to a file or a binary buffer."""
    cpu = Manticore(model.shape)
    cpu.load_state_dict({k: v.detach().float().cpu() for k, v in model.state_dict().items()})
    graph = _Graph(cpu.eval())
    names = input_names(cpu)
    example = (
        torch.zeros(2, cpu.shape.in_planes, 8, 8),
        torch.zeros(2, dtype=torch.long),
    ) + ((torch.zeros(2, dtype=torch.long),) if cpu.shape.rating_conditioning else ())
    batch = {0: "batch"}
    to_file = isinstance(path, Path)
    target: str | BinaryIO = path  # type: ignore[assignment]
    if to_file:
        path.parent.mkdir(parents=True, exist_ok=True)
        target = str(path.with_name(path.stem + ".tmp.onnx"))
    with warnings.catch_warnings():
        # The TorchScript exporter is deprecated in favour of one that needs onnxscript; it
        # still handles this plain convolutional network exactly.
        warnings.simplefilter("ignore")
        torch.onnx.export(
            graph,
            example,
            target,
            input_names=names,
            output_names=["policy", "value"],
            dynamic_axes={name: batch for name in [*names, "policy", "value"]},
            opset_version=opset,
            dynamo=False,
        )
    if to_file:
        Path(target).replace(path)  # type: ignore[arg-type]
    return path


def random_positions(count: int, seed: int) -> list[chess.Board]:
    """Boards from seeded random play, 0 to 80 plies in, none of them finished."""
    rng = random.Random(seed)
    boards: list[chess.Board] = []
    while len(boards) < count:
        board = chess.Board()
        for _ in range(rng.randint(0, 80)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
        if not board.is_game_over():
            boards.append(board)
    return boards


@dataclass
class ParityInputs:
    planes: np.ndarray
    player: np.ndarray
    rating: np.ndarray
    source: str  # "test shards" or "random play"


def parity_inputs(
    model: Manticore, count: int, seed: int = 1234, paths: Paths | None = None
) -> ParityInputs:
    """``count`` positions to compare the two runtimes on."""
    rng = np.random.default_rng(seed)
    history = model.shape.history_plies
    planes = None
    source = "random play"
    if paths is not None and paths.shard_manifest.exists():
        sources = group_shards(paths.shards, manifest_entries(load_manifest(paths)), "test")
        if sources:
            per_source = -(-count // len(sources))
            sample = fixed_sample(sources, per_source, seed, SampleOptions(history_plies=history))
            if len(sample) >= count:
                pick = np.sort(rng.choice(len(sample), count, replace=False))
                hist = None if sample.history is None else sample.history[pick]
                planes = records_to_planes(sample.records[pick], hist)
                rating = sample.records["rating"][pick].astype(np.int64)
                source = "test shards"
    if planes is None:
        boards = random_positions(count, seed)
        planes = np.stack([encode_board(b, history) for b in boards])
        rating = rng.integers(0, 31, count).astype(np.int64)
    player = rng.integers(0, model.shape.num_players, count).astype(np.int64)
    return ParityInputs(planes.astype(np.float32), player, rating, source)


def onnx_outputs(path: Path, inputs: ParityInputs) -> tuple[np.ndarray, np.ndarray]:
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    feed = {"planes": inputs.planes, "player": inputs.player, "rating": inputs.rating}
    wanted = {i.name for i in session.get_inputs()}
    policy, value = session.run(["policy", "value"], {k: v for k, v in feed.items() if k in wanted})
    return policy, value


@torch.inference_mode()
def torch_outputs(model: Manticore, inputs: ParityInputs) -> tuple[np.ndarray, np.ndarray]:
    cpu = Manticore(model.shape)
    cpu.load_state_dict({k: v.detach().float().cpu() for k, v in model.state_dict().items()})
    cpu.eval()
    policy, value = cpu(
        torch.from_numpy(inputs.planes),
        torch.from_numpy(inputs.player),
        torch.from_numpy(inputs.rating),
    )
    return policy.numpy(), value.numpy()


@dataclass
class ExportResult:
    path: Path
    positions: int
    inputs_from: str
    max_abs_diff: float
    tolerance: float

    @property
    def ok(self) -> bool:
        return self.max_abs_diff < self.tolerance

    def describe(self) -> str:
        verdict = "ok" if self.ok else "FAILED"
        return (
            f"ONNX parity {verdict}: max |logit difference| {self.max_abs_diff:.2e} over "
            f"{self.positions} positions ({self.inputs_from}), tolerance {self.tolerance:g}"
        )


def check_parity(
    model: Manticore, onnx_path: Path, inputs: ParityInputs, tolerance: float = 1e-3
) -> ExportResult:
    """Largest absolute difference of policy and value logits between ONNX and PyTorch."""
    ours = torch_outputs(model, inputs)
    theirs = onnx_outputs(onnx_path, inputs)
    diff = max(float(np.abs(a - b).max()) for a, b in zip(ours, theirs, strict=True))
    if not np.isfinite(diff):
        diff = float("inf")
    return ExportResult(onnx_path, len(inputs.planes), inputs.source, diff, tolerance)


def export_model(
    model_path: Path,
    out_path: Path | None = None,
    *,
    paths: Paths | None = None,
    positions: int = 256,
    tolerance: float = 1e-3,
    seed: int = 1234,
    safe: bool = False,
) -> ExportResult:
    """Export a checkpoint to ONNX (default: next to it, ``.onnx``) and check parity."""
    model, _ = load_model(model_path, safe=safe)
    out_path = out_path or model_path.with_suffix(".onnx")
    export_onnx(model, out_path)
    inputs = parity_inputs(model, positions, seed, paths)
    return check_parity(model, out_path, inputs, tolerance)
