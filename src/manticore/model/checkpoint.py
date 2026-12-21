"""Loading networks from checkpoints, and finding the model to play with.

Checkpoints are written by :mod:`manticore.train.train`. Every one carries ``shape`` (the
:class:`NetShape` fields) and ``model`` (the state dict); full training checkpoints add the
optimiser, scheduler and RNG states.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import torch

from manticore.model.net import Manticore, NetShape
from manticore.paths import Paths


def load_checkpoint(path: Path, safe: bool = False) -> dict[str, Any]:
    """Read a checkpoint onto the CPU.

    ``safe`` loads tensors and plain values only (``weights_only``), which is what a file
    from outside the project should get, since a full load runs pickled code.
    """
    try:
        return torch.load(path, map_location="cpu", weights_only=safe)
    except pickle.UnpicklingError as exc:
        if not safe:
            raise
        raise ValueError(
            f"{path} holds more than weights (a full training checkpoint?); load it from "
            "inside models/ or use the run's best.pt"
        ) from exc


def load_model(
    path: Path, device: torch.device | str = "cpu", safe: bool = False
) -> tuple[Manticore, dict[str, Any]]:
    """Rebuild a network from any checkpoint written by the trainer, in eval mode."""
    payload = load_checkpoint(path, safe=safe)
    if "shape" not in payload or "model" not in payload:
        raise ValueError(f"{path} is not a Manticore checkpoint")
    model = Manticore(NetShape(**payload["shape"]))
    model.load_state_dict(payload["model"])
    return model.to(device).eval(), payload


def is_trusted(path: Path, paths: Paths) -> bool:
    """True for files under the project's ``models/`` or ``runs/`` (written by us)."""
    resolved = Path(path).resolve()
    return any(resolved.is_relative_to(d.resolve()) for d in (paths.models, paths.runs))
