"""Training batches from Stockfish-labelled positions (see :mod:`manticore.prep.sflabel`).

A batch is the usual :func:`~manticore.prep.dataset.make_batch` dict plus ``value_soft``
(B, 3) float32, the value target in value-head order (win, draw, loss for the mover):
``mix`` x Stockfish's WDL + (1 - ``mix``) x the game's actual result. Chunks made with --policy
also carry the teacher move.

Chunks are read in a fresh random order every epoch (worker ``w`` of ``W`` takes every
``W``-th), and each chunk's positions in random order. The last ``holdout`` chunks are kept
out of training for validation.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from manticore.prep.dataset import SampleOptions, make_batch
from manticore.prep.encode import RECORD_DTYPE
from manticore.prep.shards import stable_seed

_ONE_HOT = np.eye(3, dtype=np.float32)


@dataclass
class LabelChunk:
    records: np.ndarray
    history: np.ndarray
    context: np.ndarray
    wdl: np.ndarray  # (N, 3) float32, rows sum to 1
    teacher_move: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.records)


def load_label_chunk(path: Path, limit: int | None = None) -> LabelChunk:
    with np.load(path) as data:
        n = len(data["wdl"]) if limit is None else min(limit, len(data["wdl"]))
        records = np.zeros(n, dtype=RECORD_DTYPE)
        for name in RECORD_DTYPE.names:
            records[name] = data[name][:n]
        wdl = data["wdl"][:n].astype(np.float32)
        wdl /= wdl.sum(1, keepdims=True).clip(min=1.0)
        teacher = data["teacher_move"][:n].astype(np.int64) if "teacher_move" in data else None
        return LabelChunk(
            records, data["history"][:n], data["context"][:n].astype(np.int64), wdl, teacher
        )


def split_chunks(root: Path, holdout: int) -> tuple[list[Path], list[Path]]:
    """``(train, holdout)`` chunk files of a label directory."""
    chunks = sorted(root.glob("chunk-[0-9][0-9][0-9][0-9][0-9].npz"))
    if len(chunks) <= holdout:
        raise FileNotFoundError(f"need more than {holdout} label chunks in {root}")
    return chunks[: len(chunks) - holdout], chunks[len(chunks) - holdout :]


def label_batch(
    chunk: LabelChunk,
    idx: np.ndarray,
    options: SampleOptions,
    mix: float,
    rng: np.random.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """A training batch of the chunk's positions ``idx`` with the soft value target."""
    depth = options.history_plies
    records = chunk.records[idx]
    history = chunk.history[idx, :depth] if depth else None
    batch = make_batch(records, history, options, rng, context=chunk.context[idx])
    if chunk.teacher_move is not None:
        batch["teacher_move"] = torch.from_numpy(chunk.teacher_move[idx])
    played = _ONE_HOT[2 - records["result"].astype(np.int64)]
    batch["value_soft"] = torch.from_numpy(mix * chunk.wdl[idx] + (1.0 - mix) * played)
    return batch


class LabelDataset(IterableDataset):
    """Endless shuffled batches over label chunks; ``segment`` seeds this pass."""

    def __init__(
        self,
        chunks: Sequence[Path],
        *,
        batch_size: int,
        options: SampleOptions,
        mix: float,
        seed: int,
        segment: int = 0,
    ) -> None:
        super().__init__()
        if not chunks:
            raise ValueError("no label chunks")
        self.chunks = list(chunks)
        self.batch_size = batch_size
        self.options = options
        self.mix = mix
        self.seed = seed
        self.segment = segment

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        info = get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        rng = np.random.default_rng(stable_seed(self.seed, "sflabels", self.segment, worker))
        epoch = 0
        parts: list[dict[str, torch.Tensor]] = []
        needed = self.batch_size
        while True:
            order = np.random.default_rng(
                stable_seed(self.seed, "sflabel-epoch", self.segment, epoch)
            ).permutation(len(self.chunks))
            mine = order[worker::workers] if len(order) >= workers else order
            rows = 0
            for k in mine:
                chunk = load_label_chunk(self.chunks[int(k)])
                perm = rng.permutation(len(chunk))
                rows += len(perm)
                # Preserve the batch sequence for existing value-only checkpoints.
                if chunk.teacher_move is None and len(perm) >= self.batch_size:
                    perm = perm[: len(perm) // self.batch_size * self.batch_size]
                offset = 0
                while offset < len(perm):
                    idx = perm[offset : offset + needed]
                    parts.append(label_batch(chunk, idx, self.options, self.mix, rng))
                    offset += len(idx)
                    needed -= len(idx)
                    if not needed:
                        yield (
                            parts[0]
                            if len(parts) == 1
                            else {key: torch.cat([part[key] for part in parts]) for key in parts[0]}
                        )
                        parts = []
                        needed = self.batch_size
            if not rows:
                raise ValueError("no training positions in label chunks assigned to this worker")
            epoch += 1


def holdout_batches(
    chunk: LabelChunk, batch_size: int, options: SampleOptions
) -> Iterator[dict[str, torch.Tensor]]:
    """Validation batches whose ``value_soft`` is Stockfish's WDL alone."""
    for lo in range(0, len(chunk), batch_size):
        idx = np.arange(lo, min(lo + batch_size, len(chunk)))
        yield label_batch(chunk, idx, options, 1.0)
