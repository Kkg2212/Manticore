"""One pass of the network over the held-out ``test`` split, for move-match and calibration.

Positions are read shard by shard in DataLoader workers (legal-move masks are the slow
part), every position is scored with the player id it was played with, and the outputs
needed by both reports are kept as one compact row per position.

Game phase: ``opening`` while at most 15 plies have been played; ``endgame`` once the
non-pawn material of both sides together is at most 26 (N = B = 3, R = 5, Q = 9, so for
example a rook and two minor pieces each); ``middlegame`` otherwise.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from humannet.model.net import HumanNet, masked_logits
from humannet.paths import Paths
from humannet.prep.dataset import SampleOptions, history_for, make_batch
from humannet.prep.shards import load_manifest, load_shard, manifest_entries, stable_seed

PHASES = ("opening", "middlegame", "endgame")
OPENING_PLIES = 15
ENDGAME_MATERIAL = 26
# Non-pawn material by piece code (1-6 ours P N B R Q K, 7-12 theirs).
_NON_PAWN = np.array([0, 0, 3, 3, 5, 9, 0, 0, 3, 3, 5, 9, 0], dtype=np.int16)
RATING_BANDS = ("unknown", "<2200", "2200-2399", "2400-2599", "2600-2799", "2800-2999", "3000+")


def non_pawn_material(pieces: np.ndarray) -> np.ndarray:
    """Non-pawn material of both sides for ``(N, 64)`` piece codes."""
    return _NON_PAWN[pieces].sum(axis=1)


def game_phase(ply: np.ndarray, material: np.ndarray) -> np.ndarray:
    """0 opening, 1 middlegame, 2 endgame (see the module docstring)."""
    phase = np.where(material <= ENDGAME_MATERIAL, 2, 1)
    return np.where(ply <= OPENING_PLIES, 0, phase).astype(np.int8)


def rating_band(bucket: np.ndarray) -> np.ndarray:
    """Index into RATING_BANDS for record rating buckets (rating // 100, 0 = unknown)."""
    edges = np.array([1, 22, 24, 26, 28, 30])
    return np.searchsorted(edges, bucket, side="right").astype(np.int8)


@dataclass(frozen=True)
class Item:
    """Positions to read from one shard (``rows`` None = all of them)."""

    path: Path
    source: str
    rows: np.ndarray | None = None


def split_items(
    paths: Paths,
    per_source: int = 0,
    seed: int = 1234,
    sources: Sequence[str] | None = None,
    split: str = "test",
) -> list[Item]:
    """The test shards, with at most ``per_source`` random positions of each source
    (0 = every position)."""
    entries = [e for e in manifest_entries(load_manifest(paths)) if e.split == split]
    if not entries:
        raise FileNotFoundError(f"no {split} shards; run `humannet prep` first")
    items: list[Item] = []
    for source in sorted({e.source for e in entries}):
        if sources is not None and source not in sources:
            continue
        mine = sorted((e for e in entries if e.source == source), key=lambda e: e.rel)
        total = sum(e.positions for e in mine)
        chosen = None
        if per_source and per_source < total:
            rng = np.random.default_rng(stable_seed(seed, "eval", source))
            chosen = np.sort(rng.choice(total, per_source, replace=False))
        base = 0
        for e in mine:
            rows = None
            if chosen is not None:
                rows = chosen[(chosen >= base) & (chosen < base + e.positions)] - base
                if not len(rows):
                    base += e.positions
                    continue
            items.append(Item(e.path(paths), source, rows))
            base += e.positions
    return items


class SplitPositions(IterableDataset):
    """Batches of test positions; worker ``w`` of ``W`` reads items ``w, w + W, ...``."""

    def __init__(self, items: Sequence[Item], batch_size: int, history_plies: int = 0) -> None:
        super().__init__()
        self.items = list(items)
        self.batch_size = batch_size
        self.options = SampleOptions(history_plies=history_plies)

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        info = get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        depth = self.options.history_plies
        for item in self.items[worker::workers]:
            shard = load_shard(item.path)
            rows = np.arange(len(shard.records)) if item.rows is None else item.rows
            starts = np.repeat(shard.offsets[:-1], np.diff(shard.offsets)) if depth else None
            for lo in range(0, len(rows), self.batch_size):
                idx = rows[lo : lo + self.batch_size]
                records = shard.records[idx]
                history = history_for(shard.records, starts, idx, depth) if depth else None
                batch = make_batch(records, history, self.options)
                batch["ply"] = torch.from_numpy(records["ply"].astype(np.int64))
                batch["material"] = torch.from_numpy(
                    non_pawn_material(records["pieces"]).astype(np.int64)
                )
                yield batch


@dataclass
class Predictions:
    """Network outputs and labels, one row per test position."""

    source: np.ndarray  # record source id
    player: np.ndarray
    rating: np.ndarray
    ply: np.ndarray
    material: np.ndarray
    result: np.ndarray  # 0 loss, 1 draw, 2 win for the mover
    top1: np.ndarray
    top3: np.ndarray
    nll: np.ndarray
    wdl: np.ndarray  # (N, 3) win/draw/loss for the mover

    def __len__(self) -> int:
        return len(self.result)

    @property
    def phase(self) -> np.ndarray:
        return game_phase(self.ply, self.material)

    def subset(self, mask: np.ndarray) -> Predictions:
        return Predictions(**{f.name: getattr(self, f.name)[mask] for f in fields(self)})

    @classmethod
    def concat(cls, parts: Sequence[Predictions]) -> Predictions:
        return cls(
            **{f.name: np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(cls)}
        )


@torch.inference_mode()
def predict(
    model: HumanNet,
    device: torch.device,
    items: Sequence[Item],
    *,
    batch_size: int = 1024,
    workers: int = 2,
    player_override: int | None = None,
    progress: Callable[[int, float], None] | None = None,
) -> Predictions:
    """Run ``model`` over the items. With ``player_override`` every position is scored as
    that player id instead of the one it was played with."""
    return predict_models(
        [model],
        device,
        items,
        batch_size=batch_size,
        workers=workers,
        player_override=player_override,
        progress=progress,
    )[0]


@torch.inference_mode()
def predict_models(
    models: Sequence[HumanNet],
    device: torch.device,
    items: Sequence[Item],
    *,
    batch_size: int = 1024,
    workers: int = 2,
    player_override: int | None = None,
    progress: Callable[[int, float], None] | None = None,
) -> list[Predictions]:
    """Run several models over the same positions in one pass (positions are read and
    their legal moves worked out once). The models must agree on ``history_plies``."""
    if not models:
        raise ValueError("no models to run")
    history = {m.shape.history_plies for m in models}
    if len(history) != 1:
        raise ValueError("the models use different history lengths")
    for model in models:
        model.eval()
    dataset = SplitPositions(items, batch_size, history.pop())
    if workers:
        loader = DataLoader(
            dataset,
            batch_size=None,
            num_workers=min(workers, len(items)),
            prefetch_factor=4,
            multiprocessing_context="spawn",
        )
    else:
        loader = DataLoader(dataset, batch_size=None)
    keys = ("source", "player", "rating", "ply", "material", "result")
    outs: list[dict[str, list[np.ndarray]]] = [
        {k: [] for k in (*keys, "top1", "top3", "nll", "wdl")} for _ in models
    ]
    started, seen = time.monotonic(), 0
    for batch in loader:
        planes = batch["planes"].to(device)
        legal = batch["legal"].to(device)
        move = batch["move"].to(device)
        player = batch["player"]
        if player_override is not None:
            player = torch.full_like(player, player_override)
        player = player.to(device)
        rating = batch["rating"].to(device)
        labels = {
            k: batch[k].numpy().astype(np.int32 if k in ("player", "ply", "material") else np.int8)
            for k in keys
        }
        for model, out in zip(models, outs, strict=True):
            logits, value = model(planes, player, rating)
            masked = masked_logits(logits.float(), legal)
            top = masked.topk(3, dim=1).indices
            logp = torch.log_softmax(masked, dim=1).gather(1, move[:, None]).squeeze(1)
            out["top1"].append((top[:, 0] == move).cpu().numpy())
            out["top3"].append((top == move[:, None]).any(1).cpu().numpy())
            out["nll"].append((-logp).cpu().numpy().astype(np.float32))
            out["wdl"].append(torch.softmax(value.float(), dim=1).cpu().numpy().astype(np.float32))
            for k in keys:
                out[k].append(labels[k])
        seen += len(move)
        if progress is not None:
            progress(seen, time.monotonic() - started)
    if not seen:
        raise ValueError("no test positions to evaluate")
    return [Predictions(**{k: np.concatenate(v) for k, v in out.items()}) for out in outs]
