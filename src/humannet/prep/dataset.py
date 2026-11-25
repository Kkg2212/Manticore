"""Streaming training data over shards.

Each shard source (see :mod:`humannet.prep.shards`) is an endless stream: shards are read in
a fresh random order every epoch, and each shard's positions are visited in random order.
Every batch draws its positions from the sources by weight, through a shuffle buffer.
DataLoader workers split each source's shard sequence between them (worker ``w`` of ``W``
reads shards ``w, w + W, ...``) and keep their own share of the buffer.

Where a stream starts is given by a cursor: positions already drawn from each source. The
trainer restarts the stream from the cursor at every checkpoint, so a resumed run sees
exactly the batches an uninterrupted run would have.

Batches are dicts of tensors: ``planes`` (B, C, 8, 8) float32, ``legal`` (B, 4672) bool,
``move``, ``result`` (0 loss, 1 draw, 2 win for the mover), ``player``, ``rating`` and
``source`` (int64), and ``weight`` (float32 loss weight).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from humannet.prep.encode import RECORD_DTYPE, record_to_board, records_to_planes
from humannet.prep.moves import POLICY_SIZE, legal_indices
from humannet.prep.shards import Shard, ShardEntry, load_shard, stable_seed

# Material values for "decided" positions, by piece code 1-6 (ours) and 7-12 (theirs).
_PIECE_VALUES = np.array([0, 1, 3, 3, 5, 9, 0, -1, -3, -3, -5, -9, 0], dtype=np.int16)


@dataclass(frozen=True)
class SampleOptions:
    """How positions are turned into training samples."""

    history_plies: int = 0
    skip_plies: int = 0
    decided_weight: float = 1.0
    decided_material: int = 5
    player_dropout: float = 0.0


@dataclass(frozen=True)
class SourceShards:
    """The shards of one source in one split, in a fixed order."""

    name: str
    paths: tuple[Path, ...]
    sizes: tuple[int, ...]

    @property
    def positions(self) -> int:
        return sum(self.sizes)


def group_shards(root: Path, entries: Sequence[ShardEntry], split: str) -> dict[str, SourceShards]:
    """Shards of ``split`` grouped by source; ``root`` is the shard directory."""
    grouped: dict[str, list[ShardEntry]] = {}
    for e in sorted(entries, key=lambda e: e.rel):
        if e.split == split and e.positions:
            grouped.setdefault(e.source, []).append(e)
    return {
        name: SourceShards(
            name,
            tuple(root / split / e.rel for e in items),
            tuple(e.positions for e in items),
        )
        for name, items in grouped.items()
    }


def history_for(records: np.ndarray, starts: np.ndarray, idx: np.ndarray, depth: int) -> np.ndarray:
    """``(len(idx), depth)`` earlier positions of the same game, zero before its start.

    ``starts[i]`` is the index of the first record of the game that record ``i`` belongs to.
    """
    out = np.zeros((len(idx), depth), dtype=RECORD_DTYPE)
    for k in range(1, depth + 1):
        prev = idx - k
        ok = prev >= starts[idx]
        out[ok, k - 1] = records[prev[ok]]
    return out


def shard_order(source: SourceShards, seed: int, start: int, count: int) -> list[int]:
    """Shard indices ``start .. start + count - 1`` of the source's endless epoch sequence."""
    n = len(source.paths)
    out = []
    perms: dict[int, np.ndarray] = {}
    for k in range(start, start + count):
        epoch, j = divmod(k, n)
        if epoch not in perms:
            perms[epoch] = np.random.default_rng(stable_seed(seed, source.name, epoch)).permutation(
                n
            )
        out.append(int(perms[epoch][j]))
    return out


def cursor_to_shard(source: SourceShards, seed: int, consumed: int) -> int:
    """Index in the epoch sequence of the shard holding position number ``consumed``."""
    total = source.positions
    if total == 0:
        return 0
    epoch, rest = divmod(consumed, total)
    n = len(source.paths)
    perm = np.random.default_rng(stable_seed(seed, source.name, epoch)).permutation(n)
    sizes = np.asarray(source.sizes, dtype=np.int64)[perm]
    within = int(np.searchsorted(np.cumsum(sizes), rest, side="right"))
    return epoch * n + min(within, n - 1)


class _Stream:
    """Positions of one source for one worker, shard by shard, each shard shuffled."""

    def __init__(
        self,
        source: SourceShards,
        seed: int,
        first: int,
        step: int,
        rng: np.random.Generator,
        options: SampleOptions,
    ) -> None:
        self.source = source
        self.seed = seed
        self.next_k = first
        self.step = step
        self.rng = rng
        self.options = options
        self.shard: Shard | None = None
        self.starts = np.zeros(0, dtype=np.int64)
        self.order = np.zeros(0, dtype=np.int64)
        self.pos = 0

    def _load_next(self) -> None:
        for _ in range(len(self.source.paths) + 1):
            k = self.next_k
            self.next_k += self.step
            index = shard_order(self.source, self.seed, k, 1)[0]
            shard = load_shard(self.source.paths[index])
            lengths = np.diff(shard.offsets)
            starts = np.repeat(shard.offsets[:-1], lengths)
            eligible = np.arange(len(shard.records))
            if self.options.skip_plies:
                eligible = eligible[eligible - starts >= self.options.skip_plies]
            if len(eligible):
                self.shard, self.starts = shard, starts
                self.order = self.rng.permutation(eligible)
                self.pos = 0
                return
        raise RuntimeError(f"source {self.source.name} has no usable positions")

    def take(self, n: int) -> tuple[np.ndarray, np.ndarray | None]:
        records, history = [], []
        depth = self.options.history_plies
        while n > 0:
            if self.shard is None or self.pos >= len(self.order):
                self._load_next()
            assert self.shard is not None
            idx = self.order[self.pos : self.pos + n]
            self.pos += len(idx)
            n -= len(idx)
            records.append(self.shard.records[idx])
            if depth:
                history.append(history_for(self.shard.records, self.starts, idx, depth))
        hist = np.concatenate(history) if depth else None
        return np.concatenate(records), hist


def sample_weights(records: np.ndarray, options: SampleOptions) -> np.ndarray:
    """Loss weight per record: ``decided_weight`` where one side is far ahead in material."""
    weights = np.ones(len(records), dtype=np.float32)
    if options.decided_weight != 1.0:
        material = _PIECE_VALUES[records["pieces"]].sum(axis=1)
        weights[np.abs(material) >= options.decided_material] = options.decided_weight
    return weights


def legal_mask_batch(records: np.ndarray) -> np.ndarray:
    """``(N, 4672)`` legal-move masks for records."""
    mask = np.zeros((len(records), POLICY_SIZE), dtype=bool)
    for i, rec in enumerate(records):
        mask[i, legal_indices(record_to_board(rec))] = True
    return mask


def make_batch(
    records: np.ndarray,
    history: np.ndarray | None,
    options: SampleOptions,
    rng: np.random.Generator | None = None,
    legal: np.ndarray | None = None,
) -> dict[str, torch.Tensor]:
    """Tensors for a batch of records (see the module docstring)."""
    player = records["player"].astype(np.int64)
    if rng is not None and options.player_dropout > 0:
        player[rng.random(len(records)) < options.player_dropout] = 0
    return {
        "planes": torch.from_numpy(records_to_planes(records, history)),
        "legal": torch.from_numpy(legal_mask_batch(records) if legal is None else legal),
        "move": torch.from_numpy(records["move"].astype(np.int64)),
        "result": torch.from_numpy(records["result"].astype(np.int64)),
        "player": torch.from_numpy(player),
        "rating": torch.from_numpy(records["rating"].astype(np.int64)),
        "source": torch.from_numpy(records["source"].astype(np.int64)),
        "weight": torch.from_numpy(sample_weights(records, options)),
    }


class ShardDataset(IterableDataset):
    """Endless weighted, shuffled batches from the train shards.

    ``cursor`` maps source -> positions already drawn from it; ``segment`` seeds this pass
    (the trainer uses the step number it starts at).
    """

    def __init__(
        self,
        sources: Mapping[str, SourceShards],
        weights: Mapping[str, float],
        *,
        batch_size: int,
        shuffle_buffer: int,
        options: SampleOptions,
        seed: int,
        cursor: Mapping[str, int] | None = None,
        segment: int = 0,
    ) -> None:
        super().__init__()
        active = {
            name: float(weights.get(name, 0.0))
            for name, s in sources.items()
            if s.positions and weights.get(name, 0.0) > 0
        }
        if not active:
            raise ValueError("no shards for any source with a positive weight")
        self.sources = {name: sources[name] for name in active}
        total = sum(active.values())
        self.names = sorted(active)
        self.probs = np.array([active[n] / total for n in self.names])
        self.batch_size = batch_size
        self.shuffle_buffer = shuffle_buffer
        self.options = options
        self.seed = seed
        self.cursor = dict(cursor or {})
        self.segment = segment

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        info = get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        rng = np.random.default_rng(stable_seed(self.seed, "data", self.segment, worker))
        streams = []
        for name in self.names:
            source = self.sources[name]
            first = cursor_to_shard(source, self.seed, self.cursor.get(name, 0))
            streams.append(_Stream(source, self.seed, first + worker, workers, rng, self.options))

        size = max(self.shuffle_buffer // workers, self.batch_size)
        n = self.batch_size
        buf_rec = np.zeros(size, dtype=RECORD_DTYPE)
        depth = self.options.history_plies
        buf_hist = np.zeros((size, depth), dtype=RECORD_DTYPE) if depth else None
        filled = 0
        while True:
            counts = rng.multinomial(n, self.probs)
            parts = [s.take(int(c)) for s, c in zip(streams, counts, strict=True) if c]
            records = np.concatenate([p[0] for p in parts])
            history = np.concatenate([p[1] for p in parts]) if depth else None
            if filled < size:
                take = min(n, size - filled)
                buf_rec[filled : filled + take] = records[:take]
                if buf_hist is not None and history is not None:
                    buf_hist[filled : filled + take] = history[:take]
                filled += take
                if filled < size:
                    continue
                records, history = records[take:], (history[take:] if depth else None)
                if not len(records):
                    continue
            slots = rng.choice(size, len(records), replace=False)
            out_rec = buf_rec[slots].copy()
            buf_rec[slots] = records
            out_hist = None
            if buf_hist is not None and history is not None:
                out_hist = buf_hist[slots].copy()
                buf_hist[slots] = history
            if len(out_rec) < n:
                continue
            yield make_batch(out_rec, out_hist, self.options, rng)


@dataclass
class FixedSample:
    """A fixed set of positions (for validation), with legal moves precomputed."""

    records: np.ndarray
    history: np.ndarray | None
    legal_flat: np.ndarray
    legal_offsets: np.ndarray

    def __len__(self) -> int:
        return len(self.records)

    def batches(self, batch_size: int, options: SampleOptions) -> Iterator[dict[str, torch.Tensor]]:
        for lo in range(0, len(self.records), batch_size):
            hi = min(lo + batch_size, len(self.records))
            legal = np.zeros((hi - lo, POLICY_SIZE), dtype=bool)
            for i in range(lo, hi):
                legal[
                    i - lo, self.legal_flat[self.legal_offsets[i] : self.legal_offsets[i + 1]]
                ] = True
            hist = None if self.history is None else self.history[lo:hi]
            yield make_batch(self.records[lo:hi], hist, options, legal=legal)


def fixed_sample(
    sources: Mapping[str, SourceShards],
    per_source: int,
    seed: int,
    options: SampleOptions,
) -> FixedSample:
    """Up to ``per_source`` random positions from each source.

    Positions are drawn uniformly over the source's shards (using the manifest sizes), one
    shard in memory at a time. With ``skip_plies`` the skipped positions are dropped after
    drawing, so a source can come out a little short.
    """
    records, history = [], []
    depth = options.history_plies
    for name in sorted(sources):
        source = sources[name]
        rng = np.random.default_rng(stable_seed(seed, "fixed", name))
        keep = min(per_source, source.positions)
        chosen = np.sort(rng.choice(source.positions, keep, replace=False))
        base = 0
        for path, size in zip(source.paths, source.sizes, strict=True):
            mine = chosen[(chosen >= base) & (chosen < base + size)] - base
            base += size
            if not len(mine):
                continue
            shard = load_shard(path)
            starts = np.repeat(shard.offsets[:-1], np.diff(shard.offsets))
            if options.skip_plies:
                mine = mine[mine - starts[mine] >= options.skip_plies]
            records.append(shard.records[mine])
            if depth:
                history.append(history_for(shard.records, starts, mine, depth))
    recs = np.concatenate(records) if records else np.zeros(0, dtype=RECORD_DTYPE)
    hist = (
        (np.concatenate(history) if history else np.zeros((0, depth), RECORD_DTYPE))
        if depth
        else None
    )
    flat, offsets = [], [0]
    for rec in recs:
        idx = legal_indices(record_to_board(rec)).astype(np.uint16)
        flat.append(idx)
        offsets.append(offsets[-1] + len(idx))
    legal_flat = np.concatenate(flat) if flat else np.zeros(0, np.uint16)
    return FixedSample(recs, hist, legal_flat.astype(np.int64), np.array(offsets, np.int64))
