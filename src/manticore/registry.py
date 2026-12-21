"""``models/registry.json``: every promoted model, its parent, data window, metrics and gate.

Promoted models live in ``models/versions/vNNNN/`` (``model.pt``, ``model.onnx`` and
``data.json``, the list of train shards the model has learned from) and are never deleted.
``models/best/`` holds a copy of the current best version, which is what the engine plays
with by default.

The file looks like ``{"format": 1, "best": "v0002", "versions": [{...}, {...}]}``; the
versions are in promotion order.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Collection
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from manticore.paths import Paths

FORMAT = 1
CYCLE_PREFIX = "cycle-"


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def version_name(number: int) -> str:
    return f"v{number:04d}"


@dataclass
class Registry:
    """The parsed registry file."""

    versions: list[dict[str, Any]] = field(default_factory=list)
    best: str | None = None

    def get(self, name: str) -> dict[str, Any]:
        for entry in self.versions:
            if entry["name"] == name:
                return entry
        raise KeyError(f"no model version {name!r} in the registry")

    def best_entry(self) -> dict[str, Any] | None:
        return self.get(self.best) if self.best else None

    def next_number(self) -> int:
        return max((int(e["version"]) for e in self.versions), default=0) + 1

    def to_json(self) -> dict[str, Any]:
        return {"format": FORMAT, "best": self.best, "versions": self.versions}


def load_registry(paths: Paths) -> Registry:
    """The registry, or an empty one before the first promotion."""
    try:
        raw = json.loads(paths.registry.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return Registry()
    if not isinstance(raw, dict) or raw.get("format") != FORMAT:
        raise ValueError(f"{paths.registry} is not a format-{FORMAT} model registry")
    return Registry(versions=list(raw.get("versions", [])), best=raw.get("best"))


def save_registry(paths: Paths, registry: Registry) -> None:
    """Write the registry atomically."""
    paths.registry.parent.mkdir(parents=True, exist_ok=True)
    tmp = paths.registry.with_name(paths.registry.name + ".tmp")
    tmp.write_text(json.dumps(registry.to_json(), indent=1), encoding="utf-8")
    os.replace(tmp, paths.registry)


def relative(paths: Paths, path: Path) -> str:
    """``path`` relative to the project root when it is inside it, else absolute."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(paths.root.resolve()))
    except ValueError:
        return str(resolved)


def seen_shards(paths: Paths) -> set[str] | None:
    """Train shards (``source/month/shard-NNNNN.npz``) the best model has learned from, or
    None when no model has been promoted yet."""
    data = paths.best / "data.json"
    if not data.is_file():
        return None
    return set(json.loads(data.read_text(encoding="utf-8"))["train_shards"])


def write_data_window(path: Path, manifest_hash: str, train_shards: Collection[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"manifest_hash": manifest_hash, "train_shards": sorted(train_shards)}
    path.write_text(json.dumps(payload, indent=0), encoding="utf-8")


def install_best(paths: Paths, version_dir: Path) -> None:
    """Copy a version's files into ``models/best/``, one atomic rename per file.

    ``model.pt`` goes last, so anything that sees the new model also finds its data window
    and ONNX export next to it.
    """
    paths.best.mkdir(parents=True, exist_ok=True)
    names = sorted(p.name for p in version_dir.iterdir() if p.is_file())
    names.sort(key=lambda n: n == "model.pt")
    for name in names:
        tmp = paths.best / (name + ".tmp")
        shutil.copyfile(version_dir / name, tmp)
        os.replace(tmp, paths.best / name)


def prune_cycle_checkpoints(paths: Paths, keep: int, registry: Registry) -> list[Path]:
    """Delete all but the newest ``keep`` cycle fine-tune runs under ``models/checkpoints``.

    Only folders named ``cycle-*`` are touched (never pretraining runs or anything made by
    hand), and a run that produced a promoted model is always kept. Returns what was deleted.
    """
    if not paths.checkpoints.is_dir():
        return []
    runs = sorted(
        d for d in paths.checkpoints.iterdir() if d.is_dir() and d.name.startswith(CYCLE_PREFIX)
    )
    promoted = {e.get("run_id") for e in registry.versions}
    deleted = []
    for run in runs[:-keep] if keep else runs:
        if run.name in promoted:
            continue
        shutil.rmtree(run)
        deleted.append(run)
    return deleted
