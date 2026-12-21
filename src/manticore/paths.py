"""Every on-disk location used by the project, derived from the project root.

Other modules must get paths from here rather than building them by hand, so the
whole tree can be relocated by setting ``MANTICORE_ROOT``.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

ROOT_ENV = "MANTICORE_ROOT"
SPLITS = ("train", "val", "test")

_MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
_COMPONENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def find_root() -> Path:
    """Return the project root.

    ``$MANTICORE_ROOT`` wins if set. Otherwise look upwards, first from this file and then
    from the working directory, for a folder holding both ``pyproject.toml`` and
    ``config/default.yaml``.
    """
    env = os.environ.get(ROOT_ENV, "").strip()
    if env:
        return Path(env).expanduser().resolve()
    for start in (Path(__file__).resolve().parent, Path.cwd().resolve()):
        for candidate in (start, *start.parents):
            if (candidate / "pyproject.toml").is_file() and (
                candidate / "config" / "default.yaml"
            ).is_file():
                return candidate
    raise RuntimeError(f"could not locate the project root; set {ROOT_ENV}")


def check_month(month: str) -> str:
    """Validate a ``YYYY-MM`` month string and return it unchanged."""
    if not _MONTH_RE.match(month):
        raise ValueError(f"expected a YYYY-MM month, got {month!r}")
    return month


def safe_component(name: str) -> str:
    """Validate a single path component (a source or player name) and return it.

    Rejects separators, ``..`` and anything that does not start with a letter or digit,
    since some of these names come from remote APIs.
    """
    if not _COMPONENT_RE.match(name) or ".." in name:
        raise ValueError(f"unsafe path component: {name!r}")
    return name


@dataclass(frozen=True)
class Paths:
    """Locations of config, data, models, runs and the benchmark engine under ``root``."""

    root: Path

    @property
    def config_dir(self) -> Path:
        return self.root / "config"

    @property
    def default_config(self) -> Path:
        return self.config_dir / "default.yaml"

    @property
    def players_config(self) -> Path:
        return self.config_dir / "players.yaml"

    @property
    def env_file(self) -> Path:
        return self.root / ".env"

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def syzygy(self) -> Path:
        """Syzygy endgame tablebases (``search.syzygy_path: auto``)."""
        return self.data / "syzygy"

    @property
    def raw(self) -> Path:
        return self.data / "raw"

    @property
    def shards(self) -> Path:
        return self.data / "shards"

    @property
    def shard_manifest(self) -> Path:
        return self.shards / "manifest.json"

    @property
    def state_db(self) -> Path:
        return self.data / "state.sqlite"

    @property
    def imports(self) -> Path:
        """Drop folder for PGN files to import by hand (``manticore ingest --source local``)."""
        return self.data / "import"

    @property
    def http_cache(self) -> Path:
        return self.data / "cache" / "http"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def checkpoints(self) -> Path:
        return self.models / "checkpoints"

    @property
    def best(self) -> Path:
        return self.models / "best"

    @property
    def registry(self) -> Path:
        return self.models / "registry.json"

    @property
    def best_model(self) -> Path:
        """The promoted model the engine plays with by default."""
        return self.best / "model.pt"

    @property
    def book(self) -> Path:
        """Opening book built from the train shards (``manticore book build``)."""
        return self.models / "book.npz"

    @property
    def versions(self) -> Path:
        """Every promoted model, one folder per version (never deleted)."""
        return self.models / "versions"

    def version_dir(self, name: str) -> Path:
        return self.versions / safe_component(name)

    @property
    def cycle_lock(self) -> Path:
        return self.data / "cycle.lock"

    @property
    def cycle_history(self) -> Path:
        """One JSON line per `manticore cycle` run, including the ones that stopped early."""
        return self.runs / "cycles.jsonl"

    @property
    def ops(self) -> Path:
        return self.root / "ops"

    def default_model(self) -> Path | None:
        """``models/best/model.pt`` once a model has been promoted, else the newest
        ``best.pt`` of any training run, else None."""
        if self.best_model.is_file():
            return self.best_model
        runs = list(self.checkpoints.glob("*/best.pt")) if self.checkpoints.is_dir() else []
        return max(runs, key=lambda p: p.stat().st_mtime) if runs else None

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    @property
    def logs(self) -> Path:
        return self.runs / "logs"

    @property
    def bench(self) -> Path:
        return self.root / "bench"

    @property
    def stockfish_js(self) -> Path:
        return self.bench / "stockfish.js"

    @property
    def stockfish_wasm(self) -> Path:
        return self.bench / "stockfish.wasm"

    def raw_pgn(self, source: str, player: str, month: str) -> Path:
        """Raw PGN file for one source/player/month partition."""
        return (
            self.raw / safe_component(source) / safe_component(player) / f"{check_month(month)}.pgn"
        )

    def shard_dir(self, split: str, source: str, month: str) -> Path:
        """Directory holding the shards of one split/source/month."""
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        return self.shards / split / safe_component(source) / check_month(month)

    def shard_path(self, split: str, source: str, month: str, index: int) -> Path:
        """Path of shard number ``index`` inside :meth:`shard_dir`."""
        if index < 0:
            raise ValueError(f"shard index must be non-negative, got {index}")
        return self.shard_dir(split, source, month) / f"shard-{index:05d}.npz"

    def run_dir(self, run_id: str) -> Path:
        """Directory for one training, evaluation or cycle run."""
        return self.runs / safe_component(run_id)

    def ensure_dirs(self) -> None:
        """Create the gitignored working directories if they are missing."""
        for path in (
            self.raw,
            self.imports,
            self.shards,
            self.http_cache,
            self.checkpoints,
            self.best,
            self.logs,
        ):
            path.mkdir(parents=True, exist_ok=True)


def get_paths() -> Paths:
    """Paths for the current project root (re-reads ``MANTICORE_ROOT`` on every call)."""
    return Paths(find_root())
