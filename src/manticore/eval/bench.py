"""Launch the Stockfish WASM build in ``bench/`` as a UCI engine.

Benchmark use only: it is an opponent for strength estimates, never a source of moves,
evaluations or labels. Nothing under ``ingest``, ``prep``, ``model`` or ``train`` may import
this module (see ``tests/test_import_guard.py``).
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass

import chess.engine

from manticore.config import BenchConfig
from manticore.paths import Paths, get_paths


@dataclass(frozen=True)
class BenchInfo:
    """What the benchmark engine reports about itself after ``uci``."""

    id_name: str
    limit_strength: bool
    elo_range: tuple[int, int] | None
    skill_level: bool


def bench_command(paths: Paths | None = None, node: str = "node") -> list[str]:
    """The argv that starts the benchmark engine, with the node binary resolved on PATH."""
    paths = paths or get_paths()
    node_path = shutil.which(node)
    if node_path is None:
        raise FileNotFoundError(f"node executable {node!r} not found on PATH")
    for required in (paths.stockfish_js, paths.stockfish_wasm):
        if not required.is_file():
            raise FileNotFoundError(
                f"Missing {required}. See the Benchmarks section in README.md for setup."
            )
    return [node_path, str(paths.stockfish_js)]


def open_bench_engine(
    cfg: BenchConfig | None = None,
    paths: Paths | None = None,
    timeout: float = 30.0,
) -> chess.engine.SimpleEngine:
    """Start the benchmark engine through python-chess and apply Threads/Hash from config.

    The caller owns the engine and must call ``quit()`` (or use it as a context manager).
    """
    cfg = cfg or BenchConfig()
    paths = paths or get_paths()
    engine = chess.engine.SimpleEngine.popen_uci(
        bench_command(paths, cfg.node), timeout=timeout, cwd=str(paths.bench)
    )
    try:
        engine.configure({"Threads": cfg.threads, "Hash": cfg.hash_mb})
    except Exception:
        engine.quit()
        raise
    return engine


def bench_info(engine: chess.engine.SimpleEngine) -> BenchInfo:
    """Summarise the engine id and the strength-limiting options it supports."""
    elo = engine.options.get("UCI_Elo")
    elo_range = (int(elo.min), int(elo.max)) if elo is not None and elo.min is not None else None
    return BenchInfo(
        id_name=engine.id.get("name", "unknown"),
        limit_strength="UCI_LimitStrength" in engine.options,
        elo_range=elo_range,
        skill_level="Skill Level" in engine.options,
    )
