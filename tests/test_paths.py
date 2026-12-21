"""Project root detection and derived paths."""

from __future__ import annotations

import ast
import re
from collections.abc import Callable
from pathlib import Path

import pytest

import manticore
from manticore.paths import Paths, find_root, get_paths


def test_root_is_this_repository() -> None:
    root = get_paths().root
    assert (root / "pyproject.toml").is_file()
    assert Path(__file__).resolve().is_relative_to(root)


def test_root_can_be_overridden(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MANTICORE_ROOT", str(tmp_path))
    assert find_root() == tmp_path.resolve()
    assert get_paths().data == tmp_path.resolve() / "data"


def test_fixed_locations_stay_under_root(tmp_path: Path) -> None:
    p = Paths(tmp_path)
    for name in (
        "config_dir",
        "default_config",
        "players_config",
        "env_file",
        "data",
        "raw",
        "shards",
        "shard_manifest",
        "state_db",
        "models",
        "checkpoints",
        "best",
        "registry",
        "runs",
        "bench",
        "stockfish_js",
        "stockfish_wasm",
        "imports",
        "http_cache",
        "logs",
    ):
        assert getattr(p, name).is_relative_to(tmp_path), name


def test_partitioned_paths(tmp_path: Path) -> None:
    p = Paths(tmp_path)
    assert p.raw_pgn("chesscom", "carlsen", "2026-10") == (
        tmp_path / "data" / "raw" / "chesscom" / "carlsen" / "2026-10.pgn"
    )
    assert p.shard_path("train", "elite", "2026-09", 42) == (
        tmp_path / "data" / "shards" / "train" / "elite" / "2026-09" / "shard-00042.npz"
    )
    assert p.run_dir("pretrain-001") == tmp_path / "runs" / "pretrain-001"


@pytest.mark.parametrize(
    "call",
    [
        lambda p: p.shard_dir("dev", "elite", "2026-09"),
        lambda p: p.shard_dir("train", "elite", "2026-13"),
        lambda p: p.shard_dir("train", "elite", "202609"),
        lambda p: p.raw_pgn("chesscom", "../etc", "2026-10"),
        lambda p: p.raw_pgn("chess/com", "carlsen", "2026-10"),
        lambda p: p.raw_pgn("chesscom", "a..b", "2026-10"),
        lambda p: p.shard_path("train", "elite", "2026-09", -1),
        lambda p: p.run_dir(".hidden"),
    ],
)
def test_invalid_partitions_are_rejected(tmp_path: Path, call: Callable[[Paths], Path]) -> None:
    with pytest.raises(ValueError):
        call(Paths(tmp_path))


def test_ensure_dirs_creates_the_working_tree(tmp_path: Path) -> None:
    p = Paths(tmp_path)
    p.ensure_dirs()
    for d in (p.raw, p.shards, p.checkpoints, p.best, p.runs):
        assert d.is_dir()


_HARDCODED = re.compile(
    r"(^|/)(data|models|runs|bench)/|state\.sqlite|registry\.json|stockfish\.(js|wasm)"
)


def _docstring_nodes(tree: ast.AST) -> set[int]:
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                ids.add(id(body[0].value))
    return ids


def test_no_project_paths_are_hardcoded_outside_paths_module() -> None:
    package = Path(manticore.__file__).resolve().parent
    offenders = []
    for path in sorted(package.rglob("*.py")):
        if path.name == "paths.py" and path.parent == package:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docstrings = _docstring_nodes(tree)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in docstrings
                and _HARDCODED.search(node.value)
            ):
                offenders.append(f"{path.relative_to(package)}:{node.lineno} {node.value!r}")
    assert offenders == []
