"""Training code must never touch the benchmark engine or any search code.

Every training label has to come from a human game. So the packages that fetch, encode or
learn from data (ingest, prep, model, train) may not import the Stockfish launcher, our own
search/UCI engine, or python-chess's engine module, and may not even mention Stockfish.
Our own engine package must not use the benchmark either: its moves come from the network.

One deliberate exception (agreed 2026-12-02): Stockfish value labels. ``prep/sflabel.py``
may run a native Stockfish to score positions, and the files that feed those scores to the
value head may name it. Policy targets stay human moves.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import humannet

PACKAGE_DIR = Path(humannet.__file__).resolve().parent
TRAINING_PACKAGES = ("ingest", "prep", "model", "train")
FORBIDDEN_MODULES = ("humannet.eval", "humannet.engine", "chess.engine")
ENGINE_FORBIDDEN = ("humannet.eval", "chess.engine")
# value-label exception: file (relative to the package) -> modules it may import anyway
VALUE_LABEL_FILES = {
    "prep/sflabel.py": ("chess.engine",),
    "train/sfdata.py": (),
    "train/train.py": (),
    "train/metrics.py": (),
}


def _module_name(path: Path, package_dir: Path) -> str:
    parts = list(path.relative_to(package_dir.parent).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _imports(tree: ast.AST, module: str, is_package: bool) -> list[tuple[int, str]]:
    """(line, absolute module name) for every import, with relative imports resolved."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [(node.lineno, alias.name) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = module.split(".") if is_package else module.split(".")[:-1]
                base = base[: len(base) - (node.level - 1)]
                target = ".".join(base + ([node.module] if node.module else []))
            else:
                target = node.module or ""
            found.append((node.lineno, target))
            found += [(node.lineno, f"{target}.{alias.name}") for alias in node.names]
    return found


def _is_forbidden(name: str, forbidden: tuple[str, ...]) -> bool:
    return any(name == m or name.startswith(m + ".") for m in forbidden)


def find_violations(
    package_dir: Path,
    packages: tuple[str, ...] = TRAINING_PACKAGES,
    forbidden: tuple[str, ...] = FORBIDDEN_MODULES,
    exceptions: dict[str, tuple[str, ...]] | None = None,
) -> list[str]:
    """Describe every forbidden import or Stockfish mention in the given sub-packages,
    except what ``exceptions`` (file -> allowed modules) permits."""
    exceptions = exceptions or {}
    problems = []
    for pkg in packages:
        for path in sorted((package_dir / pkg).rglob("*.py")):
            source = path.read_text(encoding="utf-8")
            rel = path.relative_to(package_dir.parent)
            key = path.relative_to(package_dir).as_posix()
            allowed = exceptions.get(key, ())
            module = _module_name(path, package_dir)
            for lineno, name in _imports(ast.parse(source), module, path.name == "__init__.py"):
                if _is_forbidden(name, forbidden) and not _is_forbidden(name, allowed):
                    problems.append(f"{rel}:{lineno} imports {name}")
            for lineno, line in enumerate(source.splitlines(), start=1):
                if "stockfish" in line.lower() and key not in exceptions:
                    problems.append(f"{rel}:{lineno} mentions Stockfish")
    return problems


def test_training_code_has_no_engine_imports() -> None:
    assert find_violations(PACKAGE_DIR, exceptions=VALUE_LABEL_FILES) == []


def test_value_label_exception_is_narrow() -> None:
    """Only the labeller may start an engine; it never imports our search or the bench."""
    problems = find_violations(PACKAGE_DIR)
    files = {p.split(":")[0].removeprefix("humannet/") for p in problems}
    assert files <= set(VALUE_LABEL_FILES)
    assert not any("humannet.eval" in p or "humannet.engine" in p for p in problems)


def test_engine_does_not_use_the_benchmark() -> None:
    assert find_violations(PACKAGE_DIR, ("engine",), ENGINE_FORBIDDEN) == []


def test_training_modules_do_not_load_eval_or_engine_transitively() -> None:
    modules = sorted(
        {
            _module_name(path, PACKAGE_DIR)
            for pkg in TRAINING_PACKAGES
            for path in (PACKAGE_DIR / pkg).rglob("*.py")
        }
    )
    code = (
        "import importlib, sys\n"
        f"for name in {modules!r}:\n"
        "    importlib.import_module(name)\n"
        "print('\\n'.join(sorted(n for n in sys.modules\n"
        "                 if n.startswith(('humannet.eval', 'humannet.engine')))))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == ""


def test_guard_catches_planted_violations(tmp_path: Path) -> None:
    pkg = tmp_path / "humannet"
    train = pkg / "train"
    train.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (train / "__init__.py").write_text("from ..eval import gate\n")
    samples = {
        "absolute.py": "from humannet.eval import bench\n",
        "relative.py": "from ..eval.bench import open_bench_engine\n",
        "pychess.py": "import chess.engine\n",
        "pychess_from.py": "from chess import engine\n",
        "search.py": "from humannet.engine.mcts import search\n",
        "mention.py": "OPPONENT = 'Stockfish'\n",
        "clean.py": "import chess\nimport chess.pgn\nfrom humannet.config import load_config\n"
        "from .loop import step\n",
    }
    for name, body in samples.items():
        (train / name).write_text(body)
    flagged = {p.split(":")[0].rsplit("/", 1)[-1] for p in find_violations(pkg, ("train",))}
    assert flagged == {
        "__init__.py",
        "absolute.py",
        "relative.py",
        "pychess.py",
        "pychess_from.py",
        "search.py",
        "mention.py",
    }
