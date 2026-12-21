"""Small helpers shared by the evaluation commands: model lookup, run folders, reports."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from manticore.paths import Paths


def resolve_model(paths: Paths, path: Path | None) -> Path:
    """``path`` if given, else the default model (see :meth:`Paths.default_model`)."""
    model = path or paths.default_model()
    if model is None:
        raise FileNotFoundError("no model found; train one or pass --model PATH")
    if not Path(model).is_file():
        raise FileNotFoundError(f"model file not found: {model}")
    return Path(model)


def new_run_dir(paths: Paths, kind: str, run_id: str | None = None) -> Path:
    """``runs/<run_id>``, by default ``runs/<kind>-<UTC timestamp>``."""
    run_id = run_id or f"{kind}-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}"
    run_dir = paths.run_dir(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, default=_plain), encoding="utf-8")


def _plain(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"cannot serialise {type(value).__name__}")


def pct(value: float | None, digits: int = 1) -> str:
    return "-" if value is None or math.isnan(value) else f"{100 * value:.{digits}f}%"


def signed(value: float | None, digits: int = 0) -> str:
    if value is None or math.isnan(value):
        return "-"
    if math.isinf(value):
        return "+inf" if value > 0 else "-inf"
    return f"{value:+.{digits}f}"


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    """A GitHub-style table; numbers are right-aligned."""

    def cell(v: object) -> str:
        return f"{v:,}" if isinstance(v, int) and not isinstance(v, bool) else str(v)

    text = [[cell(v) for v in row] for row in rows]
    widths = [max([len(h)] + [len(r[i]) for r in text]) for i, h in enumerate(headers)]
    numeric = [
        bool(rows) and all(isinstance(r[i], int | float) for r in rows) for i in range(len(headers))
    ]

    def line(values: Sequence[str]) -> str:
        cells = [
            v.rjust(w) if num else v.ljust(w)
            for v, w, num in zip(values, widths, numeric, strict=True)
        ]
        return "| " + " | ".join(cells) + " |"

    dashes = [
        "-" * (w + 1) + ":" if num else "-" * (w + 2)
        for w, num in zip(widths, numeric, strict=True)
    ]
    rule = "|" + "|".join(dashes) + "|"
    return "\n".join([line(list(headers)), rule, *(line(r) for r in text)])
