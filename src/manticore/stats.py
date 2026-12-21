"""``manticore stats``: what has been ingested so far, and the latest model metrics."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Sequence

from manticore.ingest.state import StateDB
from manticore.paths import Paths


def format_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    """Plain aligned table; numbers are right-aligned with thousands separators."""

    def cell(value: object) -> str:
        return f"{value:,}" if isinstance(value, int) else str(value)

    text = [[cell(v) for v in row] for row in rows]
    widths = [
        max(len(h), *(len(r[i]) for r in text)) if text else len(h) for i, h in enumerate(headers)
    ]
    numeric = [
        all(isinstance(row[i], int) for row in rows) and bool(rows) for i in range(len(headers))
    ]

    def line(values: Sequence[str]) -> str:
        parts = [
            v.rjust(w) if num else v.ljust(w)
            for v, w, num in zip(values, widths, numeric, strict=True)
        ]
        return "  ".join(parts).rstrip()

    return "\n".join([line(headers), *(line(r) for r in text)])


def collect(state: StateDB, recent_months: int = 12) -> str:
    """The stats report as text."""
    total, positions = state.query("SELECT COUNT(*), COALESCE(SUM(plies), 0) FROM games")[0]
    out = [f"games {total:,}   positions {positions:,}"]

    by_source = state.query(
        "SELECT source, COUNT(*), SUM(plies), MIN(date), MAX(date) FROM games "
        "GROUP BY source ORDER BY source"
    )
    out += [
        "",
        "by source",
        format_table(["source", "games", "positions", "first", "last"], by_source),
    ]

    players: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for ids, games, plies in state.query(
        "SELECT player_ids, COUNT(*), SUM(plies) FROM games "
        "WHERE player_ids != '' GROUP BY player_ids"
    ):
        for pid in ids.split(","):
            players[pid][0] += games
            players[pid][1] += plies
    rows = [[pid, g, p] for pid, (g, p) in sorted(players.items())]
    out += ["", "by elite player", format_table(["player", "games", "positions"], rows)]

    month_rows = state.query(
        "SELECT substr(date, 1, 7), source, COUNT(*) FROM games GROUP BY 1, 2 ORDER BY 1"
    )
    sources = sorted({r[1] for r in month_rows})
    table: dict[str, Counter[str]] = defaultdict(Counter)
    for month, source, games in month_rows:
        table[month][source] += games
    months = sorted(table)
    older = months[:-recent_months]
    rows = []
    if older:
        merged: Counter[str] = Counter()
        for m in older:
            merged.update(table[m])
        rows.append([f"<= {older[-1]}", *(merged[s] for s in sources), sum(merged.values())])
    for m in months[-recent_months:]:
        rows.append([m, *(table[m][s] for s in sources), sum(table[m].values())])
    out += ["", "games by month", format_table(["month", *sources, "total"], rows)]

    runs = state.query(
        "SELECT finished_at, source, added, duplicates, rejected, errors FROM ingest_runs "
        "ORDER BY id DESC LIMIT 8"
    )
    rows = []
    for finished, source, added, dups, rejected, errors in runs:
        top = ", ".join(f"{k} {v:,}" for k, v in list(json.loads(rejected).items())[:3])
        logged = json.loads(errors)
        error_count = logged["count"] if isinstance(logged, dict) else len(logged)
        rows.append([finished[:16].replace("T", " "), source, added, dups, error_count, top])
    out += [
        "",
        "recent ingest runs",
        format_table(["finished", "source", "added", "dups", "errors", "top rejections"], rows),
    ]
    return "\n".join(out)


def shard_summary(paths: Paths) -> str:
    """Positions per shard source and split, from the shard manifest."""
    if not paths.shard_manifest.exists():
        return "\nshards: none yet (run `manticore prep`)"
    manifest = json.loads(paths.shard_manifest.read_text(encoding="utf-8"))
    rows = []
    for source, by_split in sorted(manifest.get("sources", {}).items()):
        cells = [by_split.get(split, {}).get("positions", 0) for split in ("train", "val", "test")]
        splits = manifest.get("splits", {}).get(source, {})
        val, test = (",".join(splits.get(k) or []) or "-" for k in ("val", "test"))
        rows.append([source, *cells, val, test])
    headers = ["source", "train", "val", "test", "val months", "test months"]
    return "\nshards (positions)\n" + format_table(headers, rows)


def latest_run(paths: Paths) -> str:
    """The newest training run's last validation result."""
    runs = sorted(paths.runs.glob("*/metrics.jsonl"), key=lambda p: p.stat().st_mtime)
    runs = [p for p in runs if not p.parent.name.endswith("-smoke")]
    if not runs:
        return "\nlatest training run: none"
    rows = [json.loads(line) for line in runs[-1].read_text(encoding="utf-8").splitlines() if line]
    val = [r for r in rows if r.get("kind") == "val"]
    train = [r for r in rows if r.get("kind") == "train"]
    text = f"\nlatest training run: {runs[-1].parent.name}"
    if train:
        text += f", step {train[-1]['step']:,}, {train[-1]['positions_per_s']:,.0f} positions/s"
    if val:
        v = val[-1]
        text += f"\n  val top-1 {v['top1']:.4f}  top-3 {v['top3']:.4f}  at step {v['step']:,}"
        for source, m in v.get("by_source", {}).items():
            text += f"\n    {source:<13} top-1 {m['top1']:.4f}  ({m['positions']:,} positions)"
    return text


def report(paths: Paths) -> str:
    sections = []
    if paths.state_db.exists():
        with StateDB(paths.state_db) as state:
            sections.append(collect(state))
    else:
        sections.append("no ingest state yet (run `manticore ingest`)")
    sections.append(shard_summary(paths))
    sections.append(latest_run(paths))
    sections.append(model_summary(paths))
    return "\n".join(sections)


def model_summary(paths: Paths) -> str:
    """The promoted models, newest last, and the last cycle's outcome."""
    from manticore.registry import load_registry

    registry = load_registry(paths)
    if not registry.versions:
        return "\npromoted models: none yet (`manticore promote --model PATH` makes the first)"
    rows = []
    for e in registry.versions:
        test = (e.get("metrics") or {}).get("test") or {}
        val = (e.get("metrics") or {}).get("val") or {}
        top1 = test.get("top1", val.get("top1"))
        rows.append(
            [
                e["name"] + (" (best)" if e["name"] == registry.best else ""),
                e.get("parent") or "-",
                e.get("kind", "-"),
                e.get("created_at", "-"),
                "-" if top1 is None else f"{top1:.4f} ({'test' if 'top1' in test else 'val'})",
                e.get("source", "-"),
            ]
        )
    headers = ["version", "parent", "kind", "promoted", "top-1", "from"]
    text = "\npromoted models\n" + format_table(headers, rows)
    if paths.cycle_history.exists():
        lines = paths.cycle_history.read_text(encoding="utf-8").splitlines()
        if lines:
            last = json.loads(lines[-1])
            text += f"\nlast cycle: {last.get('summary') or last.get('status')}"
    return text
