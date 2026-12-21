"""Move-match accuracy: how often the network picks the move the human actually played.

Top-1 and top-3 on the held-out ``test`` split, overall and by source, player, rating band
and game phase (see :mod:`manticore.eval.testdata`). Two settings:

- policy only (nodes = 1): every test position, or ``eval.max_positions`` per source,
  scored with the player id it was played with. Positions of elite players are scored a
  second time as the generic player (id 0), which shows what the player embeddings add.
- with search: ``eval.search_positions`` positions spread evenly over the sources, each
  searched from scratch with ``search.nodes``; moves are ranked by visits. The policy's
  answer on the same positions is reported next to it, so the two compare like for like.

The pass over the test split also gives the value-head calibration report, which is
written next to this one (see :mod:`manticore.eval.calibration`).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from manticore.config import Config, load_players, resolve_device
from manticore.eval.common import markdown_table, pct, write_json
from manticore.eval.testdata import (
    PHASES,
    RATING_BANDS,
    Predictions,
    game_phase,
    non_pawn_material,
    predict,
    rating_band,
    split_items,
)
from manticore.model.checkpoint import is_trusted, load_model
from manticore.paths import Paths
from manticore.prep.encode import record_to_board
from manticore.prep.moves import move_to_index
from manticore.prep.shards import SOURCE_IDS, load_shard

SOURCE_NAMES = {i: name for name, i in SOURCE_IDS.items()}


def accuracy(pred: Predictions) -> dict[str, float]:
    return {
        "positions": len(pred),
        "top1": float(pred.top1.mean()) if len(pred) else math.nan,
        "top3": float(pred.top3.mean()) if len(pred) else math.nan,
        "policy_loss": float(pred.nll.mean()) if len(pred) else math.nan,
    }


def grouped(pred: Predictions, keys: np.ndarray, names: Mapping[int, str]) -> dict[str, dict]:
    """Accuracy per group, groups in key order."""
    return {
        names.get(int(k), str(int(k))): accuracy(pred.subset(keys == k)) for k in np.unique(keys)
    }


def summarise(pred: Predictions, players: Mapping[int, str]) -> dict[str, Any]:
    names = {0: "generic", **players}
    return {
        **accuracy(pred),
        "by_source": grouped(pred, pred.source, SOURCE_NAMES),
        "by_player": grouped(pred, pred.player, names),
        "by_rating": grouped(pred, rating_band(pred.rating), dict(enumerate(RATING_BANDS))),
        "by_phase": grouped(pred, pred.phase, dict(enumerate(PHASES))),
    }


def embedding_effect(
    own: Predictions, generic: Predictions, players: Mapping[int, str]
) -> dict[str, dict]:
    """Top-1/top-3 of elite players' positions with their own id and as generic."""
    out = {}
    for index in np.unique(own.player):
        mask = own.player == index
        out[players.get(int(index), str(int(index)))] = {
            "positions": int(mask.sum()),
            "top1_own": float(own.top1[mask].mean()),
            "top1_generic": float(generic.top1[mask].mean()),
            "top3_own": float(own.top3[mask].mean()),
            "top3_generic": float(generic.top3[mask].mean()),
        }
    return out


def _load_records(items: list) -> np.ndarray:
    records = []
    for item in items:
        shard = load_shard(item.path)
        records.append(shard.records if item.rows is None else shard.records[item.rows])
    return np.concatenate(records)


def search_sample(
    cfg: Config,
    paths: Paths,
    model_path: Path,
    count: int,
    nodes: int,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Search ``count`` test positions (spread evenly over sources) and score the moves."""
    from manticore.engine.evaluator import Evaluator
    from manticore.engine.mcts import SearchLimits
    from manticore.engine.native import make_search

    present = {item.source for item in split_items(paths)}
    per_source = math.ceil(count / len(present))
    records = _load_records(split_items(paths, per_source, cfg.seed + 1))
    device = resolve_device(cfg.device)
    model, _ = load_model(model_path, device, safe=not is_trusted(model_path, paths))
    evaluator = Evaluator(
        model,
        device,
        batch_size=cfg.search.batch,
        cache_size=cfg.search.cache_size,
        backend=cfg.search.backend,
        precision=cfg.search.precision,
    )
    evaluator.warm_up()
    mcts = make_search(evaluator, cfg.search)
    hits = np.zeros((len(records), 4), dtype=bool)  # search top1/top3, policy top1/top3
    started = time.monotonic()
    playouts = 0
    for i, rec in enumerate(records):
        board = record_to_board(rec)
        played = int(rec["move"])
        mcts.reset()
        result = mcts.search(board, SearchLimits(nodes=nodes))
        playouts += result.playouts
        by_visits = [move_to_index(board, line.move) for line in result.lines[:3]]
        by_prior = sorted(result.lines, key=lambda line: line.prior, reverse=True)[:3]
        by_prior_idx = [move_to_index(board, line.move) for line in by_prior]
        hits[i] = (
            by_visits[:1] == [played],
            played in by_visits,
            by_prior_idx[:1] == [played],
            played in by_prior_idx,
        )
        if (i + 1) % 250 == 0 or i + 1 == len(records):
            rate = playouts / (time.monotonic() - started)
            log(
                f"search move-match: {i + 1}/{len(records)} positions, "
                f"top-1 {hits[: i + 1, 0].mean():.3f}, {rate:,.0f} nodes/s"
            )
    phase = game_phase(records["ply"].astype(np.int32), non_pawn_material(records["pieces"]))

    def describe(mask: np.ndarray) -> dict[str, float]:
        h = hits[mask]
        return {
            "positions": int(mask.sum()),
            "search_top1": float(h[:, 0].mean()),
            "search_top3": float(h[:, 1].mean()),
            "policy_top1": float(h[:, 2].mean()),
            "policy_top3": float(h[:, 3].mean()),
        }

    every = np.ones(len(records), dtype=bool)
    return {
        "nodes": nodes,
        **describe(every),
        "seconds": round(time.monotonic() - started, 1),
        "by_source": {
            SOURCE_NAMES[s]: describe(records["source"] == s) for s in np.unique(records["source"])
        },
        "by_phase": {PHASES[p]: describe(phase == p) for p in np.unique(phase)},
    }


def run_move_match(
    cfg: Config,
    paths: Paths,
    model_path: Path,
    *,
    run_dir: Path,
    max_positions: int,
    search_positions: int,
    nodes: int,
    workers: int = 2,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Write ``move_match.{json,md}`` (and the calibration report) into ``run_dir``."""
    from manticore.eval import calibration

    device = resolve_device(cfg.device)
    model, payload = load_model(model_path, device, safe=not is_trusted(model_path, paths))
    players = {p.index: p.player_id for p in load_players(paths=paths)}
    items = split_items(paths, max_positions, cfg.seed)
    last = [0.0]

    def progress(seen: int, seconds: float) -> None:
        if seconds - last[0] >= 30:
            last[0] = seconds
            log(f"policy move-match: {seen:,} positions, {seen / seconds:,.0f}/s")

    started = time.monotonic()
    pred = predict(
        model, device, items, batch_size=cfg.eval.batch_size, workers=workers, progress=progress
    )
    log(f"policy move-match: {len(pred):,} positions in {time.monotonic() - started:.0f}s")
    summary: dict[str, Any] = {
        "model": str(model_path),
        "model_step": payload.get("step"),
        "split": "test",
        "max_positions_per_source": max_positions,
        "policy": summarise(pred, players),
    }
    elite_items = [i for i in items if i.source == "elite"]
    if elite_items:
        own = predict(model, device, elite_items, batch_size=cfg.eval.batch_size, workers=workers)
        generic = predict(
            model,
            device,
            elite_items,
            batch_size=cfg.eval.batch_size,
            workers=workers,
            player_override=0,
        )
        named = own.player != 0
        summary["embedding"] = embedding_effect(own.subset(named), generic.subset(named), players)
    if search_positions:
        summary["search"] = search_sample(cfg, paths, model_path, search_positions, nodes, log)
    write_json(run_dir / "move_match.json", summary)
    (run_dir / "move_match.md").write_text(format_report(summary), encoding="utf-8")
    calibration.write_reports(calibration.summarise(pred), run_dir, str(model_path))
    return summary


def _rows(groups: Mapping[str, Mapping[str, float]]) -> list[list[object]]:
    return [
        [name, g["positions"], pct(g["top1"]), pct(g["top3"]), f"{g['policy_loss']:.3f}"]
        for name, g in groups.items()
    ]


def format_report(summary: Mapping[str, Any]) -> str:
    """Markdown version of a move-match summary."""
    p = summary["policy"]
    headers = ["group", "positions", "top-1", "top-3", "policy loss"]
    parts = [
        "# Move-match on the test split",
        "",
        f"Model `{summary['model']}` (step {summary.get('model_step')}).",
        "",
        "## Policy only (nodes = 1)",
        "",
        f"{p['positions']:,} positions: top-1 **{pct(p['top1'])}**, top-3 **{pct(p['top3'])}**,"
        f" policy loss {p['policy_loss']:.3f}.",
    ]
    for title, key in (
        ("By source", "by_source"),
        ("By player", "by_player"),
        ("By rating band", "by_rating"),
        ("By game phase", "by_phase"),
    ):
        parts += ["", f"### {title}", "", markdown_table(headers, _rows(p[key]))]
    if "embedding" in summary:
        rows = [
            [
                name,
                e["positions"],
                pct(e["top1_own"]),
                pct(e["top1_generic"]),
                f"{100 * (e['top1_own'] - e['top1_generic']):+.1f}",
                pct(e["top3_own"]),
                pct(e["top3_generic"]),
            ]
            for name, e in summary["embedding"].items()
        ]
        parts += [
            "",
            "### Player embeddings (elite positions, own id vs generic id 0)",
            "",
            markdown_table(
                [
                    "player",
                    "positions",
                    "top-1 own",
                    "top-1 generic",
                    "pp",
                    "top-3 own",
                    "top-3 generic",
                ],
                rows,
            ),
        ]
    if "search" in summary:
        s = summary["search"]
        sh = ["group", "positions", "search top-1", "policy top-1", "search top-3", "policy top-3"]

        def srow(name: str, g: Mapping[str, float]) -> list[object]:
            return [
                name,
                g["positions"],
                pct(g["search_top1"]),
                pct(g["policy_top1"]),
                pct(g["search_top3"]),
                pct(g["policy_top3"]),
            ]

        rows = [srow("all", s)] + [srow(k, v) for k, v in s["by_source"].items()]
        rows += [srow(k, v) for k, v in s["by_phase"].items()]
        parts += [
            "",
            f"## With search ({s['nodes']} nodes, moves ranked by visits)",
            "",
            markdown_table(sh, rows),
        ]
    return "\n".join(parts) + "\n"
