"""Rough rating from matches against the benchmark engine at several strength levels.

The benchmark (Stockfish 19 WASM in ``bench/``, an opponent only) plays with
``UCI_LimitStrength`` at each ``UCI_Elo`` level; both engines get the same fixed time per
move, and every level uses the same openings. The rating is the single Elo that best
explains all the results (maximum likelihood, draws as half points), with a 95% interval.

Stockfish calibrates ``UCI_Elo`` against computer engines at a slower time control (CCRL
40/4 anchored), so the result is on that scale at this time control: a rough guide, not a
FIDE or lichess rating.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from manticore.config import Config
from manticore.eval.common import markdown_table, pct, signed, write_json
from manticore.eval.match import Adjudication, EngineSpec, MatchResult, bench_spec, run_match
from manticore.eval.openings import Opening
from manticore.eval.sprt import elo_from_score, expected_score
from manticore.paths import Paths

LN10_400 = math.log(10) / 400


def estimate_rating(levels: Sequence[tuple[float, float, int]]) -> tuple[float, float, float]:
    """``(rating, low, high)`` from ``(opponent elo, points, games)`` per level.

    One virtual draw against the mean level keeps the estimate finite when every game was
    won or lost.
    """
    items = [(float(e), float(p), int(n)) for e, p, n in levels if n]
    if not items:
        raise ValueError("no games to rate")
    mean = sum(e for e, _, _ in items) / len(items)
    items.append((mean, 0.5, 1))

    def gradient(r: float) -> float:
        return sum(p - n * expected_score(r - e) for e, p, n in items)

    lo, hi = mean - 4000.0, mean + 4000.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if gradient(mid) > 0:
            lo = mid
        else:
            hi = mid
    rating = (lo + hi) / 2
    info = 0.0
    for e, _, n in items:
        p = expected_score(rating - e)
        info += n * p * (1 - p)
    half = 1.959964 / (LN10_400 * math.sqrt(info))
    return rating, rating - half, rating + half


def run_ladder(
    candidate: EngineSpec,
    cfg: Config,
    paths: Paths,
    *,
    elos: Sequence[int],
    games: int,
    movetime_ms: int,
    openings: Sequence[Opening],
    out_dir: Path,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Play every level and write ``ladder.{json,md}``; returns the summary."""
    rules = Adjudication.from_config(cfg.eval)
    results: list[tuple[int, MatchResult]] = []
    for elo in elos:
        opponent = bench_spec(paths, cfg.bench, movetime_ms=movetime_ms, elo=elo)
        match = run_match(
            candidate,
            opponent,
            openings,
            games=games,
            out_dir=out_dir,
            name=f"ladder-{elo}",
            rules=rules,
            log=log,
        )
        results.append((elo, match))
        log(f"level {elo}: {match.wins}W {match.draws}D {match.losses}L")
    rating, low, high = estimate_rating([(e, m.points, len(m.games)) for e, m in results])
    levels = []
    for elo, m in results:
        score = m.points / len(m.games)
        levels.append(
            {
                "level": elo,
                **m.summary(),
                "performance": elo + elo_from_score(score) if 0 < score < 1 else None,
            }
        )
    summary = {
        "candidate": candidate.name,
        "settings": candidate.describe(),
        "movetime_ms": movetime_ms,
        "games_per_level": games,
        "rating": rating,
        "rating_low": low,
        "rating_high": high,
        "illegal_moves": sum(sum(m.illegal_moves.values()) for _, m in results),
        "levels": levels,
    }
    write_json(out_dir / "ladder.json", summary)
    (out_dir / "ladder.md").write_text(format_report(summary), encoding="utf-8")
    return summary


def format_report(summary: dict[str, Any]) -> str:
    rows = [
        [
            str(lv["level"]),
            lv["games"],
            f"{lv['wins']}/{lv['draws']}/{lv['losses']}",
            pct(lv["score"]),
            f"{signed(lv['elo'])} ({signed(lv['elo_low'])} to {signed(lv['elo_high'])})",
            "-" if lv["performance"] is None else f"{lv['performance']:.0f}",
        ]
        for lv in summary["levels"]
    ]
    headers = ["level", "games", "W/D/L", "score", "Elo vs level (95%)", "performance"]
    return (
        "\n".join(
            [
                "# Benchmark ladder",
                "",
                f"{summary['candidate']} ({summary['settings']}) against the benchmark engine "
                f"at {summary['movetime_ms']} ms per move, {summary['games_per_level']} games "
                "per level in colour-swapped pairs.",
                "",
                markdown_table(headers, rows),
                "",
                f"Estimated rating: **{summary['rating']:.0f}** (95% interval "
                f"{summary['rating_low']:.0f} to {summary['rating_high']:.0f}) on the "
                "benchmark's UCI_Elo scale at this time control. Illegal moves: "
                f"{summary['illegal_moves']}.",
            ]
        )
        + "\n"
    )
