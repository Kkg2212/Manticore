"""Promote or reject a candidate network against the current best.

The candidate has to pass three checks, cheapest first; once one fails the rest are skipped
(the SPRT match alone can take hours):

1. sanity: every weight is finite, the outputs are finite on real test positions, and the
   UCI engine running the candidate answers with a legal move in ``gate.smoke_positions``
   random positions.
2. move-match on the ``test`` split (both networks on the same positions, in one pass): no
   source's top-1 may drop more than ``gate.max_regression_pp`` points, and top-1 must go
   up overall or on the elite set.
3. SPRT against the current best (``gate.sprt``, both engines at ``gate.movetime_ms`` per
   move, paired openings from held-out games). Only H1 (the candidate is stronger) passes;
   H0 and an inconclusive result after ``max_games`` both reject.

The report goes to ``gate.json`` and ``gate.md`` in the run folder, the SPRT games to
``matches/sprt.pgn``.
"""

from __future__ import annotations

import math
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import chess
import chess.engine
import numpy as np
import torch

from humannet.config import Config, load_players, resolve_device
from humannet.eval import calibration
from humannet.eval.common import markdown_table, pct, signed, write_json
from humannet.eval.match import Adjudication, humannet_spec, run_match
from humannet.eval.move_match import SOURCE_NAMES, summarise
from humannet.eval.openings import select_openings
from humannet.eval.sprt import SPRT, bounds
from humannet.eval.testdata import Predictions, predict_models, split_items
from humannet.model.checkpoint import is_trusted, load_model
from humannet.model.export import parity_inputs, random_positions, torch_outputs
from humannet.model.net import HumanNet
from humannet.paths import Paths

ELITE = "elite"


@dataclass
class Check:
    """Outcome of one gate check."""

    name: str
    passed: bool = False
    skipped: bool = False
    reasons: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)
    seconds: float = 0.0

    @property
    def status(self) -> str:
        return "skipped" if self.skipped else ("pass" if self.passed else "fail")


def nonfinite_tensors(model: HumanNet) -> list[str]:
    """Names of weights or buffers holding NaN or infinity."""
    return [
        name
        for name, value in model.state_dict().items()
        if value.is_floating_point() and not bool(torch.isfinite(value).all())
    ]


def legality_smoke(
    model_path: Path,
    *,
    positions: int,
    nodes: int,
    seed: int,
    engine_args: Sequence[str] = (),
) -> dict[str, Any]:
    """Ask the UCI engine (running ``model_path``) for a move in random legal positions."""
    command = [sys.executable, "-m", "humannet.engine.uci", "--model", str(model_path)]
    command += list(engine_args)
    boards = random_positions(positions, seed)
    problems: list[str] = []
    engine: chess.engine.SimpleEngine | None = None
    try:
        for i, board in enumerate(boards):
            try:
                if engine is None:
                    engine = chess.engine.SimpleEngine.popen_uci(command, timeout=120)
                played = engine.play(board, chess.engine.Limit(nodes=nodes))
                if played.move is None or played.move not in board.legal_moves:
                    problems.append(f"position {i} ({board.fen()}): illegal move {played.move}")
            except (chess.engine.EngineError, chess.engine.EngineTerminatedError) as exc:
                problems.append(f"position {i} ({board.fen()}): {exc}")
                if engine is not None:
                    engine.close()
                engine = None
            except TimeoutError:
                problems.append(f"position {i} ({board.fen()}): no answer in time")
                if engine is not None:
                    engine.close()
                engine = None
    finally:
        if engine is not None:
            try:
                engine.quit()
            except Exception:
                engine.close()
    return {
        "positions": len(boards),
        "nodes": nodes,
        "legal": len(boards) - len(problems),
        "problems": problems,
    }


def sanity_check(
    cfg: Config,
    paths: Paths,
    model_path: Path,
    *,
    engine_args: Sequence[str] = (),
) -> Check:
    check = Check("sanity")
    started = time.monotonic()
    model, _ = load_model(model_path, safe=not is_trusted(model_path, paths))
    bad = nonfinite_tensors(model)
    if bad:
        check.reasons.append(f"non-finite weights in {', '.join(bad[:5])}")
    inputs = parity_inputs(model, cfg.gate.parity_positions, cfg.seed, paths)
    policy, value = torch_outputs(model, inputs)
    finite = bool(np.isfinite(policy).all() and np.isfinite(value).all())
    if not finite:
        check.reasons.append(f"non-finite outputs on {len(inputs.planes)} positions")
    smoke: dict[str, Any] = {"positions": 0, "nodes": 0, "legal": 0, "problems": []}
    if not check.reasons:  # a broken network can't play; no point starting the engine
        smoke = legality_smoke(
            model_path,
            positions=cfg.gate.smoke_positions,
            nodes=cfg.gate.smoke_nodes,
            seed=cfg.seed,
            engine_args=engine_args,
        )
    if smoke["problems"]:
        check.reasons.append(
            f"legality smoke test: {len(smoke['problems'])} of {smoke['positions']} failed"
        )
    check.details = {
        "nonfinite_tensors": bad,
        "outputs_finite": finite,
        "output_positions": len(inputs.planes),
        "output_positions_from": inputs.source,
        "smoke": smoke,
    }
    check.passed = not check.reasons
    check.seconds = round(time.monotonic() - started, 1)
    return check


def _row(cand: Predictions, base: Predictions, mask: np.ndarray | None = None) -> dict[str, float]:
    if mask is not None:
        cand, base = cand.subset(mask), base.subset(mask)
    n = len(cand)
    diff = cand.top1.astype(np.float64) - base.top1.astype(np.float64)
    return {
        "positions": n,
        "baseline_top1": float(base.top1.mean()),
        "candidate_top1": float(cand.top1.mean()),
        "delta_pp": 100 * float(diff.mean()),
        # paired standard error of the change: both networks see the same positions
        "se_pp": 100 * float(diff.std() / math.sqrt(n)) if n > 1 else math.nan,
        "baseline_top3": float(base.top3.mean()),
        "candidate_top3": float(cand.top3.mean()),
        "baseline_policy_loss": float(base.nll.mean()),
        "candidate_policy_loss": float(cand.nll.mean()),
    }


def compare_move_match(cand: Predictions, base: Predictions, max_regression_pp: float) -> Check:
    """Gate rule 2 on predictions of both networks for the same test positions."""
    check = Check("move-match")
    overall = _row(cand, base)
    by_source = {
        SOURCE_NAMES.get(int(s), str(int(s))): _row(cand, base, cand.source == s)
        for s in np.unique(cand.source)
    }
    for name, row in by_source.items():
        if row["delta_pp"] < -max_regression_pp - 1e-9:
            check.reasons.append(
                f"{name} top-1 down {-row['delta_pp']:.2f} pp (limit {max_regression_pp:g})"
            )
    elite = by_source.get(ELITE)
    improved = overall["delta_pp"] > 0 or (elite is not None and elite["delta_pp"] > 0)
    if not improved:
        where = "overall or on the elite set" if elite is not None else "overall"
        check.reasons.append(f"top-1 did not improve {where}")
    check.details = {
        "overall": overall,
        "by_source": by_source,
        "max_regression_pp": max_regression_pp,
        "baseline_brier": calibration.calibration(base.wdl, base.result)["brier"],
        "candidate_brier": calibration.calibration(cand.wdl, cand.result)["brier"],
    }
    check.passed = not check.reasons
    return check


def lean_metrics(summary: Mapping[str, Any]) -> dict[str, Any]:
    """The parts of a move-match summary worth keeping in the registry."""

    def short(m: Mapping[str, Any]) -> dict[str, Any]:
        return {k: m[k] for k in ("positions", "top1", "top3", "policy_loss")}

    return {
        **short(summary),
        "by_source": {k: short(v) for k, v in summary["by_source"].items()},
        "by_player": {k: short(v) for k, v in summary["by_player"].items()},
    }


def move_match_check(
    cfg: Config,
    paths: Paths,
    candidate: Path,
    baseline: Path,
    *,
    workers: int = 3,
    log: Callable[[str], None] = print,
) -> tuple[Check, dict[str, Any]]:
    """Gate rule 2. Also returns the candidate's own move-match summary."""
    started = time.monotonic()
    device = resolve_device(cfg.device)
    cand_model, _ = load_model(candidate, device, safe=not is_trusted(candidate, paths))
    base_model, _ = load_model(baseline, device, safe=not is_trusted(baseline, paths))
    items = split_items(paths, cfg.gate.max_positions, cfg.seed)
    last = [0.0]

    def progress(seen: int, seconds: float) -> None:
        if seconds - last[0] >= 60:
            last[0] = seconds
            log(f"gate move-match: {seen:,} positions, {seen / seconds:,.0f}/s")

    cand, base = predict_models(
        [cand_model, base_model],
        device,
        items,
        batch_size=cfg.eval.batch_size,
        workers=workers,
        progress=progress,
    )
    check = compare_move_match(cand, base, cfg.gate.max_regression_pp)
    check.seconds = round(time.monotonic() - started, 1)
    players = {p.index: p.player_id for p in load_players(paths=paths)}
    metrics = lean_metrics(summarise(cand, players))
    metrics["brier"] = check.details["candidate_brier"]
    return check, metrics


def sprt_check(
    cfg: Config,
    paths: Paths,
    candidate: Path,
    baseline: Path,
    run_dir: Path,
    *,
    baseline_name: str = "Best",
    engine_args: Sequence[str] = (),
    log: Callable[[str], None] = print,
) -> Check:
    """Gate rule 3: a match against the current best that stops once the SPRT decides."""
    check = Check("sprt")
    started = time.monotonic()
    test = SPRT(**asdict(cfg.gate.sprt))
    games = test.max_games + test.max_games % 2
    ev = cfg.eval
    openings = select_openings(
        paths,
        games // 2,
        seed=cfg.seed,
        min_plies=ev.opening_min_plies,
        max_plies=ev.opening_max_plies,
    )
    movetime = cfg.gate.movetime_ms
    # no opening book: the gate compares networks, and a shared book would hide differences
    ours = humannet_spec(
        candidate, name="Candidate", movetime_ms=movetime, extra_args=engine_args, book=False
    )
    theirs = humannet_spec(
        baseline, name=baseline_name, movetime_ms=movetime, extra_args=engine_args, book=False
    )
    match = run_match(
        ours,
        theirs,
        openings,
        games=games,
        out_dir=run_dir,
        name="sprt",
        rules=Adjudication.from_config(ev),
        sprt=test,
        log=log,
    )
    s = match.summary()
    lower, upper = bounds(test.alpha, test.beta)
    s.update(lower_bound=lower, upper_bound=upper, movetime_ms=movetime, **asdict(test))
    if match.sprt != "H1":
        verdict = {
            "H0": "H0 accepted (not stronger than the current best)",
            "inconclusive": f"inconclusive after {len(match.games)} games",
        }.get(match.sprt or "", f"stopped without a decision ({match.sprt})")
        check.reasons.append(f"SPRT {verdict}")
    if s["illegal_moves"].get("Candidate") or s["crashes"].get("Candidate"):
        check.reasons.append("the candidate made illegal moves or crashed during the match")
    check.details = s
    check.passed = not check.reasons
    check.seconds = round(time.monotonic() - started, 1)
    return check


@dataclass
class GateReport:
    candidate: str
    baseline: str
    baseline_name: str
    checks: list[Check]
    seconds: float = 0.0
    candidate_metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(c.passed for c in self.checks)

    @property
    def reasons(self) -> list[str]:
        return [r for c in self.checks for r in c.reasons]

    def check(self, name: str) -> Check | None:
        return next((c for c in self.checks if c.name == name), None)

    def to_json(self) -> dict[str, Any]:
        return {
            "candidate": self.candidate,
            "baseline": self.baseline,
            "baseline_name": self.baseline_name,
            "passed": self.passed,
            "reasons": self.reasons,
            "seconds": self.seconds,
            "checks": [{**asdict(c), "status": c.status} for c in self.checks],
            "candidate_metrics": self.candidate_metrics,
        }

    def summary(self) -> str:
        """One sentence for logs and the cycle summary."""
        parts = []
        mm = self.check("move-match")
        if mm and mm.details:
            o = mm.details["overall"]
            text = f"move-match {o['delta_pp']:+.2f} pp top-1 overall"
            elite = mm.details["by_source"].get(ELITE)
            if elite:
                text += f" ({elite['delta_pp']:+.2f} elite)"
            parts.append(text)
        sp = self.check("sprt")
        if sp and sp.details:
            d = sp.details
            parts.append(
                f"SPRT {d['sprt']} after {d['games']} games (+{d['wins']} ={d['draws']} "
                f"-{d['losses']}, Elo {signed(d['elo'])} [{signed(d['elo_low'])}, "
                f"{signed(d['elo_high'])}])"
            )
        verdict = "passed" if self.passed else "failed: " + "; ".join(self.reasons)
        return "gate " + verdict + (" | " + ", ".join(parts) if parts else "")


def run_gate(
    cfg: Config,
    paths: Paths,
    candidate: Path,
    baseline: Path,
    run_dir: Path,
    *,
    baseline_name: str = "Best",
    engine_args: Sequence[str] = (),
    workers: int = 3,
    log: Callable[[str], None] = print,
) -> GateReport:
    """Run every check (stopping at the first failure) and write ``gate.{json,md}``."""
    started = time.monotonic()
    report = GateReport(str(candidate), str(baseline), baseline_name, [])
    log(f"gate: sanity checks on {candidate}")
    sanity = sanity_check(cfg, paths, candidate, engine_args=engine_args)
    report.checks.append(sanity)
    if sanity.passed:
        log("gate: move-match against the current best on the test split")
        mm, metrics = move_match_check(cfg, paths, candidate, baseline, workers=workers, log=log)
        report.checks.append(mm)
        report.candidate_metrics = metrics
        if mm.passed:
            log(f"gate: SPRT match against {baseline_name}")
            report.checks.append(
                sprt_check(
                    cfg,
                    paths,
                    candidate,
                    baseline,
                    run_dir,
                    baseline_name=baseline_name,
                    engine_args=engine_args,
                    log=log,
                )
            )
    names = [c.name for c in report.checks]
    for name in ("sanity", "move-match", "sprt"):
        if name not in names:
            report.checks.append(Check(name, skipped=True))
    report.seconds = round(time.monotonic() - started, 1)
    write_json(run_dir / "gate.json", report.to_json())
    (run_dir / "gate.md").write_text(format_report(report), encoding="utf-8")
    log(report.summary())
    return report


def format_report(report: GateReport) -> str:
    """Markdown version of a gate report."""
    verdict = "PASSED" if report.passed else "REJECTED"
    parts = [
        "# Gate report",
        "",
        f"Candidate `{report.candidate}` against {report.baseline_name} `{report.baseline}`.",
        "",
        f"**{verdict}**" + ("" if report.passed else ": " + "; ".join(report.reasons)),
        "",
        markdown_table(
            ["check", "result", "time"],
            [
                [c.name, c.status, f"{c.seconds:.0f}s" if not c.skipped else "-"]
                for c in report.checks
            ],
        ),
    ]
    sanity = report.check("sanity")
    if sanity and sanity.details:
        d = sanity.details
        smoke = d["smoke"]
        parts += [
            "",
            "## 1. Sanity",
            "",
            f"- weights finite: {'yes' if not d['nonfinite_tensors'] else 'no'}",
            f"- outputs finite on {d['output_positions']} positions ({d['output_positions_from']}):"
            f" {'yes' if d['outputs_finite'] else 'no'}",
            (
                f"- legality smoke test: {smoke['legal']}/{smoke['positions']} legal moves at "
                f"{smoke['nodes']} nodes"
                if smoke["positions"]
                else "- legality smoke test: not run (the network itself is broken)"
            ),
        ]
        parts += [f"  - {p}" for p in smoke["problems"][:10]]
    mm = report.check("move-match")
    if mm and mm.details:
        d = mm.details
        rows = []
        for name, r in [*d["by_source"].items(), ("all", d["overall"])]:
            rows.append(
                [
                    name,
                    r["positions"],
                    pct(r["baseline_top1"], 2),
                    pct(r["candidate_top1"], 2),
                    f"{r['delta_pp']:+.2f}",
                    "-" if math.isnan(r["se_pp"]) else f"{r['se_pp']:.2f}",
                    f"{100 * (r['candidate_top3'] - r['baseline_top3']):+.2f}",
                ]
            )
        parts += [
            "",
            "## 2. Move-match on the test split",
            "",
            f"No source may lose more than {d['max_regression_pp']:g} pp of top-1; top-1 must "
            "improve overall or on the elite set. The standard error is for the change, "
            "from the paired results on the same positions.",
            "",
            markdown_table(
                [
                    "source",
                    "positions",
                    "best top-1",
                    "candidate top-1",
                    "change (pp)",
                    "s.e. (pp)",
                    "top-3 change (pp)",
                ],
                rows,
            ),
            "",
            f"Value head Brier score: best {d['baseline_brier']:.4f}, candidate "
            f"{d['candidate_brier']:.4f} (lower is better).",
        ]
    sp = report.check("sprt")
    if sp and sp.details:
        d = sp.details
        parts += [
            "",
            "## 3. SPRT against the current best",
            "",
            f"Both engines at {d['movetime_ms']} ms per move, colour-swapped pairs of held-out "
            f"openings. elo0 {d['elo0']:g}, elo1 {d['elo1']:g}, alpha {d['alpha']:g}, beta "
            f"{d['beta']:g}, at most {d['max_games']} games.",
            "",
            f"- result: **{d['sprt']}** after {d['games']} games: +{d['wins']} ={d['draws']} "
            f"-{d['losses']} ({pct(d['score'])})",
            f"- LLR {'-' if d['llr'] is None else format(d['llr'], '.2f')} (bounds "
            f"{d['lower_bound']:.2f}, {d['upper_bound']:.2f})",
            f"- Elo {signed(d['elo'])} (95%: {signed(d['elo_low'])} to {signed(d['elo_high'])}),"
            f" pairs by candidate points 0/0.5/1/1.5/2: {d['pentanomial']}",
            f"- illegal moves: {d['illegal_moves'] or 0}, crashes: {d['crashes']}",
            "- games: `matches/sprt.pgn`",
        ]
    return "\n".join(parts) + "\n"
