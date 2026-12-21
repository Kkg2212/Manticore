"""The promotion gate: decision rules, sanity checks and the report."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import save_tiny_model
from manticore.config import load_config
from manticore.eval.gate import (
    Check,
    GateReport,
    compare_move_match,
    format_report,
    legality_smoke,
    nonfinite_tensors,
    run_gate,
    sanity_check,
    sprt_check,
)
from manticore.eval.testdata import Predictions
from manticore.model.net import Manticore, NetShape
from manticore.paths import Paths
from manticore.prep.shards import SOURCE_IDS
from prep_helpers import prepared_project

CPU = ["--set", "device=cpu"]
GATE_TEST = [
    "device=cpu",
    "data.min_split_games=1",
    "gate.smoke_positions=3",
    "gate.smoke_nodes=8",
    "gate.parity_positions=16",
]


def predictions(source: np.ndarray, top1: np.ndarray) -> Predictions:
    n = len(source)
    zeros = np.zeros(n, dtype=np.int32)
    return Predictions(
        source=source.astype(np.int8),
        player=zeros,
        rating=zeros.astype(np.int8),
        ply=zeros + 30,
        material=zeros + 40,
        result=np.ones(n, dtype=np.int8),
        top1=top1.astype(bool),
        top3=top1.astype(bool),
        nll=np.ones(n, dtype=np.float32),
        wdl=np.full((n, 3), 1 / 3, dtype=np.float32),
    )


def paired(
    per_source: dict[str, tuple[int, int]], n: int = 1000
) -> tuple[Predictions, Predictions]:
    """Candidate and baseline predictions with the given correct counts per source."""
    sources, base, cand = [], [], []
    for name, (b, c) in per_source.items():
        sources.append(np.full(n, SOURCE_IDS[name]))
        base.append(np.arange(n) < b)
        cand.append(np.arange(n) < c)
    source = np.concatenate(sources)
    return predictions(source, np.concatenate(cand)), predictions(source, np.concatenate(base))


def test_an_overall_improvement_without_regressions_passes() -> None:
    cand, base = paired({"elite": (500, 501), "lichess_top": (500, 505), "local_otb": (500, 498)})
    check = compare_move_match(cand, base, 0.3)
    assert check.passed, check.reasons
    rows = check.details["by_source"]
    assert rows["lichess_top"]["delta_pp"] == pytest.approx(0.5)
    assert rows["local_otb"]["delta_pp"] == pytest.approx(-0.2)
    assert check.details["overall"]["delta_pp"] == pytest.approx(0.4 / 3 * 1)


def test_a_source_dropping_too_far_fails() -> None:
    cand, base = paired({"elite": (500, 520), "lichess_top": (500, 496)})
    check = compare_move_match(cand, base, 0.3)
    assert not check.passed
    assert check.reasons == ["lichess_top top-1 down 0.40 pp (limit 0.3)"]


def test_the_elite_set_alone_can_carry_the_improvement() -> None:
    cand, base = paired({"elite": (500, 502), "lichess_top": (500, 498), "local_otb": (500, 498)})
    check = compare_move_match(cand, base, 0.3)
    assert check.details["overall"]["delta_pp"] < 0 and check.passed


def test_no_improvement_fails() -> None:
    cand, base = paired({"elite": (500, 500), "lichess_top": (500, 500)})
    check = compare_move_match(cand, base, 0.3)
    assert check.reasons == ["top-1 did not improve overall or on the elite set"]
    cand, base = paired({"lichess_top": (500, 500)})
    assert compare_move_match(cand, base, 0.3).reasons == ["top-1 did not improve overall"]


def test_nan_weights_are_found() -> None:
    model = Manticore(NetShape(blocks=1, filters=8))
    assert nonfinite_tensors(model) == []
    with torch.no_grad():
        model.blocks[0].conv1.weight[0, 0, 0, 0] = float("nan")
        model.bn_in.running_var[3] = float("inf")
    assert set(nonfinite_tensors(model)) == {"blocks.0.conv1.weight", "bn_in.running_var"}


def test_legality_smoke_with_the_real_engine(tiny_model_path: Path) -> None:
    smoke = legality_smoke(tiny_model_path, positions=4, nodes=8, seed=1, engine_args=CPU)
    assert smoke == {"positions": 4, "nodes": 8, "legal": 4, "problems": []}


@pytest.fixture(scope="module")
def prepped(tmp_path_factory: pytest.TempPathFactory) -> Paths:
    return prepared_project(tmp_path_factory.mktemp("gate"))


def test_sanity_check_passes_a_healthy_network(prepped: Paths) -> None:
    cfg = load_config(paths=prepped, overrides=GATE_TEST)
    model = save_tiny_model(prepped.checkpoints / "ok" / "best.pt")
    check = sanity_check(cfg, prepped, model, engine_args=CPU)
    assert check.passed, check.reasons
    assert check.details["output_positions_from"] == "test shards"
    assert check.details["smoke"]["legal"] == 3


def test_a_broken_candidate_stops_the_gate_early(prepped: Paths, tmp_path: Path) -> None:
    cfg = load_config(paths=prepped, overrides=GATE_TEST)
    good = save_tiny_model(prepped.checkpoints / "good" / "best.pt")
    bad = save_tiny_model(prepped.checkpoints / "bad" / "best.pt")
    payload = torch.load(bad, weights_only=False)
    payload["model"]["value_out.bias"][0] = float("nan")
    torch.save(payload, bad)
    report = run_gate(cfg, prepped, bad, good, tmp_path, engine_args=CPU, log=lambda _m: None)
    assert not report.passed
    assert [c.status for c in report.checks] == ["fail", "skipped", "skipped"]
    assert "non-finite weights in value_out.bias" in report.reasons[0]
    text = (tmp_path / "gate.md").read_text()
    assert "REJECTED" in text and "not run" in text
    assert (tmp_path / "gate.json").is_file()


def test_report_formatting_with_every_section() -> None:
    cand, base = paired({"elite": (500, 510), "lichess_top": (500, 502)})
    mm = compare_move_match(cand, base, 0.3)
    sanity = Check(
        "sanity",
        passed=True,
        details={
            "nonfinite_tensors": [],
            "outputs_finite": True,
            "output_positions": 256,
            "output_positions_from": "test shards",
            "smoke": {"positions": 30, "nodes": 64, "legal": 30, "problems": []},
        },
    )
    sprt = Check(
        "sprt",
        passed=True,
        details={
            "sprt": "H1",
            "games": 120,
            "wins": 40,
            "draws": 60,
            "losses": 20,
            "score": 0.583,
            "llr": 2.96,
            "lower_bound": -2.94,
            "upper_bound": 2.94,
            "elo": 58.4,
            "elo_low": 20.1,
            "elo_high": 97.0,
            "pentanomial": [1, 8, 20, 25, 6],
            "illegal_moves": {},
            "crashes": {"Candidate": 0, "Best v0001": 0},
            "movetime_ms": 200,
            "elo0": 0.0,
            "elo1": 10.0,
            "alpha": 0.05,
            "beta": 0.05,
            "max_games": 600,
        },
    )
    report = GateReport("cand.pt", "best.pt", "Best v0001", [sanity, mm, sprt])
    assert report.passed
    text = format_report(report)
    assert "**PASSED**" in text and "30/30 legal moves" in text
    assert "| elite" in text and "+1.00" in text and "H1" in text and "LLR 2.96" in text
    assert report.summary().startswith("gate passed | move-match +0.60 pp top-1 overall")
    failed = dataclasses.replace(report, checks=[sanity, Check("move-match", reasons=["x"])])
    assert not failed.passed and failed.summary().startswith("gate failed: x")


def test_sprt_match_against_the_best(prepped: Paths, tmp_path: Path) -> None:
    cfg = load_config(
        paths=prepped,
        overrides=GATE_TEST + ["gate.movetime_ms=20", "gate.sprt.max_games=2", "eval.max_plies=24"],
    )
    cand = save_tiny_model(prepped.checkpoints / "cand" / "best.pt", seed=1)
    best = save_tiny_model(prepped.checkpoints / "best" / "best.pt", seed=2)
    check = sprt_check(
        cfg,
        prepped,
        cand,
        best,
        tmp_path,
        baseline_name="Best v0001",
        engine_args=CPU,
        log=lambda _m: None,
    )
    d = check.details
    assert d["games"] == 2 and d["sprt"] == "inconclusive" and d["llr"] is not None
    assert check.reasons == ["SPRT inconclusive after 2 games"] and not check.passed
    assert d["illegal_moves"] == {} and d["crashes"] == {"Candidate": 0, "Best v0001": 0}
    assert d["upper_bound"] == pytest.approx(2.944, abs=1e-3)
    assert (tmp_path / "matches" / "sprt.pgn").is_file()
