"""Openings, move-match and calibration on a small prepared corpus."""

from __future__ import annotations

import json
from pathlib import Path

import chess
import numpy as np
import pytest

from conftest import save_tiny_model
from humannet.config import load_config
from humannet.eval import calibration as cal
from humannet.eval.move_match import run_move_match
from humannet.eval.openings import (
    Opening,
    is_balanced,
    load_openings,
    material,
    save_openings,
    select_openings,
)
from humannet.eval.testdata import (
    PHASES,
    game_phase,
    non_pawn_material,
    predict,
    rating_band,
    split_items,
)
from humannet.model.checkpoint import load_model
from humannet.paths import Paths
from humannet.prep.encode import encode_game
from prep_helpers import prepared_project


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Paths:
    return prepared_project(tmp_path_factory.mktemp("eval"))


@pytest.fixture(scope="module")
def model_path(project: Paths) -> Path:
    return save_tiny_model(project.checkpoints / "tiny" / "best.pt")


def test_material_and_balance() -> None:
    board = chess.Board()
    assert material(board) == 0 and is_balanced(board)
    board = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 0 2")
    board.push_uci("d4e5")
    assert material(board) == 1 and not is_balanced(board)
    assert not is_balanced(chess.Board("4k3/8/8/8/8/8/8/4K2R b K - 0 1"))  # rook up
    check = chess.Board("rnbqkbnr/ppp2ppp/8/1B1pp3/4P3/8/PPPP1PPP/RNBQK1NR b KQkq - 1 3")
    assert material(check) == 0 and not is_balanced(check)


def test_openings_come_from_the_test_split(project: Paths, tmp_path: Path) -> None:
    openings = select_openings(project, 4, seed=3, min_plies=8, max_plies=12)
    assert len(openings) == 4
    assert len({o.fen for o in openings}) == 4
    for opening in openings:
        assert 8 <= len(opening.moves) <= 12
        board = opening.board()
        assert board.fen() == opening.fen and is_balanced(board)
    assert len({o.source for o in openings}) > 1  # round-robin over sources
    assert select_openings(project, 4, seed=3) == openings
    save_openings(tmp_path / "o.json", openings)
    assert load_openings(tmp_path / "o.json") == openings
    with pytest.raises(ValueError):
        select_openings(project, 10_000)
    assert isinstance(openings[0], Opening)


def test_phase_rating_and_material_helpers() -> None:
    ply = np.array([0, 15, 16, 40, 60])
    mat = np.array([62, 62, 62, 27, 26])
    assert game_phase(ply, mat).tolist() == [0, 0, 1, 1, 2]
    assert rating_band(np.array([0, 1, 21, 22, 24, 26, 28, 30, 40])).tolist() == [
        0,
        1,
        1,
        2,
        3,
        4,
        5,
        6,
        6,
    ]
    start = encode_game([chess.Move.from_uci("e2e4")], "1-0")
    assert non_pawn_material(start["pieces"]).tolist() == [62]


def test_calibration_scores() -> None:
    result = np.array([2, 1, 0, 2])
    perfect = cal.one_hot(result)
    c = cal.calibration(perfect, result)
    assert c["brier"] == 0 and c["ece"] == pytest.approx(0) and c["log_loss"] < 1e-9
    uniform = np.full((4, 3), 1 / 3)
    assert cal.brier(uniform, result) == pytest.approx(2 / 3)
    base = np.tile(perfect.mean(axis=0), (4, 1))
    assert cal.calibration(base, result)["ece"] == pytest.approx(0, abs=1e-12)
    assert cal.calibration(base, result)["skill"] == pytest.approx(0, abs=1e-12)
    ece, table = cal.reliability(np.array([0.9, 0.9, 0.1, 0.1]), np.array([1.0, 0.0, 0.0, 0.0]))
    assert ece == pytest.approx(0.5 * 0.4 + 0.5 * 0.1)
    assert [row["positions"] for row in table] == [2, 2]


def test_predictions_cover_every_test_position(project: Paths, model_path: Path) -> None:
    model, _ = load_model(model_path)
    items = split_items(project)
    manifest = json.loads(project.shard_manifest.read_text())
    expected = manifest["totals"]["test"]["positions"]
    pred = predict(model, model.conv_in.weight.device, items, batch_size=64, workers=0)
    assert len(pred) == expected
    assert (pred.top1 <= pred.top3).all()
    assert pred.wdl.sum(axis=1) == pytest.approx(np.ones(len(pred)), abs=1e-5)
    few = split_items(project, per_source=5)
    assert sum(len(i.rows) for i in few if i.rows is not None) <= 5 * len({i.source for i in few})
    twice = predict(model, model.conv_in.weight.device, items, batch_size=7, workers=1)
    assert np.allclose(np.sort(twice.nll), np.sort(pred.nll), atol=1e-5)


def test_move_match_end_to_end(project: Paths, model_path: Path, tmp_path: Path) -> None:
    cfg = load_config(paths=project, overrides=["device=cpu", "search.batch=8"])
    summary = run_move_match(
        cfg,
        project,
        model_path,
        run_dir=tmp_path,
        max_positions=0,
        search_positions=6,
        nodes=16,
        workers=0,
        log=lambda _m: None,
    )
    policy = summary["policy"]
    for key in ("by_source", "by_player", "by_rating", "by_phase"):
        assert sum(g["positions"] for g in policy[key].values()) == policy["positions"]
    assert set(policy["by_phase"]) <= set(PHASES)
    assert "praggnanandhaa" in policy["by_player"]  # the elite test game
    assert "praggnanandhaa" in summary["embedding"]
    search = summary["search"]
    assert search["positions"] >= 6 and 0 <= search["search_top1"] <= search["search_top3"] <= 1
    for name in ("move_match.json", "move_match.md", "calibration.json", "calibration.md"):
        assert (tmp_path / name).is_file()
    assert "## With search (16 nodes" in (tmp_path / "move_match.md").read_text()
    assert (
        json.loads((tmp_path / "calibration.json").read_text())["positions"] == policy["positions"]
    )
