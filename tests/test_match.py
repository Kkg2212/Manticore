"""Match runner: adjudication, pairing, PGN output, forfeits, and a short benchmark match."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import pytest

from conftest import FIXTURES
from manticore.config import BenchConfig
from manticore.eval.ladder import estimate_rating
from manticore.eval.match import (
    Adjudication,
    EngineSpec,
    GameResult,
    MatchResult,
    adjudicate,
    bench_spec,
    manticore_spec,
    run_match,
)
from manticore.eval.openings import Opening
from manticore.eval.sprt import SPRT
from manticore.paths import get_paths

RULES = Adjudication(
    resign_cp=1000, resign_plies=4, draw_cp=10, draw_plies=4, draw_min_ply=20, max_plies=60
)
OPENINGS = [
    Opening(("e2e4", "e7e5", "g1f3", "b8c6"), "", "test"),
    Opening(("d2d4", "d7d5", "c2c4", "e7e6"), "", "test"),
]


def tiny(model: Path, name: str) -> EngineSpec:
    return manticore_spec(model, name=name, nodes=8, extra_args=["--set", "device=cpu"])


def broken(mode: str) -> EngineSpec:
    command = [sys.executable, str(FIXTURES / "fake_uci_engine.py"), mode]
    return EngineSpec("Broken", command, chess.engine.Limit(nodes=1))


def read_games(path: Path) -> list[chess.pgn.Game]:
    games = []
    with open(path, encoding="utf-8") as fh:
        while (game := chess.pgn.read_game(fh)) is not None:
            games.append(game)
    return games


def test_adjudication_rules() -> None:
    assert adjudicate([1200, 1500, 1100, 1000], 30, RULES) == (
        "1-0",
        "both engines agree White is 1000+ cp ahead",
    )
    assert adjudicate([-1200, -1500, -1100, -100_000], 30, RULES)[0] == "0-1"
    assert adjudicate([1200, 1500, 900, 1000], 30, RULES) == ("", "")
    assert adjudicate([1200, None, 1100, 1000], 30, RULES) == ("", "")
    assert adjudicate([5, -3, 0, 10], 19, RULES) == ("", "")
    assert adjudicate([5, -3, 0, 10], 20, RULES)[0] == "1/2-1/2"
    assert adjudicate([50, 300], 60, RULES) == ("1/2-1/2", "no result after 60 plies")


def test_pairs_and_elo() -> None:
    match = MatchResult("m", "A", "B")
    outcomes = [("1-0", True), ("1-0", False), ("1/2-1/2", True), ("0-1", False), ("1-0", True)]
    for rnd, (result, white) in enumerate(outcomes):
        match.games.append(GameResult(rnd, rnd // 2, white, result, "normal", "", 50))
    assert [g.candidate_points for g in match.games] == [1, 0, 0.5, 1, 1]
    assert (match.wins, match.draws, match.losses) == (3, 1, 1)
    assert match.pentanomial() == [0, 0, 1, 1, 0]  # the odd fifth game has no partner yet
    assert match.elo().samples == 2
    assert match.summary()["points"] == 3.5


def test_rating_estimate() -> None:
    rating, low, high = estimate_rating([(1500, 10, 20), (2000, 10, 20)])
    assert rating == pytest.approx(1750, abs=1)
    assert low < rating < high
    perfect, _, _ = estimate_rating([(1500, 20, 20)])
    assert 1900 < perfect < 2600  # finite thanks to the virtual draw


def test_match_between_two_engines_writes_pgn(tiny_model_path, tmp_path: Path) -> None:
    result = run_match(
        tiny(tiny_model_path, "Tiny A"),
        tiny(tiny_model_path, "Tiny B"),
        OPENINGS,
        games=4,
        out_dir=tmp_path,
        name="pair",
        rules=RULES,
        log=lambda _m: None,
    )
    assert len(result.games) == 4 and result.illegal_moves == {}
    assert [g.candidate_white for g in result.games] == [True, False, True, False]
    assert [g.opening for g in result.games] == [0, 0, 1, 1]
    games = read_games(tmp_path / "matches" / "pair.pgn")
    assert len(games) == 4
    for game, record, opening in zip(games, result.games, [0, 0, 1, 1], strict=True):
        assert game.headers["Result"] == record.result
        assert game.headers["White"] == ("Tiny A" if record.candidate_white else "Tiny B")
        moves = [m.uci() for m in game.mainline_moves()]
        assert tuple(moves[:4]) == OPENINGS[opening].moves
        assert game.next().comment == "book"
        board = game.board()
        for move in game.mainline_moves():
            assert move in board.legal_moves
            board.push(move)
        assert len(moves) == record.plies <= RULES.max_plies
    assert (tmp_path / "pair.json").is_file()
    assert len((tmp_path / "pair.games.jsonl").read_text().splitlines()) == 4


def test_illegal_moves_and_crashes_forfeit(tiny_model_path, tmp_path: Path) -> None:
    result = run_match(
        tiny(tiny_model_path, "Tiny"),
        broken("illegal"),
        OPENINGS[:1],
        games=2,
        out_dir=tmp_path,
        name="illegal",
        rules=RULES,
        log=lambda _m: None,
    )
    assert result.points == 2
    assert result.illegal_moves == {"Broken": 2}
    assert {g.termination for g in result.games} == {"rules infraction"}

    crashed = run_match(
        tiny(tiny_model_path, "Tiny"),
        broken("crash"),
        OPENINGS[:1],
        games=2,
        out_dir=tmp_path,
        name="crash",
        rules=RULES,
        log=lambda _m: None,
    )
    assert crashed.points == 2 and crashed.crashes["Broken"] == 2
    assert {g.termination for g in crashed.games} == {"abandoned"}


def test_clock_games_and_time_forfeits(tiny_model_path, tmp_path: Path) -> None:
    ours, slow = tiny(tiny_model_path, "Tiny"), broken("slow")
    ours.clock, slow.clock = (30.0, 0.0), (0.3, 0.0)  # each side has its own clock
    flagged = run_match(
        ours,
        slow,
        OPENINGS[:1],
        games=2,
        out_dir=tmp_path,
        name="slow",
        rules=RULES,
        log=lambda _m: None,
    )
    assert flagged.points == 2
    assert {g.termination for g in flagged.games} == {"time forfeit"}
    assert "clock 0.3+0" in slow.describe()

    other = tiny(tiny_model_path, "Other")
    ours.clock = other.clock = (20.0, 0.1)
    played = run_match(
        ours,
        other,
        OPENINGS[:1],
        games=2,
        out_dir=tmp_path,
        name="clock",
        rules=RULES,
        log=lambda _m: None,
    )
    assert "time forfeit" not in {g.termination for g in played.games}


def test_sprt_can_stop_a_match_early(tiny_model_path, tmp_path: Path) -> None:
    result = run_match(
        tiny(tiny_model_path, "Tiny"),
        broken("illegal"),
        OPENINGS,
        games=40,
        out_dir=tmp_path,
        name="sprt",
        rules=RULES,
        sprt=SPRT(elo0=0, elo1=10, min_games=4),
        log=lambda _m: None,
    )
    assert result.sprt == "H1" and len(result.games) < 40


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_short_match_against_the_benchmark(tiny_model_path, tmp_path: Path) -> None:
    opponent = bench_spec(get_paths(), BenchConfig(), movetime_ms=20, elo=1320)
    result = run_match(
        tiny(tiny_model_path, "Tiny"),
        opponent,
        OPENINGS[:1],
        games=2,
        out_dir=tmp_path,
        name="bench",
        rules=Adjudication(max_plies=40),
        log=lambda _m: None,
    )
    assert len(result.games) == 2
    assert result.illegal_moves == {} and result.crashes == {"Tiny": 0, "Stockfish 1320": 0}
    assert len(read_games(tmp_path / "matches" / "bench.pgn")) == 2
