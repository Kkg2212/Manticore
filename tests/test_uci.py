"""The UCI front-end, in-process and as a real subprocess driven over stdin/stdout."""

from __future__ import annotations

import io
import random
import sys
import time
from pathlib import Path

import chess
import chess.engine
import pytest

from humannet.config import load_config
from humannet.engine.uci import (
    Option,
    UciEngine,
    parse_go,
    parse_position,
    time_budget_ms,
)
from humannet.paths import get_paths
from uci_helpers import UciProcess

ROOT = get_paths().root
TIMEOUT = 60.0


def engine_argv(model: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        "humannet.engine.uci",
        "--model",
        str(model),
        "--set",
        "device=cpu",
        "--seed",
        "1",
    ]


@pytest.fixture
def uci(tiny_model_path):
    proc = UciProcess(engine_argv(tiny_model_path), cwd=ROOT)
    yield proc
    proc.quit()


def bestmove(proc: UciProcess, deadline: float) -> tuple[str, list[str]]:
    lines = proc.wait_for(lambda line: line.startswith("bestmove"), deadline)
    return lines[-1].split()[1], lines


def thirty_positions() -> list[tuple[str, chess.Board]]:
    """(position command, board) for 30 seeded random positions, half sent as FEN and half
    as a move list from the start, plus a promotion-heavy start."""
    rng = random.Random(30)
    out = []
    for i in range(30):
        start = chess.Board() if i % 5 else chess.Board("8/PPPP4/7k/8/8/K7/4pppp/8 w - - 0 1")
        board = start.copy()
        for _ in range(rng.randint(0, 50)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
        if board.is_game_over():
            board.pop()
        if i % 2 and start == chess.Board():
            command = "position startpos moves " + " ".join(m.uci() for m in board.move_stack)
        else:
            command = f"position fen {board.fen()}"
        out.append((command, board))
    return out


def test_handshake_lists_the_options(uci: UciProcess) -> None:
    deadline = time.monotonic() + TIMEOUT
    uci.send("uci")
    lines = uci.wait_for(lambda line: line == "uciok", deadline)
    assert lines[0].startswith("id name HumanNet")
    names = {line.split()[2] for line in lines if line.startswith("option name")}
    expected = {"Nodes", "Player", "Temperature", "HumanMode", "MultiPV", "Threads", "ModelPath"}
    assert expected <= names
    player = next(line for line in lines if line.startswith("option name Player"))
    assert "var generic" in player and "var carlsen" in player
    uci.send("isready")
    lines = uci.wait_for(lambda line: line == "readyok", deadline)
    assert lines == ["readyok"]
    uci.send("position startpos", "go nodes 4")
    _, lines = bestmove(uci, deadline)
    assert lines[0].startswith("info string loaded tiny.pt (1x16, step 0) on cpu")


def test_thirty_random_positions_get_legal_bestmoves(uci: UciProcess) -> None:
    deadline = time.monotonic() + TIMEOUT * 2
    uci.send("uci", "isready")
    uci.wait_for(lambda line: line == "readyok", deadline)
    for command, board in thirty_positions():
        uci.send("ucinewgame", command, "go nodes 24")
        move, lines = bestmove(uci, deadline)
        assert chess.Move.from_uci(move) in board.legal_moves, f"{move} in {board.fen()}"
        info = [line for line in lines if line.startswith("info depth")]
        assert info and " score " in info[-1] and " wdl " in info[-1] and " pv " in info[-1]


def test_mate_in_one_through_uci(uci: UciProcess) -> None:
    deadline = time.monotonic() + TIMEOUT
    uci.send("position fen 6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", "go nodes 600")
    move, lines = bestmove(uci, deadline)
    assert move == "a1a8"
    assert any("score mate 1" in line for line in lines)


def test_time_limits_stop_and_isready(uci: UciProcess) -> None:
    deadline = time.monotonic() + TIMEOUT
    uci.send("uci", "isready")
    uci.wait_for(lambda line: line == "readyok", deadline)
    started = time.monotonic()
    uci.send("position startpos", "go movetime 300")
    bestmove(uci, deadline)
    assert time.monotonic() - started < 3.0
    uci.send("position startpos moves e2e4", "go wtime 3000 btime 3000 winc 0 binc 0")
    move, _ = bestmove(uci, deadline)
    assert (
        chess.Move.from_uci(move)
        in chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1").legal_moves
    )

    uci.send("position startpos", "go infinite")
    time.sleep(0.3)
    uci.send("isready")
    lines = uci.wait_for(lambda line: line == "readyok", deadline)
    assert not any(line.startswith("bestmove") for line in lines)
    uci.send("stop")
    move, _ = bestmove(uci, deadline)
    assert chess.Move.from_uci(move) in chess.Board().legal_moves


def test_ponder_waits_for_ponderhit(uci: UciProcess) -> None:
    deadline = time.monotonic() + TIMEOUT
    uci.send("uci", "isready")
    uci.wait_for(lambda line: line == "readyok", deadline)
    uci.send("position startpos moves e2e4", "go ponder wtime 2000 btime 2000")
    time.sleep(0.4)
    uci.send("isready")
    lines = uci.wait_for(lambda line: line == "readyok", deadline)
    assert not any(line.startswith("bestmove") for line in lines)
    started = time.monotonic()
    uci.send("ponderhit")
    move, _ = bestmove(uci, deadline)
    assert time.monotonic() - started < 2.0
    board = chess.Board()
    board.push_uci("e2e4")
    assert chess.Move.from_uci(move) in board.legal_moves


def test_human_mode_player_and_multipv(uci: UciProcess) -> None:
    deadline = time.monotonic() + TIMEOUT
    uci.send(
        "setoption name HumanMode value true",
        "setoption name Player value carlsen",
        "setoption name Temperature value 1",
        "position startpos",
        "go",
    )
    move, lines = bestmove(uci, deadline)
    assert chess.Move.from_uci(move) in chess.Board().legal_moves
    assert any(line.startswith("info string policy") for line in lines)
    assert any("nodes 1 " in line for line in lines)
    uci.send(
        "setoption name HumanMode value false", "setoption name MultiPV value 3", "go nodes 200"
    )
    _, lines = bestmove(uci, deadline)
    final = [line for line in lines if line.startswith("info depth")][-3:]
    assert [line.split(" multipv ")[1].split()[0] for line in final] == ["1", "2", "3"]


def test_bad_input_is_reported_not_fatal(uci: UciProcess) -> None:
    deadline = time.monotonic() + TIMEOUT
    uci.send(
        "position startpos moves e2e5",
        "setoption name NoSuchOption value 3",
        "setoption name Player value nobody",
        "frobnicate",
        "isready",
    )
    lines = uci.wait_for(lambda line: line == "readyok", deadline)
    errors = [line for line in lines if line.startswith("info string error")]
    assert len(errors) == 2
    uci.send("setoption name Temperature value nan", "isready")
    lines = uci.wait_for(lambda line: line == "readyok", deadline)
    assert any("Temperature must be" in line for line in lines)
    uci.send("position fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", "go nodes 10")
    move, _ = bestmove(uci, deadline)
    assert move == "(none)"
    uci.send("position startpos", "go nodes 10")
    move, _ = bestmove(uci, deadline)
    assert chess.Move.from_uci(move) in chess.Board().legal_moves


def test_missing_model_is_reported(tmp_path: Path) -> None:
    out = io.StringIO()
    engine = UciEngine(load_config(), get_paths(), model_path=tmp_path / "none.pt", out=out)
    engine.run(["isready", "position startpos", "go nodes 5", "quit"])
    text = out.getvalue()
    assert "info string error" in text and "readyok" in text and "bestmove (none)" in text


def test_launcher_script_starts_the_engine(tiny_model_path) -> None:
    proc = UciProcess(
        [
            str(ROOT / "bin" / "humannet-uci"),
            "--model",
            str(tiny_model_path),
            "--set",
            "device=cpu",
        ],
        cwd=ROOT.parent,
    )
    try:
        deadline = time.monotonic() + TIMEOUT
        proc.send("uci")
        proc.wait_for(lambda line: line == "uciok", deadline)
        proc.send("position startpos", "go nodes 8")
        move, _ = bestmove(proc, deadline)
        assert chess.Move.from_uci(move) in chess.Board().legal_moves
    finally:
        assert proc.quit() == 0


def test_python_chess_can_play_and_analyse(tiny_model_path) -> None:
    with chess.engine.SimpleEngine.popen_uci(engine_argv(tiny_model_path), timeout=TIMEOUT) as eng:
        assert eng.id["name"].startswith("HumanNet")
        board = chess.Board()
        for _ in range(6):
            result = eng.play(board, chess.engine.Limit(nodes=16))
            assert result.move in board.legal_moves
            board.push(result.move)
        infos = eng.analyse(board, chess.engine.Limit(nodes=150), multipv=3)
        assert len(infos) == 3
        assert all("score" in info and "wdl" in info and info["pv"] for info in infos)
        eng.configure({"HumanMode": True})
        assert eng.play(board, chess.engine.Limit(nodes=1)).move in board.legal_moves


def test_parse_helpers() -> None:
    params, moves = parse_go("wtime 1000 btime 900 winc 10 binc 10 movestogo 5".split())
    assert params == {"wtime": 1000, "btime": 900, "winc": 10, "binc": 10, "movestogo": 5}
    assert moves == []
    params, moves = parse_go("searchmoves e2e4 d2d4 infinite".split())
    assert params == {"infinite": True} and moves == ["e2e4", "d2d4"]
    board = parse_position("startpos moves e2e4 e7e5".split())
    assert board.fen() == "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
    assert len(board.move_stack) == 2
    fen = "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"
    assert parse_position(f"fen {fen} moves a1a8".split()).is_checkmate()
    with pytest.raises(ValueError):
        parse_position("startpos moves e2e5".split())


def test_time_budget() -> None:
    assert time_budget_ms(60_000, 0, overhead_ms=0) == pytest.approx(2000)
    assert time_budget_ms(60_000, 1000, overhead_ms=30) == pytest.approx(2000 + 800 - 30)
    assert time_budget_ms(1000, 5000, overhead_ms=30) == pytest.approx(0.8 * 970 - 30)
    assert time_budget_ms(10_000, 0, movestogo=1, overhead_ms=0) == pytest.approx(5000)
    assert time_budget_ms(5, 0) == 10.0


def test_option_parsing() -> None:
    spin = Option("Nodes", "spin", 400, 1, 1000)
    assert spin.parse("5000") == 1000 and spin.parse("0") == 1
    assert "min 1 max 1000" in spin.declaration()
    check = Option("HumanMode", "check", False)
    assert check.parse("TRUE") is True and check.declaration().endswith("default false")
    combo = Option("Player", "combo", "generic", choices=["generic", "carlsen"])
    assert combo.parse("Carlsen") == "carlsen"
    with pytest.raises(ValueError):
        combo.parse("nobody")
