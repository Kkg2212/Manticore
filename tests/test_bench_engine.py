"""Smoke tests for the benchmark engine, ported from legacy/engine.test copy.js.

Starts bench/stockfish.js in Node, speaks UCI to it and checks it answers with a legal best
move, which also proves the 99 MB .wasm file is intact. Then does the same through
python-chess, the way the evaluation code will use it.
"""

from __future__ import annotations

import queue
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import chess
import chess.engine
import pytest

from humannet.config import BenchConfig
from humannet.eval.bench import bench_command, bench_info, open_bench_engine
from humannet.paths import get_paths

FEN = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
TIMEOUT = 60.0

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


class UciProcess:
    """A UCI engine subprocess read line by line on a background thread."""

    def __init__(self, argv: list[str], cwd: Path) -> None:
        self.proc = subprocess.Popen(
            argv,
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self.lines: queue.Queue[str] = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.lines.put(line.strip())

    def send(self, *commands: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write("".join(f"{c}\n" for c in commands))
        self.proc.stdin.flush()

    def wait_for(self, predicate: Callable[[str], bool], deadline: float) -> list[str]:
        """Collect output lines until one satisfies ``predicate``; returns all of them."""
        seen: list[str] = []
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"engine did not answer in time; last lines: {seen[-5:]}")
            try:
                line = self.lines.get(timeout=min(remaining, 0.5))
            except queue.Empty:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"engine exited with code {self.proc.returncode}") from None
                continue
            seen.append(line)
            if predicate(line):
                return seen

    def quit(self, timeout: float = 10.0) -> int:
        """Send ``quit`` and return the exit code, killing the process if it hangs."""
        try:
            self.send("quit")
        except (BrokenPipeError, OSError):
            pass
        try:
            return self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
            raise


def test_raw_uci_conversation_returns_legal_move() -> None:
    paths = get_paths()
    engine = UciProcess(bench_command(paths), cwd=paths.bench)
    deadline = time.monotonic() + TIMEOUT
    try:
        engine.send("uci")
        lines = engine.wait_for(lambda line: line == "uciok", deadline)
        names = [line.removeprefix("id name ") for line in lines if line.startswith("id name ")]
        assert names and names[0].startswith("Stockfish")

        engine.send("setoption name Threads value 2", "isready")
        engine.wait_for(lambda line: line == "readyok", deadline)

        engine.send(f"position fen {FEN}", "go depth 12")
        lines = engine.wait_for(lambda line: line.startswith("bestmove"), deadline)
        best = lines[-1].split()[1]
        board = chess.Board(FEN)
        assert chess.Move.from_uci(best) in board.legal_moves, f"illegal bestmove {best}"
    finally:
        exit_code = engine.quit()
    assert exit_code == 0


@pytest.fixture(scope="module")
def engine() -> Iterator[chess.engine.SimpleEngine]:
    eng = open_bench_engine(BenchConfig(threads=1, hash_mb=16))
    yield eng
    eng.quit()


def test_python_chess_reports_id_and_strength_options(engine: chess.engine.SimpleEngine) -> None:
    info = bench_info(engine)
    assert info.id_name.startswith("Stockfish")
    assert info.limit_strength
    assert info.elo_range is not None
    low, high = info.elo_range
    assert low <= 1500 and high >= 2500, "UCI_Elo must cover the ladder levels"


def test_python_chess_plays_a_legal_move(engine: chess.engine.SimpleEngine) -> None:
    board = chess.Board()
    result = engine.play(board, chess.engine.Limit(depth=10))
    assert result.move in board.legal_moves


def test_limited_strength_still_plays_legal_moves(engine: chess.engine.SimpleEngine) -> None:
    board = chess.Board(FEN)
    result = engine.play(
        board,
        chess.engine.Limit(time=0.1),
        options={"UCI_LimitStrength": True, "UCI_Elo": 1500},
    )
    assert result.move in board.legal_moves
