"""UCI front-end: ``uv run python -m manticore.engine.uci`` or ``bin/manticore-uci``.

There is one way to play: search, always choosing the most visited move. The options are
the technical ones a GUI expects:

  MultiPV       lines reported while searching
  Threads       accepted for GUI compatibility and ignored; the search batches positions
                on one device instead
  ModelPath     network checkpoint (default ``models/best/model.pt``, else the newest
                ``best.pt`` of a training run)
  MoveOverhead  milliseconds held back per move for GUI or network lag
  UCI_ShowWDL   add ``wdl`` (permille) to info lines
  SyzygyPath    Syzygy endgame tablebase folder (default ``search.syzygy_path``, ``auto`` =
                ``data/syzygy``), empty = none

How long a move takes: ``go nodes N`` and ``go movetime T`` are taken as given. With clocks
(``wtime``/``btime``) :mod:`manticore.engine.timeman` plans each move from both clocks, the
increments, ``movestogo``, the starting clock and the move number. When nearly out of time
the engine plays at once, with a search of at most ``search.nodes``. ``go infinite`` and
``go ponder`` run until ``stop`` (or ``ponderhit``). A bare ``go``, or ``go depth``/
``go mate`` which have no meaning for this search, searches ``search.nodes``.

``score cp`` is the best move's expected result q = W - L mapped to centipawns by
:func:`manticore.engine.mcts.wdl_to_cp`; ``score mate`` only appears when the mate is certain.

Nothing is written to stdout except UCI; torch is only imported when the model loads (at
``isready`` or the first ``go``), so ``uciok`` comes back at once.
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

import chess

from manticore import __version__
from manticore.config import Config, ConfigError, load_config
from manticore.engine.timeman import Clock, plan_move
from manticore.paths import Paths, get_paths

if TYPE_CHECKING:
    from manticore.engine.evaluator import Evaluator
    from manticore.engine.mcts import MCTS, SearchLimits, SearchResult
    from manticore.engine.tablebase import Tablebase

log = logging.getLogger(__name__)

ENGINE_NAME = f"Manticore {__version__}"
ENGINE_AUTHOR = "the Manticore project"
GO_VALUES = ("wtime", "btime", "winc", "binc", "movestogo", "depth", "nodes", "mate", "movetime")
GO_FLAGS = ("infinite", "ponder")
MOVETIME_MARGIN_MS = 5


@dataclass
class Option:
    """One UCI option as advertised after ``uci``."""

    name: str
    kind: str  # spin, check, combo, string
    default: Any
    low: int | None = None
    high: int | None = None
    choices: list[str] = field(default_factory=list)

    def declaration(self) -> str:
        default = str(self.default).lower() if self.kind == "check" else self.default
        text = f"option name {self.name} type {self.kind} default {default}"
        if self.kind == "spin":
            text += f" min {self.low} max {self.high}"
        for choice in self.choices:
            text += f" var {choice}"
        return text

    def parse(self, raw: str) -> Any:
        """The option value for ``raw``; raises ValueError if it doesn't fit."""
        if self.kind == "spin":
            value = int(float(raw))
            assert self.low is not None and self.high is not None
            return min(max(value, self.low), self.high)
        if self.kind == "check":
            lowered = raw.strip().lower()
            if lowered not in ("true", "false"):
                raise ValueError(f"expected true or false, got {raw!r}")
            return lowered == "true"
        if self.kind == "combo":
            for choice in self.choices:
                if choice.lower() == raw.strip().lower():
                    return choice
            raise ValueError(f"expected one of {', '.join(self.choices)}, got {raw!r}")
        return raw.strip()


def parse_go(tokens: Sequence[str]) -> tuple[dict[str, Any], list[str]]:
    """``go`` arguments as a dict, plus the ``searchmoves`` list."""
    params: dict[str, Any] = {}
    searchmoves: list[str] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token in GO_VALUES and i + 1 < len(tokens):
            try:
                params[token] = int(float(tokens[i + 1]))
            except ValueError:
                pass
            i += 2
        elif token in GO_FLAGS:
            params[token] = True
            i += 1
        elif token == "searchmoves":
            i += 1
            while i < len(tokens) and tokens[i] not in GO_VALUES + GO_FLAGS:
                searchmoves.append(tokens[i])
                i += 1
        else:
            i += 1
    return params, searchmoves


def parse_position(tokens: Sequence[str]) -> chess.Board:
    """The board for ``position startpos|fen <fen> [moves ...]``; raises ValueError."""
    if not tokens:
        raise ValueError("empty position command")
    if tokens[0] == "startpos":
        board, rest = chess.Board(), list(tokens[1:])
    elif tokens[0] == "fen":
        end = tokens.index("moves") if "moves" in tokens else len(tokens)
        board, rest = chess.Board(" ".join(tokens[1:end])), list(tokens[end:])
    else:
        raise ValueError(f"expected startpos or fen, got {tokens[0]!r}")
    if rest and rest[0] == "moves":
        for text in rest[1:]:
            board.push(board.parse_uci(text))
    return board


class UciEngine:
    """The UCI state machine. Searches run on a worker thread so ``stop`` and ``isready``
    are answered at once."""

    def __init__(
        self,
        cfg: Config,
        paths: Paths,
        *,
        model_path: Path | None,
        out: TextIO | None = None,
    ) -> None:
        self.cfg = cfg
        self.paths = paths
        self.out = out or sys.stdout
        self.options = {
            o.name.lower(): o
            for o in (
                Option("MultiPV", "spin", 1, 1, 500),
                Option("Threads", "spin", 1, 1, 512),
                Option("ModelPath", "string", str(model_path) if model_path else "<empty>"),
                Option("MoveOverhead", "spin", cfg.search.move_overhead_ms, 0, 10_000),
                Option("UCI_ShowWDL", "check", True),
                Option("SyzygyPath", "string", self._default_syzygy() or "<empty>"),
            )
        }
        self.values: dict[str, Any] = {o.name: o.default for o in self.options.values()}
        self.values["ModelPath"] = str(model_path) if model_path else ""
        self.values["SyzygyPath"] = self._default_syzygy()
        self.tablebase: Tablebase | None = None
        self._tb_loaded: str | None = None
        self.board = chess.Board()
        self.evaluator: Evaluator | None = None
        self.mcts: MCTS | None = None
        self._loaded: str | None = None
        self._out_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._limits: SearchLimits | None = None
        self._ponder_params: dict[str, Any] | None = None
        self._note = ""
        # The game's clock so far: the largest clock seen (taken as the starting time) and
        # how many plies the last position had (fewer means a new game).
        self._clock_base = 0.0
        self._game_plies = 0

    def _default_syzygy(self) -> str:
        path = self.cfg.search.syzygy_path
        if not path:
            return ""
        if path == "auto":
            return str(self.paths.syzygy)
        full = Path(path).expanduser()
        return str(full if full.is_absolute() else self.paths.root / full)

    def _ensure_tablebase(self) -> None:
        """Open the tables named by SyzygyPath unless they are open already."""
        from manticore.engine.tablebase import Tablebase

        path = self.values["SyzygyPath"]
        if self._tb_loaded == path:
            return
        if self.tablebase is not None:
            self.tablebase.close()
        self.tablebase = Tablebase.open(path) if path else None
        self._tb_loaded = path
        if path and self.tablebase is None:
            self.send(f"info string no Syzygy tables found in {path}")
        if self.mcts is not None:
            self.mcts.tablebase = self.tablebase

    def send(self, line: str) -> None:
        with self._out_lock:
            self.out.write(line + "\n")
            self.out.flush()

    def run(self, lines: Iterable[str]) -> int:
        """Handle commands until ``quit`` or end of input."""
        try:
            for raw in lines:
                line = raw.strip()
                if line and not self.handle(line):
                    break
        finally:
            self._stop_search()
        return 0

    def handle(self, line: str) -> bool:
        """Handle one command; False means quit."""
        command, _, rest = line.partition(" ")
        tokens = rest.split()
        handlers: dict[str, Callable[[Sequence[str], str], None]] = {
            "uci": self._uci,
            "isready": self._isready,
            "setoption": self._setoption,
            "ucinewgame": self._ucinewgame,
            "position": self._position,
            "go": self._go,
            "stop": lambda _t, _r: self._stop_search(),
            "ponderhit": self._ponderhit,
        }
        if command == "quit":
            return False
        handler = handlers.get(command)
        if handler is not None:
            try:
                handler(tokens, rest)
            except Exception as exc:  # a bad command must not kill the engine
                self.send(f"info string error: {exc}")
                log.debug("command failed: %s", line, exc_info=True)
        return True

    def _uci(self, _tokens: Sequence[str], _rest: str) -> None:
        self.send(f"id name {ENGINE_NAME}")
        self.send(f"id author {ENGINE_AUTHOR}")
        for option in self.options.values():
            self.send(option.declaration())
        self.send("uciok")

    def _isready(self, _tokens: Sequence[str], _rest: str) -> None:
        if self._thread is None or not self._thread.is_alive():
            try:
                self._ensure_model()
            except Exception as exc:
                self.send(f"info string error: {exc}")
        self.send("readyok")

    def _setoption(self, _tokens: Sequence[str], rest: str) -> None:
        text = rest.strip()
        if not text.lower().startswith("name "):
            raise ValueError("expected: setoption name <id> [value <x>]")
        text = text[5:]
        lowered = text.lower()
        at = lowered.find(" value ")
        name, raw = (text[:at], text[at + 7 :]) if at >= 0 else (text, "")
        option = self.options.get(name.strip().lower())
        if option is None:
            return
        if option.name in ("ModelPath", "SyzygyPath"):
            value: Any = "" if raw.strip() in ("", "<empty>") else raw.strip()
        else:
            value = option.parse(raw)
        self._wait_search()
        self.values[option.name] = value
        if option.name == "ModelPath":
            self.evaluator = self.mcts = None
            self._loaded = None

    def _ucinewgame(self, _tokens: Sequence[str], _rest: str) -> None:
        self._wait_search()
        if self.mcts is not None:
            self.mcts.reset()
        self._clock_base = 0.0
        self._game_plies = 0

    def _position(self, tokens: Sequence[str], _rest: str) -> None:
        # A running search has its own copy of the board.
        self.board = parse_position(tokens)

    def _ensure_model(self) -> None:
        """Load the network named by ModelPath unless it is already loaded."""
        path = self.values["ModelPath"]
        if self.evaluator is not None and self._loaded == path:
            return
        if not path:
            raise FileNotFoundError(
                "no model found: train one (manticore train) or set the ModelPath option"
            )
        from manticore.config import resolve_device
        from manticore.engine.evaluator import Evaluator
        from manticore.engine.native import make_search
        from manticore.model.checkpoint import is_trusted, load_model

        device = resolve_device(self.cfg.device)
        file = Path(path).expanduser()
        model, payload = load_model(file, device, safe=not is_trusted(file, self.paths))
        search = self.cfg.search
        if self.evaluator is not None:
            self.evaluator.close()
        evaluator = Evaluator(
            model,
            device,
            batch_size=search.batch,
            cache_size=search.cache_size,
            backend=search.backend,
            precision=search.precision,
        )
        evaluator.warm_up()
        self.evaluator = evaluator
        self.mcts = make_search(evaluator, search, self.tablebase)
        self._loaded = path
        self._tb_loaded = None  # attach the tables to the new search
        shape = model.shape
        # Sent with the first search: some clients reject anything but readyok on isready.
        self._note = (
            f"info string loaded {file.name} ({shape.blocks}x{shape.filters}, "
            f"step {payload.get('step', '?')}) on {device}"
        )

    def _track_game(self, params: dict[str, Any], board: chess.Board) -> None:
        """Keep the largest clock seen this game, the best guess at the starting time."""
        plies = len(board.move_stack)
        if plies < self._game_plies:  # a new game, or the GUI went back
            self._clock_base = 0.0
        self._game_plies = plies
        for key in ("wtime", "btime"):
            if key in params:
                self._clock_base = max(self._clock_base, float(params[key]))

    def _limits_for(
        self, params: dict[str, Any], board: chess.Board, now: float | None = None
    ) -> tuple[SearchLimits, str]:
        """How long to search from ``now`` (when the command arrived), and a note on the
        time plan (empty without clocks)."""
        from manticore.engine.mcts import SearchLimits

        now = time.monotonic() if now is None else now
        if params.get("infinite") or params.get("ponder"):
            return SearchLimits(infinite=True), ""
        if "nodes" in params:
            return SearchLimits(nodes=max(1, params["nodes"])), ""
        if "movetime" in params:
            seconds = max(params["movetime"] - MOVETIME_MARGIN_MS, 1) / 1000
            return SearchLimits(deadline=now + seconds), ""
        white = board.turn == chess.WHITE
        own, opp = ("wtime", "btime") if white else ("btime", "wtime")
        own_inc, opp_inc = ("winc", "binc") if white else ("binc", "winc")
        if own not in params:
            return SearchLimits(nodes=self.cfg.search.nodes), ""
        clock = Clock(
            own_ms=params[own],
            own_inc_ms=params.get(own_inc, 0),
            opp_ms=params.get(opp),
            opp_inc_ms=params.get(opp_inc, 0),
            movestogo=params.get("movestogo"),
            fullmove=board.fullmove_number,
            base_ms=self._clock_base or None,
        )
        search = self.cfg.search
        plan = plan_move(
            clock,
            self.values["MoveOverhead"],
            scale=search.time_scale,
            hard_factor=search.time_hard_factor,
        )
        limits = SearchLimits(
            nodes=self.cfg.search.nodes if plan.emergency else None,
            deadline=now + plan.soft_ms / 1000,
            hard_deadline=now + plan.hard_ms / 1000,
        )
        return limits, f"info string {plan.describe()}"

    def _go(self, tokens: Sequence[str], _rest: str) -> None:
        self._wait_search()
        received = time.monotonic()  # the clock runs from here, model loading included
        params, searchmoves = parse_go(tokens)
        board = self.board.copy()
        self._track_game(params, board)
        try:
            self._ensure_model()
        except Exception as exc:
            self.send(f"info string error: {exc}")
            self.send("bestmove (none)")
            return
        self._ensure_tablebase()
        moves = []
        for text in searchmoves:
            try:
                moves.append(board.parse_uci(text))
            except ValueError:
                pass
        limits, plan = self._limits_for(params, board, received)
        if plan:
            self.send(plan)
        self._ponder_params = dict(params, ponder=False) if params.get("ponder") else None
        self._limits = limits
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._worker, args=(board, limits, moves), name="search", daemon=True
        )
        self._thread.start()

    def _ponderhit(self, _tokens: Sequence[str], _rest: str) -> None:
        if self._limits is None or self._ponder_params is None:
            return
        live, plan = self._limits_for(self._ponder_params, self.board)
        if plan:
            self.send(plan)
        self._limits.nodes = live.nodes
        self._limits.deadline = live.deadline
        self._limits.hard_deadline = live.hard_deadline
        self._limits.infinite = False
        self._ponder_params = None

    def _stop_search(self) -> None:
        thread = self._thread
        if thread is not None:
            self._stop.set()
            thread.join()
            self._thread = None

    def _wait_search(self) -> None:
        """Let a running search finish, as common engines do when a command arrives
        mid-search; an infinite one is stopped, since nothing else would end it."""
        if self._limits is not None and self._limits.infinite:
            self._stop_search()
        elif self._thread is not None:
            self._thread.join()
            self._thread = None

    def _worker(self, board: chess.Board, limits: SearchLimits, moves: list[chess.Move]) -> None:
        if self._note:
            self.send(self._note)
            self._note = ""
        try:
            self._search_move(board, limits, moves)
        except Exception as exc:
            self.send(f"info string error: {exc}")
            traceback.print_exc(file=sys.stderr)
            fallback = next(iter(board.legal_moves), None)
            self.send(f"bestmove {fallback.uci() if fallback else '(none)'}")

    def _search_move(
        self, board: chess.Board, limits: SearchLimits, moves: list[chess.Move]
    ) -> None:
        assert self.mcts is not None
        result = self.mcts.search(
            board, limits, stop=self._stop, on_info=self._send_info, searchmoves=moves or None
        )
        self._send_info(result)
        line = result.best
        if line is None:
            self.send("bestmove (none)")
            return
        ponder = f" ponder {line.pv[1].uci()}" if len(line.pv) > 1 else ""
        self.send(f"bestmove {line.move.uci()}{ponder}")

    def _score(self, q: float, wdl: Sequence[float], mate: int | None) -> str:
        from manticore.engine.mcts import wdl_permille, wdl_to_cp

        text = f"score mate {mate}" if mate is not None else f"score cp {wdl_to_cp(q)}"
        if self.values["UCI_ShowWDL"]:
            text += " wdl {} {} {}".format(*wdl_permille(wdl))
        return text

    def _send_info(self, result: SearchResult) -> None:
        lines = [line for line in result.lines if line.visits > 0] or result.lines[:1]
        ms = max(1, round(result.seconds * 1000))
        for k, line in enumerate(lines[: self.values["MultiPV"]], start=1):
            pv = " ".join(m.uci() for m in line.pv)
            self.send(
                f"info depth {result.depth} seldepth {result.seldepth} multipv {k} "
                f"{self._score(line.q, line.wdl, line.mate)} nodes {result.nodes} "
                f"nps {round(result.nps)} time {ms} pv {pv}"
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="manticore-uci", description="Manticore UCI engine (speaks UCI on stdin/stdout)."
    )
    parser.add_argument("--model", type=Path, help="checkpoint to play with (ModelPath)")
    parser.add_argument("--config", action="append", default=[], metavar="PATH")
    parser.add_argument("--set", action="append", default=[], dest="overrides", metavar="K=V")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    paths = get_paths()
    try:
        cfg = load_config(extra_files=args.config, overrides=args.overrides, paths=paths)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    model = args.model or paths.default_model()
    engine = UciEngine(cfg, paths, model_path=model)
    return engine.run(iter(sys.stdin.readline, ""))


if __name__ == "__main__":
    raise SystemExit(main())
