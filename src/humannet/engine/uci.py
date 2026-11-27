"""UCI front-end: ``uv run python -m humannet.engine.uci`` or ``bin/humannet-uci``.

Options:
  Nodes         search size per move (default ``search.nodes``)
  Player        whose style to play: ``generic`` or a player_id from config/players.yaml
  Temperature   0 plays the top move; above 0 samples from the policy (HumanMode) or from
                the visit counts (search), 1 being the network's own distribution
  HumanMode     one network call per move and a move drawn from the policy: the "plays like
                a human" mode; Nodes and the clock are ignored
  MultiPV       lines reported while searching
  Threads       accepted for GUI compatibility and ignored; the search batches positions
                on one device instead
  ModelPath     network checkpoint (default ``models/best/model.pt``, else the newest
                ``best.pt`` of a training run)
  MoveOverhead  milliseconds held back per move for GUI or network lag
  UCI_ShowWDL   add ``wdl`` (permille) to info lines
  OwnBook       play from the opening book (``models/book.npz``, see
                :mod:`humannet.engine.book`) while it has a move; search mode only

How long a move takes: ``go nodes N`` and ``go movetime T`` are taken as given. With clocks
(``wtime``/``btime``) the budget is about 1/30 of the time left plus 0.8 of the increment,
capped by Nodes. ``go infinite`` and ``go ponder`` run until ``stop`` (or ``ponderhit``).
A bare ``go``, or ``go depth``/``go mate`` which have no meaning for this search, uses Nodes.

``score cp`` is the best move's expected result q = W - L mapped to centipawns by
:func:`humannet.engine.mcts.wdl_to_cp`; ``score mate`` only appears when the mate is certain.

Nothing is written to stdout except UCI; torch is only imported when the model loads (at
``isready`` or the first ``go``), so ``uciok`` comes back at once.
"""

from __future__ import annotations

import argparse
import logging
import math
import random
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

import chess

from humannet import __version__
from humannet.config import GENERIC_PLAYER, Config, ConfigError, load_config, load_players
from humannet.paths import Paths, get_paths

if TYPE_CHECKING:
    from humannet.engine.book import Book
    from humannet.engine.evaluator import Evaluator
    from humannet.engine.mcts import MCTS, SearchLimits, SearchResult

log = logging.getLogger(__name__)

ENGINE_NAME = f"HumanNet {__version__}"
ENGINE_AUTHOR = "the HumanNet project"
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


def time_budget_ms(
    remaining_ms: float, inc_ms: float = 0.0, movestogo: int | None = None, overhead_ms: float = 30
) -> float:
    """Milliseconds to think with ``remaining_ms`` on the clock.

    About 1/30 of the time left (or of the time per move left before ``movestogo``) plus
    0.8 of the increment, never more than 80% of what is left after the overhead, and the
    overhead itself held back.
    """
    divisor = min(30, movestogo + 1) if movestogo else 30
    budget = min(remaining_ms / divisor + 0.8 * inc_ms, 0.8 * max(remaining_ms - overhead_ms, 0.0))
    return max(budget - overhead_ms, 10.0)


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
        player_ids: Sequence[tuple[str, int]] = (),
        out: TextIO | None = None,
        seed: int | None = None,
    ) -> None:
        self.cfg = cfg
        self.paths = paths
        self.out = out or sys.stdout
        self.player_index = {GENERIC_PLAYER: 0, **dict(player_ids)}
        self.options = {
            o.name.lower(): o
            for o in (
                Option("Nodes", "spin", cfg.search.nodes, 1, 100_000_000),
                Option("Player", "combo", GENERIC_PLAYER, choices=list(self.player_index)),
                Option("Temperature", "string", "0"),
                Option("HumanMode", "check", False),
                Option("MultiPV", "spin", 1, 1, 500),
                Option("Threads", "spin", 1, 1, 512),
                Option("ModelPath", "string", str(model_path) if model_path else "<empty>"),
                Option("MoveOverhead", "spin", cfg.search.move_overhead_ms, 0, 10_000),
                Option("UCI_ShowWDL", "check", True),
                Option("OwnBook", "check", cfg.book.enabled),
            )
        }
        self.values: dict[str, Any] = {o.name: o.default for o in self.options.values()}
        self.values["Temperature"] = 0.0
        self.values["ModelPath"] = str(model_path) if model_path else ""
        self.board = chess.Board()
        self.rng = random.Random(seed)
        self.evaluator: Evaluator | None = None
        self.mcts: MCTS | None = None
        self._loaded: str | None = None
        self._out_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._limits: SearchLimits | None = None
        self._ponder_params: dict[str, Any] | None = None
        self._note = ""
        self._book: Book | None = None
        self._book_tried = False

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
        if option.name == "Temperature":
            value: Any = float(raw)
            if not math.isfinite(value) or value < 0:
                raise ValueError("Temperature must be a number >= 0")
        elif option.name == "ModelPath":
            value = "" if raw.strip() in ("", "<empty>") else raw.strip()
        else:
            value = option.parse(raw)
        self._wait_search()
        self.values[option.name] = value
        if option.name == "ModelPath":
            self.evaluator = self.mcts = None
            self._loaded = None
        elif option.name == "Player" and self.mcts is not None:
            self.mcts.player = self._player()

    def _ucinewgame(self, _tokens: Sequence[str], _rest: str) -> None:
        self._wait_search()
        if self.mcts is not None:
            self.mcts.reset()

    def _position(self, tokens: Sequence[str], _rest: str) -> None:
        # A running search has its own copy of the board.
        self.board = parse_position(tokens)

    def _player(self) -> int:
        return self.player_index[self.values["Player"]]

    def _ensure_model(self) -> None:
        """Load the network named by ModelPath unless it is already loaded."""
        path = self.values["ModelPath"]
        if self.evaluator is not None and self._loaded == path:
            return
        if not path:
            raise FileNotFoundError(
                "no model found: train one (humannet train) or set the ModelPath option"
            )
        from humannet.config import resolve_device
        from humannet.engine.evaluator import Evaluator
        from humannet.engine.mcts import MCTS
        from humannet.model.checkpoint import is_trusted, load_model

        device = resolve_device(self.cfg.device)
        file = Path(path).expanduser()
        model, payload = load_model(file, device, safe=not is_trusted(file, self.paths))
        if max(self.player_index.values()) >= model.shape.num_players:
            raise ValueError(f"{file} has room for {model.shape.num_players} players only")
        search = self.cfg.search
        if self.evaluator is not None:
            self.evaluator.close()
        evaluator = Evaluator(
            model,
            device,
            batch_size=search.batch,
            cache_size=search.cache_size,
            backend=search.backend,
        )
        evaluator.warm_up()
        self.evaluator = evaluator
        self.mcts = MCTS.from_config(evaluator, search, player=self._player())
        self._loaded = path
        shape = model.shape
        # Sent with the first search: some clients reject anything but readyok on isready.
        self._note = (
            f"info string loaded {file.name} ({shape.blocks}x{shape.filters}, "
            f"step {payload.get('step', '?')}) on {device}"
        )

    def _limits_for(self, params: dict[str, Any], turn: chess.Color) -> SearchLimits:
        from humannet.engine.mcts import SearchLimits

        now = time.monotonic()
        if params.get("infinite") or params.get("ponder"):
            return SearchLimits(infinite=True)
        if "nodes" in params:
            return SearchLimits(nodes=max(1, params["nodes"]))
        if "movetime" in params:
            seconds = max(params["movetime"] - MOVETIME_MARGIN_MS, 1) / 1000
            return SearchLimits(deadline=now + seconds)
        clock, inc = ("wtime", "winc") if turn == chess.WHITE else ("btime", "binc")
        if clock in params:
            budget = time_budget_ms(
                params[clock],
                params.get(inc, 0),
                params.get("movestogo"),
                self.values["MoveOverhead"],
            )
            return SearchLimits(nodes=self.values["Nodes"], deadline=now + budget / 1000)
        return SearchLimits(nodes=self.values["Nodes"])

    def _book_move(
        self, board: chess.Board, params: dict[str, Any], searchmoves: list[str]
    ) -> bool:
        """Answer from the opening book if it has a move here; True if it did."""
        if (
            not self.values["OwnBook"]
            or self.values["HumanMode"]
            or searchmoves
            or params.get("infinite")
            or params.get("ponder")
        ):
            return False
        if not self._book_tried:
            self._book_tried = True
            from humannet.engine.book import Book

            if self.paths.book.is_file():
                try:
                    self._book = Book.load(self.paths.book)
                except (OSError, ValueError, KeyError) as exc:
                    self.send(f"info string book not loaded: {exc}")
        if self._book is None:
            return False
        choice = self._book.choose(board, self.cfg.book, self.rng)
        if choice is None:
            return False
        self.send(
            f"info string book {choice.move.uci()} ({choice.games:,} games, "
            f"score {choice.score:.3f}, excess {choice.excess:+.3f})"
        )
        self.send(f"info depth 1 nodes 0 time 0 pv {choice.move.uci()}")
        self.send(f"bestmove {choice.move.uci()}")
        return True

    def _go(self, tokens: Sequence[str], _rest: str) -> None:
        self._wait_search()
        params, searchmoves = parse_go(tokens)
        board = self.board.copy()
        if self._book_move(board, params, searchmoves):
            return
        try:
            self._ensure_model()
        except Exception as exc:
            self.send(f"info string error: {exc}")
            self.send("bestmove (none)")
            return
        moves = []
        for text in searchmoves:
            try:
                moves.append(board.parse_uci(text))
            except ValueError:
                pass
        limits = self._limits_for(params, board.turn)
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
        live = self._limits_for(self._ponder_params, self.board.turn)
        self._limits.nodes = live.nodes
        self._limits.deadline = live.deadline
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
            if self.values["HumanMode"]:
                self._human_move(board, limits)
            else:
                self._search_move(board, limits, moves)
        except Exception as exc:
            self.send(f"info string error: {exc}")
            traceback.print_exc(file=sys.stderr)
            fallback = next(iter(board.legal_moves), None)
            self.send(f"bestmove {fallback.uci() if fallback else '(none)'}")

    def _wait_while_infinite(self, limits: SearchLimits) -> None:
        while limits.infinite and not self._stop.is_set():
            self._stop.wait(0.01)

    def _human_move(self, board: chess.Board, limits: SearchLimits) -> None:
        from humannet.engine.mcts import policy_choice

        assert self.evaluator is not None
        started = time.monotonic()
        temperature = self.values["Temperature"]
        choice = policy_choice(self.evaluator, board, self._player(), temperature, self.rng)
        self._wait_while_infinite(limits)
        if choice is None:
            self.send("bestmove (none)")
            return
        ms = max(1, round((time.monotonic() - started) * 1000))
        pairs = zip(choice.priors.tolist(), choice.moves, strict=True)
        top = sorted(pairs, key=lambda pair: pair[0], reverse=True)[:5]
        self.send("info string policy " + " ".join(f"{m.uci()} {p:.1%}" for p, m in top))
        self.send(
            f"info depth 1 seldepth 1 multipv 1 {self._score(choice.q, choice.wdl, None)} "
            f"nodes 1 nps {round(1000 / ms)} time {ms} pv {choice.move.uci()}"
        )
        self.send(f"bestmove {choice.move.uci()}")

    def _search_move(
        self, board: chess.Board, limits: SearchLimits, moves: list[chess.Move]
    ) -> None:
        from humannet.engine.mcts import pick_move

        assert self.mcts is not None
        result = self.mcts.search(
            board, limits, stop=self._stop, on_info=self._send_info, searchmoves=moves or None
        )
        self._send_info(result)
        line = pick_move(result, self.values["Temperature"], self.rng)
        if line is None:
            self.send("bestmove (none)")
            return
        ponder = f" ponder {line.pv[1].uci()}" if len(line.pv) > 1 else ""
        self.send(f"bestmove {line.move.uci()}{ponder}")

    def _score(self, q: float, wdl: Sequence[float], mate: int | None) -> str:
        from humannet.engine.mcts import wdl_permille, wdl_to_cp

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
        prog="humannet-uci", description="HumanNet UCI engine (speaks UCI on stdin/stdout)."
    )
    parser.add_argument("--model", type=Path, help="checkpoint to play with (ModelPath)")
    parser.add_argument("--config", action="append", default=[], metavar="PATH")
    parser.add_argument("--set", action="append", default=[], dest="overrides", metavar="K=V")
    parser.add_argument("--seed", type=int, help="seed for sampled moves (default: random)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    paths = get_paths()
    try:
        cfg = load_config(extra_files=args.config, overrides=args.overrides, paths=paths)
        players = load_players(paths=paths)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    model = args.model or paths.default_model()
    engine = UciEngine(
        cfg,
        paths,
        model_path=model,
        player_ids=[(p.player_id, p.index) for p in players],
        seed=args.seed,
    )
    return engine.run(iter(sys.stdin.readline, ""))


if __name__ == "__main__":
    raise SystemExit(main())
