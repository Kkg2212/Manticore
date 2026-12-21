"""Engine-vs-engine matches through python-chess.

Each opening is played twice, colours swapped. A game ends by the rules (checkmate,
stalemate, insufficient material, and threefold repetition or the fifty-move rule, both
claimed at once) or by conservative adjudication:

  resign  both engines' own scores agree one side is at least ``resign_cp`` ahead, for
          ``resign_plies`` plies in a row
  draw    once ``draw_min_ply`` plies are played, both engines put the score within
          ``draw_cp`` of zero for ``draw_plies`` plies in a row
  length  ``max_plies`` plies without a result is a draw

An illegal move, no move, a timeout or a crash loses the game for that engine (the engine is
restarted for the next game). Every game is appended to ``<out>/matches/<name>.pgn`` as soon
as it ends, and summarised in ``<out>/<name>.games.jsonl``.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import chess
import chess.engine
import chess.pgn

from manticore.config import BenchConfig, EvalConfig
from manticore.eval.bench import bench_command
from manticore.eval.openings import Opening
from manticore.eval.sprt import (
    PENTANOMIAL_SCORES,
    SPRT,
    TRINOMIAL_SCORES,
    EloEstimate,
    elo_estimate,
    llr_pentanomial,
)
from manticore.paths import Paths

MATE_CP = 100_000
START_TIMEOUT = 120.0


@dataclass
class EngineSpec:
    """How to start and drive one engine."""

    name: str
    command: list[str]
    limit: chess.engine.Limit
    options: dict[str, Any] = field(default_factory=dict)
    cwd: str | None = None
    clock: tuple[float, float] | None = None  # (base, increment) in seconds; beats limit

    def describe(self) -> str:
        parts = []
        if self.clock is not None:
            parts.append(f"clock {self.clock[0]:g}+{self.clock[1]:g}")
        elif self.limit.nodes is not None:
            parts.append(f"nodes {self.limit.nodes}")
        elif self.limit.time is not None:
            parts.append(f"movetime {round(self.limit.time * 1000)}ms")
        parts += [f"{k}={v}" for k, v in self.options.items() if k not in ("Threads", "Hash")]
        return ", ".join(parts)


def manticore_spec(
    model: Path,
    *,
    name: str = "Manticore",
    movetime_ms: int | None = None,
    nodes: int | None = None,
    extra_args: Sequence[str] = (),
) -> EngineSpec:
    """Our UCI engine in a subprocess. ``nodes`` beats ``movetime_ms``."""
    if nodes is not None:
        limit = chess.engine.Limit(nodes=nodes)
    elif movetime_ms is not None:
        limit = chess.engine.Limit(time=movetime_ms / 1000)
    else:
        raise ValueError("give movetime_ms or nodes")
    options: dict[str, Any] = {}
    command = [sys.executable, "-m", "manticore.engine.uci", "--model", str(model), *extra_args]
    return EngineSpec(name, command, limit, options)


def bench_spec(
    paths: Paths, cfg: BenchConfig, *, movetime_ms: int, elo: int | None = None
) -> EngineSpec:
    """The benchmark engine, at full strength or limited to ``elo``."""
    options: dict[str, Any] = {"Threads": cfg.threads, "Hash": cfg.hash_mb}
    name = "Stockfish"
    if elo:
        options.update(UCI_LimitStrength=True, UCI_Elo=elo)
        name = f"Stockfish {elo}"
    limit = chess.engine.Limit(time=movetime_ms / 1000)
    return EngineSpec(name, bench_command(paths, cfg.node), limit, options, str(paths.bench))


@dataclass(frozen=True)
class Adjudication:
    resign_cp: int = 1000
    resign_plies: int = 8
    draw_cp: int = 10
    draw_plies: int = 12
    draw_min_ply: int = 80
    max_plies: int = 400

    @classmethod
    def from_config(cls, cfg: EvalConfig) -> Adjudication:
        return cls(
            cfg.resign_cp,
            cfg.resign_plies,
            cfg.draw_cp,
            cfg.draw_plies,
            cfg.draw_min_ply,
            cfg.max_plies,
        )


def adjudicate(scores: Sequence[int | None], ply: int, rules: Adjudication) -> tuple[str, str]:
    """``(result, reason)`` if the game should be adjudicated now, else ``("", "")``.

    ``scores`` are the engines' scores in centipawns from White's side, one per engine move
    (None when an engine reported none); ``ply`` is the game's length so far, opening
    included.
    """
    recent = scores[-rules.resign_plies :]
    if len(recent) == rules.resign_plies and all(s is not None for s in recent):
        if all(s >= rules.resign_cp for s in recent):  # type: ignore[operator]
            return "1-0", f"both engines agree White is {rules.resign_cp}+ cp ahead"
        if all(s <= -rules.resign_cp for s in recent):  # type: ignore[operator]
            return "0-1", f"both engines agree Black is {rules.resign_cp}+ cp ahead"
    recent = scores[-rules.draw_plies :]
    if ply >= rules.draw_min_ply and len(recent) == rules.draw_plies:
        if all(s is not None and abs(s) <= rules.draw_cp for s in recent):
            return "1/2-1/2", f"both engines score it within {rules.draw_cp} cp of a draw"
    if ply >= rules.max_plies:
        return "1/2-1/2", f"no result after {rules.max_plies} plies"
    return "", ""


@dataclass
class GameResult:
    round: int
    opening: int
    candidate_white: bool
    result: str
    termination: str  # PGN Termination tag
    reason: str
    plies: int
    illegal: str | None = None
    seconds: float = 0.0

    @property
    def candidate_points(self) -> float:
        white = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[self.result]
        return white if self.candidate_white else 1.0 - white


class _Engine:
    """A running engine, restarted after a crash."""

    def __init__(self, spec: EngineSpec) -> None:
        self.spec = spec
        self.engine: chess.engine.SimpleEngine | None = None
        self.crashes = 0

    def start(self) -> chess.engine.SimpleEngine:
        if self.engine is None:
            engine = chess.engine.SimpleEngine.popen_uci(
                self.spec.command, timeout=START_TIMEOUT, cwd=self.spec.cwd
            )
            try:
                engine.configure(self.spec.options)
                engine.ping()  # our engine loads its network here
            except Exception:
                engine.close()
                raise
            self.engine = engine
        return self.engine

    def discard(self) -> None:
        self.crashes += 1
        self.close()

    def close(self) -> None:
        if self.engine is not None:
            try:
                self.engine.quit()
            except Exception:
                self.engine.close()
            self.engine = None


def _comment(score: chess.engine.PovScore | None, info: dict[str, Any], seconds: float) -> str:
    text = ""
    if score is not None:
        mate = score.relative.mate()
        if mate is not None:
            text = f"{'+' if mate > 0 else '-'}M{abs(mate)}"
        else:
            text = f"{score.relative.score() / 100:+.2f}"
        if "depth" in info:
            text += f"/{info['depth']}"
    return f"{text} {seconds:.2f}s".strip()


def _clock_limit(
    spec: EngineSpec, clocks: dict[chess.Color, float | None], turn: chess.Color
) -> chess.engine.Limit | None:
    """The ``go wtime ... btime ...`` limit for an engine playing on a clock, else None.
    An opponent without a clock is shown the mover's."""
    if spec.clock is None:
        return None
    own = clocks[turn]
    other = clocks[not turn]
    inc = spec.clock[1]
    white, black = (own, other) if turn == chess.WHITE else (other, own)
    return chess.engine.Limit(
        white_clock=white if white is not None else own,
        black_clock=black if black is not None else own,
        white_inc=inc,
        black_inc=inc,
    )


def play_game(
    white: _Engine,
    black: _Engine,
    opening: Opening,
    rules: Adjudication,
) -> tuple[chess.pgn.Game, GameResult]:
    """Play one game from ``opening``. The GameResult's round/opening/colour fields are
    filled in by the caller."""
    board = opening.board()
    game = chess.pgn.Game()
    node: chess.pgn.GameNode = game
    for move in board.move_stack:
        node = node.add_variation(move, comment="book")
    scores: list[int | None] = []
    engines = {chess.WHITE: white, chess.BLACK: black}
    marker = object()  # makes python-chess send ucinewgame once per game
    # Seconds left on each side's clock, for engines playing with one (EngineSpec.clock).
    clocks = {
        colour: engine.spec.clock[0] if engine.spec.clock else None
        for colour, engine in engines.items()
    }
    started = time.monotonic()
    result = termination = reason = ""
    illegal = None
    while True:
        outcome = board.outcome(claim_draw=True)
        if outcome is not None:
            result, termination = outcome.result(), "normal"
            reason = outcome.termination.name.lower().replace("_", " ")
            break
        mover = engines[board.turn]
        side = "White" if board.turn == chess.WHITE else "Black"
        loss = "0-1" if board.turn == chess.WHITE else "1-0"
        limit = _clock_limit(mover.spec, clocks, board.turn) or mover.spec.limit
        t0 = time.monotonic()
        try:
            engine = mover.start()
            t0 = time.monotonic()  # starting the engine (loading its network) is free
            played = engine.play(board, limit, info=chess.engine.INFO_SCORE, game=marker)
        except chess.engine.EngineTerminatedError:
            mover.discard()
            result, termination, reason = loss, "abandoned", f"{side} engine crashed"
            break
        except (TimeoutError, chess.engine.EngineError) as exc:
            mover.discard()
            seconds = time.monotonic() - t0
            flagged = clocks[board.turn] is not None and seconds > clocks[board.turn]
            infraction = isinstance(exc, chess.engine.EngineError) and not flagged
            termination = "rules infraction" if infraction else "time forfeit"
            result, reason = loss, f"{side} engine: {exc}"
            illegal = mover.spec.name if infraction else None
            break
        seconds = time.monotonic() - t0
        if mover.spec.clock is not None:
            left = clocks[board.turn] - seconds  # type: ignore[operator]
            if left < 0:
                result, termination = loss, "time forfeit"
                reason = f"{side} lost on time ({seconds:.2f}s for the move)"
                break
            clocks[board.turn] = left + mover.spec.clock[1]
        move = played.move
        if move is None or move not in board.legal_moves:
            result, termination = loss, "rules infraction"
            reason = f"{side} played an illegal move ({move})"
            illegal = mover.spec.name
            break
        score = played.info.get("score")
        scores.append(None if score is None else score.white().score(mate_score=MATE_CP))
        board.push(move)
        node = node.add_variation(move, comment=_comment(score, played.info, seconds))
        verdict, why = adjudicate(scores, len(board.move_stack), rules)
        if verdict:
            result, termination, reason = verdict, "adjudication", why
            break
    game.headers["Result"] = result
    game.headers["Termination"] = termination
    if reason:
        game.end().comment = (game.end().comment + " " if game.end().comment else "") + reason
    plies = len(board.move_stack)
    record = GameResult(0, 0, True, result, termination, reason, plies, illegal)
    record.seconds = round(time.monotonic() - started, 1)
    return game, record


@dataclass
class MatchResult:
    name: str
    candidate: str
    opponent: str
    games: list[GameResult] = field(default_factory=list)
    sprt: str | None = None
    llr: float | None = None
    crashes: dict[str, int] = field(default_factory=dict)

    @property
    def wins(self) -> int:
        return sum(g.candidate_points == 1.0 for g in self.games)

    @property
    def draws(self) -> int:
        return sum(g.candidate_points == 0.5 for g in self.games)

    @property
    def losses(self) -> int:
        return sum(g.candidate_points == 0.0 for g in self.games)

    @property
    def points(self) -> float:
        return sum(g.candidate_points for g in self.games)

    def pentanomial(self) -> list[int]:
        """Pairs by candidate points scored in them (0, 0.5, 1, 1.5, 2)."""
        pairs = [0] * 5
        by_opening: dict[int, list[GameResult]] = {}
        for g in self.games:
            by_opening.setdefault(g.round // 2, []).append(g)
        for pair in by_opening.values():
            if len(pair) == 2:
                pairs[round(2 * sum(g.candidate_points for g in pair))] += 1
        return pairs

    def elo(self) -> EloEstimate:
        """Elo of the candidate over the opponent: from pairs when there are any."""
        pairs = self.pentanomial()
        if sum(pairs):
            return elo_estimate(pairs, PENTANOMIAL_SCORES)
        return elo_estimate((self.losses, self.draws, self.wins), TRINOMIAL_SCORES)

    @property
    def illegal_moves(self) -> dict[str, int]:
        return dict(Counter(g.illegal for g in self.games if g.illegal))

    def summary(self) -> dict[str, Any]:
        elo = self.elo()
        return {
            "name": self.name,
            "candidate": self.candidate,
            "opponent": self.opponent,
            "games": len(self.games),
            "wins": self.wins,
            "draws": self.draws,
            "losses": self.losses,
            "points": self.points,
            "score": self.points / len(self.games) if self.games else None,
            "elo": elo.elo,
            "elo_low": elo.low,
            "elo_high": elo.high,
            "pentanomial": self.pentanomial(),
            "llr": self.llr,
            "sprt": self.sprt,
            "illegal_moves": self.illegal_moves,
            "crashes": self.crashes,
            "terminations": dict(Counter(g.termination for g in self.games)),
            "avg_plies": sum(g.plies for g in self.games) / len(self.games) if self.games else 0,
        }


def _headers(
    game: chess.pgn.Game, name: str, rnd: int, white: EngineSpec, black: EngineSpec
) -> None:
    game.headers["Event"] = name
    game.headers["Site"] = "Manticore eval"
    game.headers["Date"] = datetime.now(UTC).strftime("%Y.%m.%d")
    game.headers["Round"] = str(rnd)
    game.headers["White"] = white.name
    game.headers["Black"] = black.name
    game.headers["WhiteSettings"] = white.describe()
    game.headers["BlackSettings"] = black.describe()


def run_match(
    candidate: EngineSpec,
    opponent: EngineSpec,
    openings: Sequence[Opening],
    *,
    games: int,
    out_dir: Path,
    name: str,
    rules: Adjudication,
    sprt: SPRT | None = None,
    log: Callable[[str], None] = print,
) -> MatchResult:
    """Play ``games`` games (two per opening, colours swapped) and write PGNs and a summary.

    With ``sprt`` the match stops after any completed pair once the test decides.
    """
    if candidate.name == opponent.name:
        raise ValueError("the two engines need different names")
    pgn_path = out_dir / "matches" / f"{name}.pgn"
    jsonl_path = out_dir / f"{name}.games.jsonl"
    pgn_path.parent.mkdir(parents=True, exist_ok=True)
    for path in (pgn_path, jsonl_path):
        path.unlink(missing_ok=True)
    ours, theirs = _Engine(candidate), _Engine(opponent)
    match = MatchResult(name, candidate.name, opponent.name)
    try:
        ours.start()
        theirs.start()
        for rnd in range(games):
            index = (rnd // 2) % len(openings)
            candidate_white = rnd % 2 == 0
            white, black = (ours, theirs) if candidate_white else (theirs, ours)
            game, record = play_game(white, black, openings[index], rules)
            record.round, record.opening, record.candidate_white = rnd, index, candidate_white
            _headers(game, name, rnd + 1, white.spec, black.spec)
            with open(pgn_path, "a", encoding="utf-8") as fh:
                print(game, file=fh, end="\n\n")
            with open(jsonl_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(record)) + "\n")
            match.games.append(record)
            log(
                f"{name} game {rnd + 1}/{games}: {white.spec.name} - {black.spec.name} "
                f"{record.result} ({record.termination}: {record.reason}, {record.plies} plies) "
                f"| {candidate.name} {match.points:g}/{len(match.games)}"
            )
            if sprt is not None and rnd % 2 == 1:
                match.llr = llr_pentanomial(match.pentanomial(), sprt.elo0, sprt.elo1)
                match.sprt = sprt.status(match.llr, len(match.games))
                if match.sprt != "continue":
                    break
    finally:
        ours.close()
        theirs.close()
        match.crashes = {candidate.name: ours.crashes, opponent.name: theirs.crashes}
    summary = match.summary()
    (out_dir / f"{name}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return match
