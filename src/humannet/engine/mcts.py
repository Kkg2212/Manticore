"""PUCT Monte Carlo tree search over the network's move priors and W/D/L values.

Every expanded node keeps, per legal move: the prior ``P``, visits ``N``, value sum ``W``
and draw-probability sum ``D``. Values are always from the point of view of the side
choosing at that node, in [-1, 1] (win minus loss). The search descends by

    Q(a) + c * P(a) * sqrt(N_node) / (1 + N(a))
    c = c_puct + c_puct_factor * ln((N_node + c_puct_base) / c_puct_base)

(``c_puct_factor`` 0 keeps c constant) where a move not visited yet gets
Q = Q(node) - fpu_reduction * sqrt(sum of P over the visited moves) (first-play urgency).
``P`` is the network's policy over the legal moves, sharpened or flattened by
``policy_temperature`` (P ~ policy ** (1 / T); 1 = as trained).

Leaves are gathered ``batch`` at a time: each path taken adds a virtual loss (a visit with
value -1) so the next descent spreads out, and the real value replaces it once the batch
has been through the network.

Game ends are scored exactly: checkmate, stalemate, insufficient material, the fifty-move
rule (halfmove clock >= 100, counted as claimed) and threefold repetition, using
python-chess and the full game history. There is no Dirichlet noise: nothing here
generates training data.

The engine's player id is used for positions where the engine's side is to move. The
opponent's moves are predicted as a generic human (id 0), since that is who the network
saw on the other side of the board in training. Values are always the generic ones (see
:mod:`humannet.engine.evaluator`).

The tree is kept between searches: when the next position follows from the previous root
by moves already in the tree, that subtree becomes the new root.

When the evaluator can run a batch in the background (the CoreML backend), the search keeps
one batch in flight: it walks the tree for the next batch, with the virtual losses of the
pending one still in place, while the network works on the current batch. Each of the two
batches is then half of ``batch``, so no more than ``batch`` leaves are ever pending: with
twice as many virtual losses outstanding the search spreads out and, at equal nodes, played
about 90 Elo weaker in testing.
"""

from __future__ import annotations

import math
import random
import threading
import time
from collections.abc import Callable, Hashable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field

import chess
import numpy as np

from humannet.config import SearchConfig
from humannet.engine.evaluator import Evaluation, Evaluator

# Shared Move objects; a fresh list of moves for every node would cost ~3 KB each.
_MOVES: dict[chess.Move, chess.Move] = {}


def legal_moves(board: chess.Board) -> list[chess.Move]:
    return [_MOVES.setdefault(m, m) for m in board.legal_moves]


def terminal_value(board: chess.Board, moves: Sequence[chess.Move]) -> tuple[float, float] | None:
    """``(value, draw)`` for the side to move if the game is over, else None."""
    if not moves:
        return (-1.0, 0.0) if board.is_check() else (0.0, 1.0)
    if board.is_insufficient_material() or board.halfmove_clock >= 100:
        return 0.0, 1.0
    if board.is_repetition(3):
        return 0.0, 1.0
    return None


def wdl_to_cp(q: float) -> int:
    """Centipawns for an expected result ``q`` = win - loss in [-1, 1].

    ``90 * tan(1.5637541897 * q)``: 37 cp at q = 0.25, 89 at 0.5, 214 at 0.75, 546 at 0.9,
    1,053 at 0.95 and 12,780 at q = 1, so even a certain win stays a finite number.
    """
    return round(90.0 * math.tan(1.5637541897 * max(-1.0, min(1.0, q))))


def wdl_from_q(q: float, d: float) -> tuple[float, float, float]:
    """Win/draw/loss probabilities from an expected result and a draw probability."""
    d = min(max(d, 0.0), 1.0)
    w = min(max((1.0 + q - d) / 2.0, 0.0), 1.0)
    loss = min(max((1.0 - q - d) / 2.0, 0.0), 1.0)
    total = w + d + loss
    return (w / total, d / total, loss / total) if total else (0.0, 1.0, 0.0)


def wdl_permille(wdl: Sequence[float]) -> tuple[int, int, int]:
    """W/D/L as whole permille that add up to exactly 1000."""
    w = round(wdl[0] * 1000)
    loss = round(wdl[2] * 1000)
    w, loss = min(w, 1000), min(loss, 1000 - min(w, 1000))
    return w, 1000 - w - loss, loss


class Node:
    """A position in the tree with per-move statistics."""

    __slots__ = (
        "moves",
        "P",
        "N",
        "W",
        "D",
        "children",
        "n_total",
        "visits",
        "value_sum",
        "draw_sum",
        "wdl",
        "terminal",
    )

    def __init__(self, moves: list[chess.Move], evaluation: Evaluation) -> None:
        k = len(moves)
        self.moves = moves
        self.P = evaluation.priors.astype(np.float64)
        self.N = np.zeros(k)
        self.W = np.zeros(k)
        self.D = np.zeros(k)
        self.children: list[Node | None] = [None] * k
        self.n_total = 0  # sum of N, virtual visits included
        self.visits = 1  # real visits, including the node's own evaluation
        self.value_sum = evaluation.value
        self.draw_sum = float(evaluation.wdl[1])
        self.wdl = evaluation.wdl
        self.terminal: tuple[float, float] | None = None

    @classmethod
    def game_over(cls, value: float, draw: float) -> Node:
        wdl = np.array(wdl_from_q(value, draw), dtype=np.float32)
        node = cls([], Evaluation(np.zeros(0, dtype=np.float32), wdl))
        node.terminal = (value, draw)
        return node

    @property
    def q(self) -> float:
        return self.value_sum / self.visits


@dataclass
class SearchLimits:
    """When to stop. ``deadline`` is a ``time.monotonic()`` value; another thread may
    change it (UCI ``ponderhit``), as it may ``infinite``."""

    nodes: int | None = None
    deadline: float | None = None
    infinite: bool = False


@dataclass
class Line:
    """One root move with its statistics. ``q`` and ``wdl`` are for the side to move at
    the root; ``mate`` is moves to mate (negative: getting mated) when it is certain."""

    move: chess.Move
    visits: int
    prior: float
    q: float
    wdl: tuple[float, float, float]
    pv: list[chess.Move]
    mate: int | None = None

    @property
    def cp(self) -> int:
        return wdl_to_cp(self.q)


@dataclass
class SearchResult:
    lines: list[Line]
    nodes: int
    playouts: int
    seconds: float
    depth: int
    seldepth: int
    root_wdl: tuple[float, float, float]
    tree_reused: int = 0
    stats: dict[str, float] = field(default_factory=dict)

    @property
    def best(self) -> Line | None:
        return self.lines[0] if self.lines else None

    @property
    def nps(self) -> float:
        return self.playouts / self.seconds if self.seconds > 0 else 0.0


@dataclass
class _Batch:
    """Leaves waiting for the network, with what is needed to expand them afterwards."""

    paths: list[list[tuple[Node, int]]] = field(default_factory=list)
    parents: list[tuple[Node, int]] = field(default_factory=list)
    moves: list[list[chess.Move]] = field(default_factory=list)
    planes: list[np.ndarray] = field(default_factory=list)
    players: list[int] = field(default_factory=list)
    turns: list[chess.Color] = field(default_factory=list)
    keys: list[Hashable] = field(default_factory=list)
    future: Future | None = None

    def __len__(self) -> int:
        return len(self.paths)


class MCTS:
    """PUCT search with batched evaluation, tree reuse and a transposition cache (the
    evaluator's)."""

    def __init__(
        self,
        evaluator: Evaluator,
        *,
        c_puct: float = 2.0,
        fpu_reduction: float = 0.25,
        c_puct_base: float = 19652.0,
        c_puct_factor: float = 0.0,
        policy_temperature: float = 1.0,
        batch: int = 32,
        max_tree_nodes: int = 1_000_000,
        player: int = 0,
    ) -> None:
        self.evaluator = evaluator
        self.c_puct = c_puct
        self.fpu_reduction = fpu_reduction
        self.c_puct_base = c_puct_base
        self.c_puct_factor = c_puct_factor
        self.policy_temperature = policy_temperature
        self.batch = batch
        self.max_tree_nodes = max_tree_nodes
        self._player = player
        self.root: Node | None = None
        self._root_start = ""
        self._root_stack: tuple[chess.Move, ...] = ()
        self._root_turn = chess.WHITE

    @classmethod
    def from_config(cls, evaluator: Evaluator, cfg: SearchConfig, player: int = 0) -> MCTS:
        return cls(
            evaluator,
            c_puct=cfg.c_puct,
            fpu_reduction=cfg.fpu_reduction,
            c_puct_base=cfg.c_puct_base,
            c_puct_factor=cfg.c_puct_factor,
            policy_temperature=cfg.policy_temperature,
            batch=cfg.batch,
            max_tree_nodes=cfg.max_tree_nodes,
            player=player,
        )

    @property
    def player(self) -> int:
        return self._player

    @player.setter
    def player(self, value: int) -> None:
        if value != self._player:
            self.reset()
        self._player = value

    def reset(self) -> None:
        """Forget the tree (new game, new player or new network)."""
        self.root = None
        self._root_stack = ()

    def _reuse(self, board: chess.Board, start: str) -> Node | None:
        """The subtree for ``board`` if it follows from the previous root, else None."""
        node = self.root
        old = self._root_stack
        stack = board.move_stack
        if node is None or start != self._root_start or len(stack) < len(old):
            return None
        if self._player and board.turn != self._root_turn:
            return None
        if tuple(stack[: len(old)]) != old:
            return None
        for move in stack[len(old) :]:
            try:
                i = node.moves.index(move)
            except ValueError:
                return None
            child = node.children[i]
            if child is None or child.terminal is not None:
                return None
            node = child
        return node

    def _node(self, moves: list[chess.Move], evaluation: Evaluation) -> Node:
        node = Node(moves, evaluation)
        if self.policy_temperature != 1.0 and len(moves) > 1:
            p = np.power(np.maximum(node.P, 1e-30), 1.0 / self.policy_temperature)
            node.P = p / p.sum()
        return node

    def _player_for(self, turn: chess.Color) -> int:
        return self._player if turn == self._root_turn else 0

    def search(
        self,
        board: chess.Board,
        limits: SearchLimits,
        *,
        stop: threading.Event | None = None,
        on_info: Callable[[SearchResult], None] | None = None,
        info_every: float = 1.0,
        searchmoves: Sequence[chess.Move] | None = None,
    ) -> SearchResult:
        """Search ``board`` (with its move stack) until a limit is hit or ``stop`` is set.

        With ``limits.infinite`` it only returns once ``stop`` is set, as UCI requires,
        even if the tree is full or there is a single legal move.
        """
        started = time.monotonic()
        start_fen = board.root().fen()
        root = self._reuse(board, start_fen)
        reused = 0 if root is None else root.visits
        work = board.copy()
        self._root_turn = board.turn
        if root is None:
            moves = legal_moves(work)
            over = terminal_value(work, moves)
            if over is not None:
                self.reset()
                wdl = wdl_from_q(*over)
                return SearchResult([], 1, 0, time.monotonic() - started, 0, 0, wdl)
            evaluation = self.evaluator.evaluate([work], [self._player])[0]
            root = self._node(moves, evaluation)
        self.root = root
        self._root_start = start_fen
        self._root_stack = tuple(board.move_stack)

        mask = None
        if searchmoves:
            wanted = set(searchmoves)
            mask = np.array([m in wanted for m in root.moves])
            if not mask.any():
                mask = None
        choices = int(mask.sum()) if mask is not None else len(root.moves)

        playouts = depth_sum = seldepth = 0
        batch_time = 0.0
        last_info = started
        pipelined = self.evaluator.overlaps
        inflight: _Batch | None = None
        while True:
            if stop is not None and stop.is_set():
                break
            now = time.monotonic()
            if limits.deadline is not None and now + batch_time >= limits.deadline:
                break
            waiting = len(inflight) if inflight is not None else 0
            if limits.nodes is not None and root.visits + waiting >= limits.nodes:
                break
            settled = (
                choices < 2
                or root.visits >= self.max_tree_nodes
                or self._decided(root, mask, limits, now, started, playouts)
            )
            if settled:
                if limits.infinite and stop is not None:
                    if inflight is not None:
                        playouts += self._expand(inflight)
                        inflight = None
                    stop.wait(0.01)
                    continue
                break
            want = max(1, self.batch // 2) if pipelined else self.batch
            if limits.nodes is not None:
                want = min(want, limits.nodes - root.visits - waiting)
            t0 = time.monotonic()
            batch, done, dsum, dmax = self._gather(work, root, want, mask, inflight)
            if len(batch):
                batch.future = self.evaluator.submit(batch.planes, batch.players)
            if inflight is not None:
                done += self._expand(inflight)
                inflight = None
            if len(batch):
                if pipelined:
                    inflight = batch
                else:
                    done += self._expand(batch)
            batch_time = time.monotonic() - t0
            playouts += done
            depth_sum += dsum
            seldepth = max(seldepth, dmax)
            if on_info is not None and time.monotonic() - last_info >= info_every:
                last_info = time.monotonic()
                on_info(self._result(root, playouts, started, depth_sum, seldepth, reused))
        if inflight is not None:
            playouts += self._expand(inflight)
        return self._result(root, playouts, started, depth_sum, seldepth, reused, mask)

    def _decided(
        self,
        root: Node,
        mask: np.ndarray | None,
        limits: SearchLimits,
        now: float,
        started: float,
        playouts: int,
    ) -> bool:
        """True once the most visited move can no longer be overtaken in the time or
        nodes left."""
        if limits.infinite:
            return False
        left = math.inf
        if limits.nodes is not None:
            left = limits.nodes - root.visits
        if limits.deadline is not None and playouts and now > started:
            left = min(left, playouts / (now - started) * (limits.deadline - now))
        if left == math.inf:
            return False
        visits = root.N if mask is None else root.N[mask]
        top = np.partition(visits, -2)[-2:]
        return top[1] - top[0] > left

    def exploration(self, visits: int) -> float:
        """The exploration constant c at a node with ``visits`` visits."""
        if not self.c_puct_factor:
            return self.c_puct
        return self.c_puct + self.c_puct_factor * math.log(
            (visits + self.c_puct_base) / self.c_puct_base
        )

    def _select(self, node: Node, mask: np.ndarray | None) -> int:
        n = node.N
        visited = n > 0
        fpu = node.q - self.fpu_reduction * math.sqrt(float(node.P[visited].sum()))
        q = np.where(visited, node.W / np.maximum(n, 1.0), fpu)
        c = self.exploration(node.n_total)
        score = q + (c * math.sqrt(node.n_total + 1)) * node.P / (1.0 + n)
        if mask is not None:
            score[~mask] = -np.inf
        return int(np.argmax(score))

    def _playouts(
        self, board: chess.Board, root: Node, want: int, mask: np.ndarray | None
    ) -> tuple[int, int, int]:
        """Run up to ``want`` playouts and wait for them; returns (completed, sum of depths,
        max depth)."""
        batch, done, depth_sum, depth_max = self._gather(board, root, want, mask, None)
        if len(batch):
            batch.future = self.evaluator.submit(batch.planes, batch.players)
            done += self._expand(batch)
        return done, depth_sum, depth_max

    def _gather(
        self,
        board: chess.Board,
        root: Node,
        want: int,
        mask: np.ndarray | None,
        inflight: _Batch | None,
    ) -> tuple[_Batch, int, int, int]:
        """Walk the tree up to ``want`` times. Game ends and cached positions are backed up
        at once; new leaves are collected for the network. Returns (batch, completed, sum
        of depths, max depth)."""
        evaluator = self.evaluator
        batch = _Batch()
        pending_edges = {(id(n), i) for n, i in inflight.parents} if inflight else set()
        done = collisions = depth_sum = depth_max = 0
        while done + len(batch) < want and collisions < want:
            node = root
            path: list[tuple[Node, int]] = []
            while True:
                i = self._select(node, mask if node is root else None)
                node.N[i] += 1
                node.W[i] -= 1.0
                node.n_total += 1
                path.append((node, i))
                board.push(node.moves[i])
                child = node.children[i]
                if child is None or child.terminal is not None:
                    break
                node = child
            depth = len(path)
            if child is not None:
                value, draw = child.terminal  # type: ignore[misc]
                child.visits += 1
                child.value_sum += value
                child.draw_sum += draw
                self._backup(path, value, draw)
                done += 1
            elif (id(node), i) in pending_edges:
                self._revert(path)
                collisions += 1
                depth = 0
            else:
                moves = legal_moves(board)
                over = terminal_value(board, moves)
                if over is not None:
                    node.children[i] = Node.game_over(*over)
                    self._backup(path, *over)
                    done += 1
                else:
                    player = self._player_for(board.turn)
                    key = evaluator.key(board, player)
                    cached = evaluator.lookup(key)
                    if cached is not None:
                        node.children[i] = self._node(moves, cached)
                        self._backup(path, cached.value, float(cached.wdl[1]))
                        done += 1
                    else:
                        pending_edges.add((id(node), i))
                        batch.paths.append(path)
                        batch.parents.append((node, i))
                        batch.moves.append(moves)
                        batch.planes.append(evaluator.planes(board))
                        batch.players.append(player)
                        batch.turns.append(board.turn)
                        batch.keys.append(key)
            depth_sum += depth
            depth_max = max(depth_max, depth)
            for _ in range(len(path)):
                board.pop()
        return batch, done, depth_sum, depth_max

    def _expand(self, batch: _Batch) -> int:
        """Wait for a batch's network results, attach the new nodes and back them up."""
        assert batch.future is not None
        outputs = batch.future.result()
        evaluations = self.evaluator.finish(outputs, batch.turns, batch.moves, batch.keys)
        for path, (node, i), moves, evaluation in zip(
            batch.paths, batch.parents, batch.moves, evaluations, strict=True
        ):
            if node.children[i] is None:
                node.children[i] = self._node(moves, evaluation)
            self._backup(path, evaluation.value, float(evaluation.wdl[1]))
        return len(batch)

    @staticmethod
    def _backup(path: list[tuple[Node, int]], value: float, draw: float) -> None:
        """Replace the virtual losses on ``path`` with ``value`` (for the side to move at
        the leaf)."""
        v = -value
        for node, i in reversed(path):
            node.W[i] += v + 1.0
            node.D[i] += draw
            node.visits += 1
            node.value_sum += v
            node.draw_sum += draw
            v = -v

    @staticmethod
    def _revert(path: list[tuple[Node, int]]) -> None:
        for node, i in path:
            node.N[i] -= 1
            node.W[i] += 1.0
            node.n_total -= 1

    def _result(
        self,
        root: Node,
        playouts: int,
        started: float,
        depth_sum: int,
        seldepth: int,
        reused: int,
        mask: np.ndarray | None = None,
    ) -> SearchResult:
        n = root.N
        q = np.where(n > 0, root.W / np.maximum(n, 1.0), -2.0)
        order = np.lexsort((root.P, q, n))[::-1]
        lines = []
        for i in order:
            if mask is not None and not mask[i]:
                continue
            lines.append(self._line(root, int(i)))
        seconds = time.monotonic() - started
        return SearchResult(
            lines=lines,
            nodes=root.visits,
            playouts=playouts,
            seconds=seconds,
            depth=max(1, round(depth_sum / playouts)) if playouts else 1,
            seldepth=max(seldepth, 1),
            root_wdl=tuple(float(x) for x in root.wdl),  # type: ignore[arg-type]
            tree_reused=reused,
        )

    def _line(self, root: Node, i: int) -> Line:
        visits = int(root.N[i])
        if visits:
            q = float(root.W[i] / visits)
            draw = float(root.D[i] / visits)
        else:
            q, draw = root.q, root.draw_sum / root.visits
        pv = [root.moves[i]]
        node = root.children[i]
        while node is not None and node.terminal is None and node.N.size and node.N.max() > 0:
            j = int(np.argmax(node.N))
            pv.append(node.moves[j])
            node = node.children[j]
        mate = None
        if node is not None and node.terminal == (-1.0, 0.0):
            certain = len(pv) <= 2 or (abs(q) >= 0.999 and visits >= 100)
            if certain:
                mate = (len(pv) + 1) // 2 if len(pv) % 2 else -(len(pv) // 2)
        return Line(root.moves[i], visits, float(root.P[i]), q, wdl_from_q(q, draw), pv, mate)


def pick_move(result: SearchResult, temperature: float, rng: random.Random) -> Line | None:
    """The most visited move, or with ``temperature`` > 0 a move drawn with probability
    proportional to visits^(1/temperature)."""
    visited = [line for line in result.lines if line.visits > 0]
    if not visited:
        return result.best
    if temperature <= 0:
        return visited[0]
    weights = np.array([line.visits for line in visited], dtype=np.float64)
    weights = np.exp((np.log(weights) - math.log(weights.max())) / temperature)
    return rng.choices(visited, weights=weights.tolist())[0]


@dataclass
class PolicyChoice:
    """HumanMode answer: one network call, a move drawn from the policy."""

    move: chess.Move
    moves: list[chess.Move]
    priors: np.ndarray
    wdl: tuple[float, float, float]

    @property
    def q(self) -> float:
        return self.wdl[0] - self.wdl[2]


def policy_choice(
    evaluator: Evaluator,
    board: chess.Board,
    player: int,
    temperature: float,
    rng: random.Random,
) -> PolicyChoice | None:
    """Sample a move from the policy at ``temperature`` (0 = the most likely move).

    Returns None when the game is already over.
    """
    moves = legal_moves(board)
    if not moves:
        return None
    evaluation = evaluator.evaluate([board], [player])[0]
    priors = evaluation.priors.astype(np.float64)
    if temperature <= 0:
        index = int(np.argmax(priors))
    else:
        logp = np.log(np.maximum(priors, 1e-30)) / temperature
        weights = np.exp(logp - logp.max())
        index = rng.choices(range(len(moves)), weights=weights.tolist())[0]
    wdl = tuple(float(x) for x in evaluation.wdl)
    return PolicyChoice(moves[index], moves, evaluation.priors, wdl)  # type: ignore[arg-type]
