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
python-chess and the full game history. With ``twofold_draw`` a position that repeats one
seen since the root (the root included) is also scored as a draw: either side could
repeat it again, so the search finds repetitions twice as early. There is no Dirichlet
noise: nothing here generates training data.

Draws and contempt: a game-ending draw (any of the above, or a tablebase draw) is worth
``-contempt`` to the side to move at the root and ``+contempt`` to its opponent, where
contempt = ``draw_score`` * clip(q_root / 0.25, 0, 1) and q_root is the root's value when
the search starts. So a side that stands better steers away from repetitions, stalemates
and drawn endgames in proportion to its advantage, and a side that stands worse takes
draws at their plain value.

With Syzygy tablebases (:mod:`humannet.engine.tablebase`), a new leaf they cover is scored
exactly instead of by the network, and a covered root plays the tables' quickest win (or
searches only the drawing moves).

Every position is evaluated as a generic strong human (player id 0): the network's
per-player rows are not used in play.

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
import threading
import time
from collections.abc import Callable, Hashable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field

import chess
import numpy as np

from humannet.config import SearchConfig
from humannet.engine.evaluator import Evaluation, Evaluator
from humannet.engine.tablebase import Tablebase

# Shared Move objects, keyed by from | to << 6 | promotion << 12 (cheaper to hash than a
# Move); a fresh list of moves for every node would cost ~3 KB each.
_MOVES: dict[int, chess.Move] = {}


def legal_moves(board: chess.Board) -> list[chess.Move]:
    shared = _MOVES
    out = []
    for move in board.generate_legal_moves():
        key = move.from_square | move.to_square << 6 | (move.promotion or 0) << 12
        found = shared.get(key)
        if found is None:
            found = shared[key] = move
        out.append(found)
    return out


def terminal_value(
    board: chess.Board, moves: Sequence[chess.Move], since: int = 0
) -> tuple[float, float] | None:
    """``(value, draw)`` for the side to move if the game is over, else None. A repetition
    of a position from the last ``since`` plies also counts as a draw (``since`` = plies
    played from the search root; 0 = threefold only)."""
    if not moves:
        return (-1.0, 0.0) if board.is_check() else (0.0, 1.0)
    if board.is_insufficient_material() or board.halfmove_clock >= 100:
        return 0.0, 1.0
    if since >= 4 and repeated_within(board, since):
        return 0.0, 1.0
    if board.is_repetition(3):
        return 0.0, 1.0
    return None


def repeated_within(board: chess.Board, plies: int) -> bool:
    """True if the current position also occurred within the last ``plies`` plies."""
    limit = min(plies, board.halfmove_clock, len(board.move_stack))
    if limit < 4:
        return False
    key = board._transposition_key()
    undone: list[chess.Move] = []
    found = False
    try:
        for n in range(1, limit + 1):
            undone.append(board.pop())
            if n >= 4 and not n % 2 and board._transposition_key() == key:
                found = True
                break
    finally:
        while undone:
            board.push(undone.pop())
    return found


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
        "tb",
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
        self.tb = False  # terminal by tablebase rather than by the rules

    @classmethod
    def game_over(cls, value: float, draw: float, *, tb: bool = False) -> Node:
        wdl = np.array(wdl_from_q(value, draw), dtype=np.float32)
        node = cls([], Evaluation(np.zeros(0, dtype=np.float32), wdl))
        node.terminal = (value, draw)
        node.tb = tb
        return node

    @property
    def q(self) -> float:
        return self.value_sum / self.visits


@dataclass
class SearchLimits:
    """When to stop. Deadlines are ``time.monotonic()`` values; another thread may change
    them (UCI ``ponderhit``), as it may ``infinite``.

    Without ``hard_deadline`` the search stops at ``deadline``. With it, ``deadline`` is
    the time to stop if the best move is settled, and an unsettled search (see
    :meth:`MCTS.unsettled`) runs on until it is, or until ``hard_deadline``.
    """

    nodes: int | None = None
    deadline: float | None = None
    infinite: bool = False
    hard_deadline: float | None = None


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
    planes: list[np.ndarray | tuple] = field(default_factory=list)  # Evaluator.leaf_input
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
        draw_score: float = 0.0,
        twofold_draw: bool = False,
        tablebase: Tablebase | None = None,
    ) -> None:
        self.evaluator = evaluator
        self.c_puct = c_puct
        self.fpu_reduction = fpu_reduction
        self.c_puct_base = c_puct_base
        self.c_puct_factor = c_puct_factor
        self.policy_temperature = policy_temperature
        self.batch = batch
        self.max_tree_nodes = max_tree_nodes
        self.draw_score = draw_score
        self.twofold_draw = twofold_draw
        self.tablebase = tablebase
        self.contempt = 0.0  # this search's draw penalty for the side to move at the root
        self._root_turn: chess.Color = chess.WHITE
        self._root_ply = 0
        self.root: Node | None = None
        self._root_start = ""
        self._root_stack: tuple[chess.Move, ...] = ()

    @classmethod
    def from_config(
        cls, evaluator: Evaluator, cfg: SearchConfig, tablebase: Tablebase | None = None
    ) -> MCTS:
        return cls(
            evaluator,
            c_puct=cfg.c_puct,
            fpu_reduction=cfg.fpu_reduction,
            c_puct_base=cfg.c_puct_base,
            c_puct_factor=cfg.c_puct_factor,
            policy_temperature=cfg.policy_temperature,
            batch=cfg.batch,
            max_tree_nodes=cfg.max_tree_nodes,
            draw_score=cfg.draw_score,
            twofold_draw=cfg.twofold_draw,
            tablebase=tablebase,
        )

    def reset(self) -> None:
        """Forget the tree (new game or new network)."""
        self.root = None
        self._root_stack = ()

    def _reuse(self, board: chess.Board, start: str) -> Node | None:
        """The subtree for ``board`` if it follows from the previous root, else None."""
        node = self.root
        old = self._root_stack
        stack = board.move_stack
        if node is None or start != self._root_start or len(stack) < len(old):
            return None
        if (len(stack) - len(old)) % 2:
            return None  # the other side to move: its draws were scored the other way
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
        if self.tablebase is not None and self.tablebase.covers(board):
            choice = self.tablebase.root(board.copy())
            if choice is not None and choice.move is not None:
                return self._tablebase_result(choice.move, started)
            if choice is not None and choice.allowed:
                allowed = set(choice.allowed)
                kept = [m for m in searchmoves or () if m in allowed]
                searchmoves = kept or choice.allowed
        root = self._reuse(board, start_fen)
        if root is not None and root.visits >= self.max_tree_nodes // 2:
            root = None  # too big to grow much further: start afresh rather than stall
        reused = 0 if root is None else root.visits
        work = board.copy()
        if root is None:
            moves = legal_moves(work)
            over = terminal_value(work, moves)
            if over is not None:
                self.reset()
                wdl = wdl_from_q(*over)
                return SearchResult([], 1, 0, time.monotonic() - started, 0, 0, wdl)
            evaluation = self.evaluator.evaluate([work], [0])[0]
            root = self._node(moves, evaluation)
        self.root = root
        self._root_start = start_fen
        self._root_stack = tuple(board.move_stack)
        self._root_turn = board.turn
        self._root_ply = len(board.move_stack)
        self.contempt = self.draw_score * min(max(root.q / 0.25, 0.0), 1.0)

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
            if limits.hard_deadline is not None and now + batch_time >= limits.hard_deadline:
                break
            if limits.deadline is not None and now + batch_time >= limits.deadline:
                if limits.hard_deadline is None or not self.unsettled(root, mask):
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
        nodes left. Past the soft deadline the time left runs to the hard one."""
        if limits.infinite:
            return False
        left = math.inf
        if limits.nodes is not None:
            left = limits.nodes - root.visits
        end = limits.deadline
        if limits.hard_deadline is not None and (end is None or now >= end):
            end = limits.hard_deadline
        if end is not None and playouts and now > started:
            left = min(left, playouts / (now - started) * (end - now))
        if left == math.inf:
            return False
        visits = root.N if mask is None else root.N[mask]
        top = np.partition(visits, -2)[-2:]
        return top[1] - top[0] > left

    @staticmethod
    def unsettled(root: Node, mask: np.ndarray | None = None) -> bool:
        """True while the choice at the root is still open: the runner-up has at least 60%
        of the leader's visits, or a better average value and at least a quarter of them.
        Worth more time if the clock allows."""
        visits = root.N if mask is None else np.where(mask, root.N, -1.0)
        if visits.size < 2:
            return False
        second, first = np.argsort(visits)[-2:]
        n1, n2 = visits[first], visits[second]
        if n2 <= 0:
            return False
        q1, q2 = root.W[first] / n1, root.W[second] / n2
        return bool(n2 >= 0.6 * n1 or (q2 > q1 and n2 >= 0.25 * n1))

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
        fpu = node.q - self.fpu_reduction * math.sqrt(float(node.P @ visited))
        score = np.where(visited, node.W / np.maximum(n, 1.0), fpu)
        c = self.c_puct if not self.c_puct_factor else self.exploration(node.n_total)
        score += (c * math.sqrt(node.n_total + 1)) * node.P / (n + 1.0)
        if mask is not None:
            score[~mask] = -np.inf
        return int(score.argmax())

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
                value, draw = self._leaf(child.terminal, board.turn)  # type: ignore[arg-type]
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
                since = len(board.move_stack) - self._root_ply if self.twofold_draw else 0
                over = terminal_value(board, moves, since)
                tb = False
                if over is None and self.tablebase is not None and self.tablebase.covers(board):
                    result = self.tablebase.wdl(board)
                    if result is not None:
                        over = (float(result), 0.0) if result else (0.0, 1.0)
                        tb = True
                if over is not None:
                    node.children[i] = Node.game_over(*over, tb=tb)
                    self._backup(path, *self._leaf(over, board.turn))
                    done += 1
                else:
                    key = evaluator.key(board)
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
                        batch.planes.append(evaluator.leaf_input(board, key))
                        batch.players.append(0)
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

    def _leaf(self, terminal: tuple[float, float], turn: chess.Color) -> tuple[float, float]:
        """A game end's ``(value, draw)`` for the side to move ``turn``, with contempt."""
        value, draw = terminal
        if draw >= 1.0 and self.contempt:
            value = -self.contempt if turn == self._root_turn else self.contempt
        return value, draw

    def _tablebase_result(self, move: chess.Move, started: float) -> SearchResult:
        """The result for a root move chosen by the tablebases, with no search."""
        self.reset()
        wdl = (1.0, 0.0, 0.0)
        line = Line(move, 1, 1.0, 1.0, wdl, [move])
        return SearchResult([line], 1, 0, time.monotonic() - started, 1, 1, wdl)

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
        if node is not None and node.terminal == (-1.0, 0.0) and not node.tb:
            certain = len(pv) <= 2 or (abs(q) >= 0.999 and visits >= 100)
            if certain:
                mate = (len(pv) + 1) // 2 if len(pv) % 2 else -(len(pv) // 2)
        return Line(root.moves[i], visits, float(root.P[i]), q, wdl_from_q(q, draw), pv, mate)
