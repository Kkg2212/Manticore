"""Batched network inference for the search, with an LRU cache of evaluations.

The cache is the search's transposition table. It is keyed by the position without its move
counters (pieces, side to move, castling rights and a capturable en-passant square, the
same information as a FEN minus the clocks), plus the two other things the network sees:
whether the position occurred before, and the player id. The halfmove clock is left out on
purpose, so transpositions reached with different clocks share one evaluation.

Positions evaluated for a player id take their move priors from that player's row but
their value from a second, generic (id 0) row in the same batch. Conditioned on a player,
the value head also learned how often that player wins (as Carlsen, every first move looks
like +0.3), which says something about the player rather than the position.

On MPS and CUDA batches are padded to a multiple of the batch size: one launch costs about
the same for 1 or 32 positions there, and every new batch shape costs a slow graph compile.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Hashable, Sequence
from dataclasses import dataclass

import chess
import numpy as np
import torch

from humannet.model.net import HumanNet
from humannet.prep.encode import encode_board, position_key
from humannet.prep.moves import move_indices


@dataclass(frozen=True)
class Evaluation:
    """Network output for one position.

    ``priors`` follow the order of ``list(board.legal_moves)``, which python-chess
    generates the same way for equal positions. ``wdl`` is win/draw/loss for the side to
    move.
    """

    priors: np.ndarray
    wdl: np.ndarray

    @property
    def value(self) -> float:
        """Expected result for the side to move in [-1, 1] (win minus loss)."""
        return float(self.wdl[0] - self.wdl[2])


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


class Evaluator:
    """Runs a :class:`HumanNet` on boards, ``batch_size`` at a time."""

    def __init__(
        self,
        model: HumanNet,
        device: torch.device | str = "cpu",
        *,
        batch_size: int = 32,
        cache_size: int = 200_000,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.history = model.shape.history_plies
        self.num_players = model.shape.num_players
        self.batch_size = batch_size
        self.pad = self.device.type in ("mps", "cuda")
        self.cache_size = cache_size
        self.cache: OrderedDict[Hashable, Evaluation] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def key(self, board: chess.Board, player: int = 0) -> Hashable:
        """Cache key of ``board`` evaluated for ``player``."""
        key: tuple = (position_key(board), board.is_repetition(2), player)
        if self.history:
            key += tuple(board.move_stack[-self.history :])
        return key

    def lookup(self, key: Hashable) -> Evaluation | None:
        found = self.cache.get(key)
        if found is not None:
            self.cache.move_to_end(key)
            self.hits += 1
        return found

    def store(self, key: Hashable, evaluation: Evaluation) -> None:
        if not self.cache_size:
            return
        self.cache[key] = evaluation
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)

    def clear(self) -> None:
        self.cache.clear()
        self.hits = self.misses = 0

    def planes(self, board: chess.Board) -> np.ndarray:
        return encode_board(board, self.history)

    @torch.inference_mode()
    def run(self, planes: np.ndarray, players: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        """Raw ``(policy logits (N, 4672), WDL probabilities (N, 3))`` for stacked planes.

        Rows with a player id get the WDL of their generic twin (see the module docstring).
        """
        n = len(planes)
        ids = np.asarray(players, dtype=np.int64)
        if ids.max(initial=0) >= self.num_players or ids.min(initial=0) < 0:
            raise ValueError(f"player id outside this network's table of {self.num_players}")
        twins = np.flatnonzero(ids != 0)
        rows = n + len(twins)
        size = math.ceil(rows / self.batch_size) * self.batch_size if self.pad else rows
        x = np.zeros((size, *planes.shape[1:]), dtype=np.float32)
        x[:n] = planes
        x[n:rows] = planes[twins]
        p = np.zeros(size, dtype=np.int64)
        p[:n] = ids
        logits, value = self.model(
            torch.from_numpy(x).to(self.device), torch.from_numpy(p).to(self.device)
        )
        wdl = torch.softmax(value.float(), dim=1)[:rows].cpu().numpy()
        out = wdl[:n].copy()
        out[twins] = wdl[n:rows]
        return logits[:n].float().cpu().numpy(), out

    def evaluate_planes(
        self,
        planes: Sequence[np.ndarray],
        players: Sequence[int],
        turns: Sequence[chess.Color],
        moves: Sequence[list[chess.Move]],
        keys: Sequence[Hashable] | None = None,
    ) -> list[Evaluation]:
        """Evaluate positions whose planes, side to move and legal moves are known."""
        out: list[Evaluation] = []
        for lo in range(0, len(planes), self.batch_size):
            hi = lo + self.batch_size
            logits, wdl = self.run(np.stack(planes[lo:hi]), players[lo:hi])
            for j, (turn, legal) in enumerate(zip(turns[lo:hi], moves[lo:hi], strict=True)):
                priors = softmax(logits[j, move_indices(legal, turn)]).astype(np.float32)
                out.append(Evaluation(priors, wdl[j].astype(np.float32)))
        self.misses += len(out)
        if keys is not None:
            for key, evaluation in zip(keys, out, strict=True):
                self.store(key, evaluation)
        return out

    def evaluate(self, boards: Sequence[chess.Board], players: Sequence[int]) -> list[Evaluation]:
        """Evaluations for ``boards`` (each with its move stack), using the cache."""
        keys = [self.key(b, p) for b, p in zip(boards, players, strict=True)]
        found = [self.lookup(k) for k in keys]
        todo = [i for i, f in enumerate(found) if f is None]
        if todo:
            fresh = self.evaluate_planes(
                [self.planes(boards[i]) for i in todo],
                [players[i] for i in todo],
                [boards[i].turn for i in todo],
                [list(boards[i].legal_moves) for i in todo],
                [keys[i] for i in todo],
            )
            for i, evaluation in zip(todo, fresh, strict=True):
                found[i] = evaluation
        return found  # type: ignore[return-value]

    def warm_up(self) -> None:
        """One dummy batch, so the first real search doesn't pay for the graph compile."""
        board = chess.Board()
        self.run(self.planes(board)[None], [0])
