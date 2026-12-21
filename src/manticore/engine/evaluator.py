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

Two backends run the network:

- ``torch``: PyTorch on the configured device, with batch norm folded into the
  convolutions (exact, and about 20% faster).
- ``coreml``: an ONNX export of the network run by ONNX Runtime's CoreML provider, the
  default on Macs. With precision ``fp16`` (the default) it runs :class:`GenericNet`, the
  network with player id 0 folded in, in float16 with a fixed batch on the Neural Engine:
  about 0.7 ms for 16 positions on an M5 against 2.1 ms in float32 on the GPU, with policy
  logits within about 0.1 and W/D/L within 0.01 of PyTorch (the same top move on 99.4% of
  test positions). ``fp32`` runs the full network on the GPU and matches PyTorch to ~1e-5.
  Either way the search can overlap: ONNX Runtime releases the GIL while it runs, so the
  tree can be walked for the next batch while the current one is on the accelerator (see
  :meth:`Evaluator.submit`). PyTorch's MPS backend holds the GIL while dispatching, so it
  gains nothing from that.

Batches are padded to a multiple of the batch size on accelerators: one launch costs about
the same for 1 or 32 positions there, and every new batch shape costs a slow compile.
"""

from __future__ import annotations

import copy
import io
import math
import sys
import warnings
from collections import OrderedDict
from collections.abc import Hashable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import chess
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from manticore.model.net import Manticore
from manticore.prep.dataset import RATING_DIFF_EVEN
from manticore.prep.encode import (
    board_features,
    encode_board,
    features_to_planes,
    position_key,
)
from manticore.prep.moves import move_indices

BACKENDS = ("auto", "torch", "coreml")
PRECISIONS = ("fp16", "fp32")
# With a pipelined search the network thread must get the GIL back quickly once its batch
# is done; the default 5 ms switch interval would leave it waiting for the tree walk.
_SWITCH_INTERVAL = 0.0005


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


def coreml_available() -> bool:
    try:
        import onnxruntime as ort
    except ImportError:
        return False
    return "CoreMLExecutionProvider" in ort.get_available_providers()


def resolve_backend(name: str, device: torch.device) -> str:
    """``auto`` means CoreML on Apple silicon (when ONNX Runtime has it), else PyTorch."""
    if name not in BACKENDS:
        raise ValueError(f"unknown inference backend {name!r}; expected one of {BACKENDS}")
    if name == "auto":
        return "coreml" if device.type == "mps" and coreml_available() else "torch"
    if name == "coreml" and not coreml_available():
        raise ValueError("backend coreml needs onnxruntime with the CoreML provider (macOS)")
    return name


def fold_batch_norm(model: Manticore) -> Manticore:
    """A copy of ``model`` for inference with every batch norm merged into the convolution
    before it. Same outputs up to float rounding."""
    folded = copy.deepcopy(model).eval()

    def merge(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Module:
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        bias = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
        conv.weight = nn.Parameter(conv.weight * scale[:, None, None, None])
        conv.bias = nn.Parameter((bias - bn.running_mean) * scale + bn.bias)
        return nn.Identity()

    with torch.no_grad():
        folded.bn_in = merge(folded.conv_in, folded.bn_in)
        for block in folded.blocks:
            block.bn1 = merge(block.conv1, block.bn1)
            block.bn2 = merge(block.conv2, block.bn2)
        folded.policy_bn = merge(folded.policy_conv, folded.policy_bn)
        folded.value_bn = merge(folded.value_conv, folded.value_bn)
    return folded


class GenericNet(nn.Module):
    """The network as play uses it: player id 0, rating bucket 0 and even ratings, with all
    three folded into biases, and batch norm folded into the convolutions. Takes planes and
    returns ``(policy logits, WDL probabilities)``: a graph of plain convolutions, which is
    what the Neural Engine runs well."""

    def __init__(self, model: Manticore) -> None:
        super().__init__()
        net = fold_batch_norm(model).cpu().float()
        with torch.no_grad():
            zero = torch.zeros(1, dtype=torch.long)
            style = net.player_proj(net.player_embed(zero))[0]
            if net.rating_embed is not None and net.rating_proj is not None:
                style = style + net.rating_proj(net.rating_embed(zero))[0]
            net.conv_in.bias = nn.Parameter(net.conv_in.bias + style)
            if net.diff_embed is not None:
                even = torch.tensor([RATING_DIFF_EVEN])
                net.value_fc.bias = nn.Parameter(net.value_fc.bias + net.diff_embed(even)[0])
        self.conv_in = net.conv_in
        self.blocks = net.blocks
        self.policy_conv = net.policy_conv
        self.policy_out = net.policy_out
        self.value_conv = net.value_conv
        self.value_fc = net.value_fc
        self.value_out = net.value_out

    def forward(self, planes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.blocks(F.relu(self.conv_in(planes)))
        policy = self.policy_out(F.relu(self.policy_conv(x))).flatten(1)
        v = F.relu(self.value_fc(F.relu(self.value_conv(x)).flatten(1)))
        return policy, torch.softmax(self.value_out(v), dim=1)


def export_generic_onnx(model: Manticore, batch: int, half: bool = True) -> bytes:
    """ONNX bytes of :class:`GenericNet` for a fixed batch size; with ``half`` the weights,
    inputs and outputs are float16."""
    net = GenericNet(model).eval()
    dtype = torch.float16 if half else torch.float32
    net = net.to(dtype)
    example = torch.zeros(batch, model.shape.in_planes, 8, 8, dtype=dtype)
    buffer = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the TorchScript exporter is deprecated (see export)
        torch.onnx.export(
            net,
            (example,),
            buffer,
            input_names=["planes"],
            output_names=["policy", "value"],
            opset_version=17,
            dynamo=False,
        )
    return buffer.getvalue()


class _TorchRunner:
    def __init__(self, model: Manticore, device: torch.device) -> None:
        self.device = device
        self.model = fold_batch_norm(model).to(device)

    @torch.inference_mode()
    def __call__(self, x: np.ndarray, players: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        logits, value = self.model(
            torch.from_numpy(x).to(self.device), torch.from_numpy(players).to(self.device)
        )
        both = torch.cat([logits.float(), torch.softmax(value.float(), dim=1)], dim=1).cpu()
        return both[:, :-3].numpy(), both[:, -3:].numpy()


def _coreml_session(onnx_bytes: bytes, options: dict[str, str]):  # noqa: ANN202
    import onnxruntime as ort

    session_options = ort.SessionOptions()
    session_options.log_severity_level = 3
    provider = ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", **options})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ort.InferenceSession(
            onnx_bytes, session_options, providers=[provider, "CPUExecutionProvider"]
        )


class _CoreMLRunner:
    """ONNX Runtime's CoreML provider.

    ``fp16``: :class:`GenericNet` in float16 with a fixed batch of ``batch`` rows, on the
    Neural Engine; about three times faster than float32 on the GPU, with logits within a
    few hundredths. It only knows player id 0, so a batch with any other id goes to the
    float32 network with its embedding (built on first use).

    ``fp32``: the full network in float32 on the GPU, matching PyTorch to ~1e-5.
    """

    def __init__(self, model: Manticore, batch: int, precision: str = "fp16") -> None:
        self.model = model
        self.batch = batch
        self.fast = None
        if precision == "fp16":
            self.fast = _coreml_session(
                export_generic_onnx(model, batch, half=True),
                {"MLComputeUnits": "CPUAndNeuralEngine", "RequireStaticInputShapes": "1"},
            )
        self._full = None

    @property
    def full(self):  # noqa: ANN201
        if self._full is None:
            from manticore.model.export import export_onnx

            buffer = io.BytesIO()
            export_onnx(self.model, buffer)
            self._full = _coreml_session(buffer.getvalue(), {"MLComputeUnits": "ALL"})
        return self._full

    def __call__(self, x: np.ndarray, players: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.fast is None or players.any():
            logits, value = self.full.run(["policy", "value"], {"planes": x, "player": players})
            value = np.exp(value - value.max(axis=1, keepdims=True))
            return logits, value / value.sum(axis=1, keepdims=True)
        n = len(x)
        size = math.ceil(n / self.batch) * self.batch
        half = np.zeros((size, *x.shape[1:]), dtype=np.float16)
        half[:n] = x
        parts = [
            self.fast.run(["policy", "value"], {"planes": half[lo : lo + self.batch]})
            for lo in range(0, size, self.batch)
        ]
        logits = np.concatenate([p[0] for p in parts])[:n].astype(np.float32)
        value = np.concatenate([p[1] for p in parts])[:n].astype(np.float32)
        return logits, value / value.sum(axis=1, keepdims=True)


class Evaluator:
    """Runs a :class:`Manticore` on boards, ``batch_size`` at a time."""

    def __init__(
        self,
        model: Manticore,
        device: torch.device | str = "cpu",
        *,
        batch_size: int = 32,
        cache_size: int = 200_000,
        backend: str = "torch",
        precision: str = "fp16",
    ) -> None:
        if precision not in PRECISIONS:
            raise ValueError(f"unknown precision {precision!r}; expected one of {PRECISIONS}")
        self.device = torch.device(device)
        self.backend = resolve_backend(backend, self.device)
        self.model = model.eval()  # the network as loaded; the runners hold their own copy
        self.history = model.shape.history_plies
        self.num_players = model.shape.num_players
        self.batch_size = batch_size
        self.cache_size = cache_size
        self.cache: OrderedDict[Hashable, Evaluation] = OrderedDict()
        self.hits = 0
        self.misses = 0
        if self.backend == "coreml":
            # the pipelined search sends half batches (see manticore.engine.mcts)
            self.batch_size = max(1, batch_size // 2)
            self._runner: _TorchRunner | _CoreMLRunner = _CoreMLRunner(
                model, self.batch_size, precision
            )
            self.pad = True
            sys.setswitchinterval(min(sys.getswitchinterval(), _SWITCH_INTERVAL))
        else:
            self._runner = _TorchRunner(model, self.device)
            self.pad = self.device.type in ("mps", "cuda")
        self._pool: ThreadPoolExecutor | None = None

    @property
    def overlaps(self) -> bool:
        """True when a batch submitted with :meth:`submit` runs while the caller keeps
        working (the search then keeps one batch in flight)."""
        return self.backend == "coreml"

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

    def leaf_input(self, board: chess.Board, key: Hashable) -> np.ndarray | tuple:
        """What :meth:`submit` needs for ``board``, whose cache key is ``key``: the cheap
        :func:`board_features` (planes are built for the whole batch at once) or, for a
        network with history, the planes themselves."""
        if self.history:
            return self.planes(board)
        return board_features(board, key[1])  # type: ignore[index]

    def stack(self, inputs: Sequence[np.ndarray | tuple]) -> np.ndarray:
        """``(N, C, 8, 8)`` planes for :meth:`leaf_input` results (or planes)."""
        if inputs and isinstance(inputs[0], tuple):
            return features_to_planes(list(inputs))  # type: ignore[arg-type]
        return np.stack(inputs)  # type: ignore[arg-type]

    def run(self, planes: np.ndarray, players: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        """Raw ``(policy logits (N, 4672), WDL probabilities (N, 3))`` for stacked planes.

        Rows with a player id get the WDL of their generic twin (see the module docstring).
        Safe to call from the worker thread: it touches no shared state.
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
        logits, wdl = self._runner(x, p)
        out = wdl[:n].copy()
        out[twins] = wdl[n:rows]
        return logits[:n], out

    def _run_all(self, planes: np.ndarray, players: Sequence[int]) -> list[tuple]:
        return [
            self.run(planes[lo : lo + self.batch_size], players[lo : lo + self.batch_size])
            for lo in range(0, len(planes), self.batch_size)
        ]

    def submit(self, inputs: Sequence[np.ndarray | tuple], players: Sequence[int]) -> Future:
        """Start the network on ``inputs`` (planes or :meth:`leaf_input` results) in the
        worker thread; pass the future's result to :meth:`finish`."""
        if self._pool is None:
            self._pool = ThreadPoolExecutor(1, thread_name_prefix="manticore-net")
        return self._pool.submit(self._run_all, self.stack(inputs), list(players))

    def finish(
        self,
        outputs: list[tuple],
        turns: Sequence[chess.Color],
        moves: Sequence[list[chess.Move]],
        keys: Sequence[Hashable] | None = None,
    ) -> list[Evaluation]:
        """Turn raw network outputs into evaluations (priors over the legal moves) and
        cache them. Runs in the caller's thread, which owns the cache."""
        out: list[Evaluation] = []
        lo = 0
        for logits, wdl in outputs:
            for j in range(len(logits)):
                legal = moves[lo + j]
                priors = softmax(logits[j, move_indices(legal, turns[lo + j])])
                out.append(Evaluation(priors.astype(np.float32), wdl[j].astype(np.float32)))
            lo += len(logits)
        self.misses += len(out)
        if keys is not None:
            for key, evaluation in zip(keys, out, strict=True):
                self.store(key, evaluation)
        return out

    def evaluate_planes(
        self,
        planes: Sequence[np.ndarray],
        players: Sequence[int],
        turns: Sequence[chess.Color],
        moves: Sequence[list[chess.Move]],
        keys: Sequence[Hashable] | None = None,
    ) -> list[Evaluation]:
        """Evaluate positions whose planes, side to move and legal moves are known."""
        return self.finish(self._run_all(self.stack(planes), players), turns, moves, keys)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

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
