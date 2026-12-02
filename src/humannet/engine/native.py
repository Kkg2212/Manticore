"""The search with its tree in C: :class:`NativeMCTS`, a drop-in for :class:`MCTS`.

``hnsearch.c`` holds the tree, a bitboard move generator, game-end detection, the network
input planes and a cache of evaluations; this module drives it. Each batch is one C call to
walk the tree, one network run and one C call to attach the results, so the walk no longer
costs python-chess move generation at every node. The search is the same as
:mod:`humannet.engine.mcts` (selection, first-play urgency, virtual loss, contempt,
twofold draws, tree reuse, tablebases), and with a background evaluator it keeps one batch
in flight the same way.

The library is compiled on first use with the system C compiler into ``_native/`` next to
this file, named by a hash of the source so an edit rebuilds it. Without a compiler,
:func:`make_search` falls back to the Python search.
"""

from __future__ import annotations

import ctypes
import hashlib
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from pathlib import Path

import chess
import numpy as np

from humannet.config import SearchConfig
from humannet.engine.evaluator import Evaluator
from humannet.engine.mcts import MCTS, Line, SearchLimits, SearchResult, wdl_from_q
from humannet.engine.tablebase import DRAW, Tablebase

SOURCE = Path(__file__).with_name("hnsearch.c")
BUILD_DIR = Path(__file__).with_name("_native")
_SUFFIX = ".dylib" if sys.platform == "darwin" else ".so"
_STATS = 5
_PV_MAX = 128

_lib: ctypes.CDLL | None = None
_lock = threading.Lock()

_u16p = ctypes.POINTER(ctypes.c_uint16)
_f32p = ctypes.POINTER(ctypes.c_float)
_f64p = ctypes.POINTER(ctypes.c_double)
_i64p = ctypes.POINTER(ctypes.c_int64)
_SIGNATURES: dict[str, tuple[object, list[object]]] = {
    "hn_new": (ctypes.c_void_p, [ctypes.c_int, ctypes.c_int, ctypes.c_int64]),
    "hn_free": (None, [ctypes.c_void_p]),
    "hn_clear_cache": (None, [ctypes.c_void_p]),
    "hn_set_params": (
        None,
        [ctypes.c_void_p, *[ctypes.c_double] * 6, ctypes.c_int, ctypes.c_int],
    ),
    "hn_nplanes": (ctypes.c_int, [ctypes.c_void_p]),
    "hn_planes": (_f32p, [ctypes.c_void_p, ctypes.c_int]),
    "hn_reset": (None, [ctypes.c_void_p]),
    "hn_set_position": (
        ctypes.c_int64,
        [ctypes.c_void_p, ctypes.c_char_p, _u16p, ctypes.c_int, ctypes.c_int64],
    ),
    "hn_prepare_root": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_int, _f64p]),
    "hn_begin": (ctypes.c_double, [ctypes.c_void_p]),
    "hn_set_mask": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]),
    "hn_gather": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, _i64p]),
    "hn_tb_candidate": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]),
    "hn_slot_fen": (None, [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p]),
    "hn_resolve": (
        None,
        [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double],
    ),
    "hn_compact": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_int]),
    "hn_expand": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_int, _f32p, _f32p, ctypes.c_int]),
    "hn_cancel": (None, [ctypes.c_void_p, ctypes.c_int]),
    "hn_root_info": (ctypes.c_int, [ctypes.c_void_p, _f64p]),
    "hn_root_edges": (None, [ctypes.c_void_p, _u16p, _f32p, _f64p, _f64p, _f64p]),
    "hn_pv": (
        ctypes.c_int,
        [ctypes.c_void_p, ctypes.c_int, _u16p, ctypes.c_int, ctypes.POINTER(ctypes.c_int)],
    ),
    "hn_tree_nodes": (ctypes.c_int64, [ctypes.c_void_p]),
    "hn_check_tree": (ctypes.c_int, [ctypes.c_void_p]),
    "hn_legal_moves": (ctypes.c_int, [ctypes.c_char_p, _u16p]),
    "hn_perft": (ctypes.c_int64, [ctypes.c_char_p, ctypes.c_int]),
    "hn_fen_after": (ctypes.c_int, [ctypes.c_char_p, _u16p, ctypes.c_int, ctypes.c_char_p]),
    "hn_probe": (
        ctypes.c_int,
        [ctypes.c_void_p, ctypes.c_char_p, _u16p, ctypes.c_int, ctypes.c_int, _f32p, _f64p],
    ),
}


def library_path() -> Path:
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:12]
    return BUILD_DIR / f"libhnsearch-{digest}{_SUFFIX}"


def build(path: Path) -> None:
    """Compile ``hnsearch.c`` into ``path``."""
    compiler = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    if compiler is None:
        raise OSError("no C compiler found (cc, clang or gcc) for the native search")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
    command = [compiler, "-O3", "-std=gnu11", "-shared", "-fPIC", "-o", str(tmp), str(SOURCE)]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise OSError(f"compiling the native search failed:\n{done.stderr.strip()}")
    tmp.replace(path)
    for old in path.parent.glob(f"libhnsearch-*{_SUFFIX}"):
        if old != path:
            old.unlink(missing_ok=True)


def load() -> ctypes.CDLL:
    """The compiled library, building it first if needed."""
    global _lib
    with _lock:
        if _lib is None:
            path = library_path()
            if not path.exists():
                build(path)
            lib = ctypes.CDLL(str(path))
            for name, (restype, argtypes) in _SIGNATURES.items():
                function = getattr(lib, name)
                function.restype = restype
                function.argtypes = argtypes
            _lib = lib
        return _lib


def available() -> bool:
    try:
        load()
    except OSError:
        return False
    return True


# Moves as the C side writes them: from | to << 6 | promotion << 12.
_MOVES: dict[int, chess.Move] = {}


def encode(move: chess.Move) -> int:
    return move.from_square | move.to_square << 6 | (move.promotion or 0) << 12


def decode(code: int) -> chess.Move:
    move = _MOVES.get(code)
    if move is None:
        move = _MOVES[code] = chess.Move(code & 63, code >> 6 & 63, (code >> 12) or None)
    return move


def _u16(array: np.ndarray):  # noqa: ANN202
    return array.ctypes.data_as(_u16p)


def legal_moves(fen: str) -> list[chess.Move]:
    """The C move generator's legal moves for ``fen`` (tests)."""
    lib = load()
    out = np.zeros(256, dtype=np.uint16)
    n = lib.hn_legal_moves(fen.encode(), _u16(out))
    if n < 0:
        raise ValueError(f"bad FEN {fen!r}")
    return [decode(int(c)) for c in out[:n]]


def perft(fen: str, depth: int) -> int:
    return int(load().hn_perft(fen.encode(), depth))


def fen_after(fen: str, moves: Sequence[chess.Move]) -> str:
    codes = np.array([encode(m) for m in moves] or [0], dtype=np.uint16)
    out = ctypes.create_string_buffer(128)
    if load().hn_fen_after(fen.encode(), _u16(codes), len(moves), out) < 0:
        raise ValueError(f"bad FEN {fen!r}")
    return out.value.decode()


class _RootView:
    """The root's statistics as numpy arrays, shaped like :class:`mcts.Node` for the parts
    :class:`MCTS` reads (stopping rules and results)."""

    def __init__(self, k: int) -> None:
        self.codes = np.zeros(max(k, 1), dtype=np.uint16)
        self.P = np.zeros(k, dtype=np.float32)
        self.N = np.zeros(k)
        self.W = np.zeros(k)
        self.D = np.zeros(k)
        self.moves: list[chess.Move] = []
        self.visits = 1
        self.value_sum = 0.0
        self.draw_sum = 0.0
        self.wdl = np.zeros(3, dtype=np.float32)
        self.n_total = 0

    @property
    def q(self) -> float:
        return self.value_sum / self.visits


class NativeMCTS(MCTS):
    """:class:`MCTS` with the tree walked in C. Same constructor and :meth:`search`."""

    def __init__(self, evaluator: Evaluator, **kwargs: object) -> None:
        self._handle = None
        self._tablebase: Tablebase | None = None
        super().__init__(evaluator, **kwargs)  # type: ignore[arg-type]
        self._lib = load()
        self._capacity = max(1, self.batch)
        handle = self._lib.hn_new(self._capacity, evaluator.history, evaluator.cache_size)
        if not handle:
            raise MemoryError("could not allocate the native search")
        self._handle = handle
        planes = self._lib.hn_nplanes(handle)
        self._planes = [
            np.ctypeslib.as_array(
                self._lib.hn_planes(handle, b), shape=(self._capacity, planes, 8, 8)
            )
            for b in range(2)
        ]
        self._stats = np.zeros(_STATS, dtype=np.int64)
        self._info = np.zeros(7)
        self._view: _RootView | None = None

    def __del__(self) -> None:
        handle, self._handle = getattr(self, "_handle", None), None
        if handle:
            self._lib.hn_free(handle)

    @property
    def tablebase(self) -> Tablebase | None:  # type: ignore[override]
        return self._tablebase

    @tablebase.setter
    def tablebase(self, value: Tablebase | None) -> None:
        self._tablebase = value

    def reset(self) -> None:
        super().reset()
        if self._handle:
            self._lib.hn_reset(self._handle)

    def clear_cache(self) -> None:
        if self._handle:
            self._lib.hn_clear_cache(self._handle)

    def check_tree(self) -> int:
        """0 if the tree's bookkeeping holds (tests); see ``hn_check_tree``."""
        return int(self._lib.hn_check_tree(self._handle))

    def probe(
        self, board: chess.Board, since: int = 0
    ) -> tuple[np.ndarray, tuple[float, float] | None]:
        """The planes and game-end status the search computes for ``board`` at a leaf
        ``since`` plies below the root (tests). Forgets the tree."""
        codes = np.array([encode(m) for m in board.move_stack] or [0], dtype=np.uint16)
        planes = np.zeros(self._planes[0].shape[1:], dtype=np.float32)
        out = np.zeros(2)
        over = self._lib.hn_probe(
            self._handle,
            board.root().fen().encode(),
            _u16(codes),
            len(board.move_stack),
            since,
            planes.ctypes.data_as(_f32p),
            out.ctypes.data_as(_f64p),
        )
        if over < 0:
            raise ValueError(f"bad position {board.fen()}")
        return planes, ((float(out[0]), float(out[1])) if over else None)

    def _sync_params(self) -> None:
        self._lib.hn_set_params(
            self._handle,
            self.c_puct,
            self.fpu_reduction,
            self.c_puct_base,
            self.c_puct_factor,
            self.policy_temperature,
            self.draw_score,
            int(self.twofold_draw),
            self.tablebase.max_pieces if self.tablebase is not None else 0,
        )

    # -- the root ------------------------------------------------------------------------

    def _refresh(self, full: bool = False) -> _RootView:
        """Re-read the root's statistics (all of them with ``full``)."""
        lib, handle, info = self._lib, self._handle, self._info
        k = lib.hn_root_info(handle, info.ctypes.data_as(_f64p))
        view = self._view
        if view is None or len(view.N) != k:
            view = self._view = _RootView(k)
            full = True
        lib.hn_root_edges(
            handle,
            _u16(view.codes) if full else None,
            view.P.ctypes.data_as(_f32p) if full else None,
            view.N.ctypes.data_as(_f64p),
            view.W.ctypes.data_as(_f64p),
            view.D.ctypes.data_as(_f64p),
        )
        if full:
            view.moves = [decode(int(c)) for c in view.codes[:k]]
            view.wdl = info[3:6].astype(np.float32)
        view.visits = int(info[0])
        view.value_sum = float(info[1])
        view.draw_sum = float(info[2])
        view.n_total = int(info[6])
        return view

    def _line(self, root, i: int) -> Line:  # type: ignore[override]  # noqa: ANN001
        if not isinstance(root, _RootView):
            return super()._line(root, i)
        visits = int(root.N[i])
        if visits:
            q = float(root.W[i] / visits)
            draw = float(root.D[i] / visits)
        else:
            q, draw = root.q, root.draw_sum / root.visits
        codes = np.zeros(_PV_MAX, dtype=np.uint16)
        mate_flag = ctypes.c_int(0)
        n = self._lib.hn_pv(self._handle, i, _u16(codes), _PV_MAX, ctypes.byref(mate_flag))
        pv = [decode(int(c)) for c in codes[:n]]
        mate = None
        if mate_flag.value:
            certain = len(pv) <= 2 or (abs(q) >= 0.999 and visits >= 100)
            if certain:
                mate = (len(pv) + 1) // 2 if len(pv) % 2 else -(len(pv) // 2)
        return Line(root.moves[i], visits, float(root.P[i]), q, wdl_from_q(q, draw), pv, mate)

    # -- batches -------------------------------------------------------------------------

    def _submit(self, b: int, n: int) -> Future:
        return self.evaluator.submit(list(self._planes[b][:n]), [0] * n)

    def _finish(self, b: int, n: int, future: Future) -> None:
        parts = future.result()
        logits = np.ascontiguousarray(np.concatenate([p[0] for p in parts]), dtype=np.float32)
        wdl = np.ascontiguousarray(np.concatenate([p[1] for p in parts]), dtype=np.float32)
        self._lib.hn_expand(
            self._handle, b, logits.ctypes.data_as(_f32p), wdl.ctypes.data_as(_f32p), n
        )

    def _probe_tablebase(self, b: int, n: int) -> int:
        """Score the batch's leaves the tables cover; returns the leaves left for the net."""
        lib, handle, tb = self._lib, self._handle, self.tablebase
        assert tb is not None
        buffer = ctypes.create_string_buffer(128)
        hit = False
        for i in range(n):
            if not lib.hn_tb_candidate(handle, b, i):
                continue
            lib.hn_slot_fen(handle, b, i, buffer)
            result = tb.wdl(chess.Board(buffer.value.decode()))
            if result is not None:
                value, draw = (float(result), 0.0) if result != DRAW else (0.0, 1.0)
                lib.hn_resolve(handle, b, i, value, draw)
                hit = True
        return lib.hn_compact(handle, b) if hit else n

    def _gather_batch(self, b: int, want: int) -> tuple[int, int, int, int]:
        """Walk the tree for batch b; returns (leaves for the net, completed, depth sum,
        max depth)."""
        stats = self._stats
        n = self._lib.hn_gather(self._handle, b, want, stats.ctypes.data_as(_i64p))
        if stats[4] and n:
            n = self._probe_tablebase(b, n)
        return n, int(stats[0]), int(stats[1]), int(stats[2])

    # -- search --------------------------------------------------------------------------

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
        if board.chess960 or type(board) is not chess.Board:
            return super().search(
                board,
                limits,
                stop=stop,
                on_info=on_info,
                info_every=info_every,
                searchmoves=searchmoves,
            )
        started = time.monotonic()
        if self.tablebase is not None and self.tablebase.covers(board):
            choice = self.tablebase.root(board.copy())
            if choice is not None and choice.move is not None:
                return self._tablebase_result(choice.move, started)
            if choice is not None and choice.allowed:
                allowed = set(choice.allowed)
                kept = [m for m in searchmoves or () if m in allowed]
                searchmoves = kept or choice.allowed

        lib, handle = self._lib, self._handle
        self._sync_params()
        codes = np.array([encode(m) for m in board.move_stack] or [0], dtype=np.uint16)
        start_fen = board.root().fen()
        reused = lib.hn_set_position(
            handle, start_fen.encode(), _u16(codes), len(board.move_stack), self.max_tree_nodes
        )
        if reused < 0:
            raise ValueError(f"the native search could not set up {board.fen()}")
        out = np.zeros(2)
        state = lib.hn_prepare_root(handle, 0, out.ctypes.data_as(_f64p))
        if state == 2:
            self.reset()
            wdl = wdl_from_q(float(out[0]), float(out[1]))
            return SearchResult([], 1, 0, time.monotonic() - started, 0, 0, wdl)
        if state == 1:
            try:
                self._finish(0, 1, self._submit(0, 1))
            except BaseException:
                lib.hn_cancel(handle, 0)
                raise
        elif state < 0:
            raise MemoryError("the native search ran out of memory")
        self.contempt = lib.hn_begin(handle)
        self._root_turn = board.turn
        self._root_ply = len(board.move_stack)
        self._view = None
        root = self._refresh(full=True)

        mask = None
        if searchmoves:
            wanted = set(searchmoves)
            mask = np.array([m in wanted for m in root.moves])
            if not mask.any():
                mask = None
        if mask is not None:
            flags = mask.astype(np.uint8)
            lib.hn_set_mask(handle, flags.ctypes.data, len(flags))
        else:
            lib.hn_set_mask(handle, None, 0)
        choices = int(mask.sum()) if mask is not None else len(root.moves)

        playouts = depth_sum = seldepth = 0
        batch_time = 0.0
        last_info = started
        pipelined = self.evaluator.overlaps
        inflight: tuple[int, int, Future] | None = None
        b = 0
        try:
            while True:
                if stop is not None and stop.is_set():
                    break
                now = time.monotonic()
                if limits.hard_deadline is not None and now + batch_time >= limits.hard_deadline:
                    break
                if limits.deadline is not None and now + batch_time >= limits.deadline:
                    if limits.hard_deadline is None or not self.unsettled(root, mask):
                        break
                waiting = inflight[1] if inflight is not None else 0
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
                            self._finish(*inflight)
                            playouts += inflight[1]
                            inflight = None
                            root = self._refresh()
                        stop.wait(0.01)
                        continue
                    break
                want = max(1, self.batch // 2) if pipelined else self.batch
                if limits.nodes is not None:
                    want = min(want, limits.nodes - root.visits - waiting)
                t0 = time.monotonic()
                n, done, dsum, dmax = self._gather_batch(b, want)
                future = self._submit(b, n) if n else None
                if inflight is not None:
                    pending, inflight = inflight, None
                    self._finish(*pending)
                    done += pending[1]
                if future is not None:
                    if pipelined:
                        inflight = (b, n, future)
                        b ^= 1
                    else:
                        self._finish(b, n, future)
                        done += n
                batch_time = time.monotonic() - t0
                playouts += done
                depth_sum += dsum
                seldepth = max(seldepth, dmax)
                root = self._refresh()
                if on_info is not None and time.monotonic() - last_info >= info_every:
                    last_info = time.monotonic()
                    on_info(self._result(root, playouts, started, depth_sum, seldepth, reused))
            if inflight is not None:
                pending, inflight = inflight, None
                self._finish(*pending)
                playouts += pending[1]
        except BaseException:
            if inflight is not None:
                lib.hn_cancel(handle, inflight[0])
            lib.hn_cancel(handle, b)
            raise
        root = self._refresh()
        return self._result(root, playouts, started, depth_sum, seldepth, reused, mask)


def make_search(
    evaluator: Evaluator, cfg: SearchConfig, tablebase: Tablebase | None = None
) -> MCTS:
    """The native search if ``cfg.native`` is set and the library builds, else :class:`MCTS`."""
    if cfg.native and available():
        return NativeMCTS.from_config(evaluator, cfg, tablebase)
    return MCTS.from_config(evaluator, cfg, tablebase)
