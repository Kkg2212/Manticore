"""PUCT search: legal moves, mates, game ends, tree reuse, caching, players, sampling."""

from __future__ import annotations

import math
import random
import threading
import time

import chess
import numpy as np
import pytest
import torch

from humannet.engine.evaluator import Evaluator
from humannet.engine.mcts import (
    MCTS,
    Node,
    SearchLimits,
    legal_moves,
    pick_move,
    policy_choice,
    terminal_value,
    wdl_from_q,
    wdl_permille,
    wdl_to_cp,
)
from humannet.model.checkpoint import load_model

MATE_IN_ONE = [
    ("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", "a1a8"),  # back rank
    ("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", "h5f7"),
    ("rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2", "d8h4"),  # black mates
    ("7k/1P6/6K1/8/8/8/8/8 w - - 0 1", "b7b8q"),  # promotion (to a rook mates too)
    ("k7/8/1K6/8/8/8/8/7R w - - 0 1", "h1h8"),
]


@pytest.fixture(scope="module")
def evaluator(tiny_model_path) -> Evaluator:
    model, _ = load_model(tiny_model_path)
    return Evaluator(model, "cpu", batch_size=8, cache_size=10_000)


def check_tree(node: Node) -> None:
    """Visit bookkeeping holds and no virtual loss is left anywhere in the tree."""
    assert node.n_total == int(node.N.sum())
    assert node.visits == 1 + int(node.N.sum())
    assert (node.N >= 0).all()
    assert (np.abs(node.W) <= node.N + 1e-9).all()
    for i, child in enumerate(node.children):
        if child is not None and child.terminal is None:
            assert child.visits == node.N[i]
            check_tree(child)


def test_search_returns_legal_moves(evaluator, random_positions) -> None:
    mcts = MCTS(evaluator, batch=8)
    rng = random.Random(7)
    boards = [b for b in rng.sample(random_positions, 60) if not b.is_game_over()][:30]
    for board in boards:
        mcts.reset()
        result = mcts.search(board, SearchLimits(nodes=48))
        assert result.best is not None
        assert result.best.move in board.legal_moves
        assert {line.move for line in result.lines} == set(board.legal_moves)
        assert all(m in board.legal_moves for m in result.best.pv[:1])
        assert result.nodes <= 48
        assert mcts.root is not None
        check_tree(mcts.root)
        replay = board.copy()
        for move in result.best.pv:
            assert move in replay.legal_moves
            replay.push(move)


@pytest.mark.parametrize(("fen", "mate"), MATE_IN_ONE)
def test_finds_mate_in_one(evaluator, fen: str, mate: str) -> None:
    mcts = MCTS(evaluator, batch=16)
    board = chess.Board(fen)
    assert chess.Move.from_uci(mate) in board.legal_moves
    result = mcts.search(board, SearchLimits(nodes=600))
    assert result.best is not None
    board.push(result.best.move)
    assert board.is_checkmate()
    assert result.best.mate == 1
    assert result.best.q == pytest.approx(1.0)


def test_terminal_values() -> None:
    def value(fen: str, *moves: str) -> tuple[float, float] | None:
        board = chess.Board(fen)
        for move in moves:
            board.push_uci(move)
        return terminal_value(board, legal_moves(board))

    assert value("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", "a1a8") == (-1.0, 0.0)
    assert value("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1") == (0.0, 1.0)  # stalemate
    assert value("8/8/4k3/8/8/3NK3/8/8 w - - 0 1") == (0.0, 1.0)  # K+N v K
    assert value("8/8/4k3/8/8/4K3/8/R7 w - - 100 80") == (0.0, 1.0)  # fifty moves
    assert value("8/8/4k3/8/8/4K3/8/R7 w - - 99 80") is None
    shuffle = ["g1f3", "g8f6", "f3g1", "f6g8"] * 2
    assert value(chess.STARTING_FEN, *shuffle) == (0.0, 1.0)  # third time
    assert value(chess.STARTING_FEN, *shuffle[:4]) is None


def test_game_over_root_gives_no_move(evaluator) -> None:
    result = MCTS(evaluator).search(chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"), SearchLimits(10))
    assert result.best is None and result.lines == []


def test_threefold_in_the_tree_is_a_draw(evaluator) -> None:
    # Two shuffles already played; the next repeat ends the game, so the search sees a draw.
    board = chess.Board()
    for move in ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"]:
        board.push_uci(move)
    mcts = MCTS(evaluator, batch=4)
    result = mcts.search(board, SearchLimits(nodes=200))
    back = next(line for line in result.lines if line.move.uci() == "f6g8")
    assert back.visits > 0
    assert back.q == pytest.approx(0.0) and back.wdl[1] == pytest.approx(1.0)


def test_tree_is_reused_for_the_next_move(evaluator) -> None:
    mcts = MCTS(evaluator, batch=8)
    board = chess.Board()
    first = mcts.search(board, SearchLimits(nodes=300))
    assert first.tree_reused == 0
    best = first.best
    assert best is not None and len(best.pv) >= 2
    board.push(best.pv[0])
    board.push(best.pv[1])
    second = mcts.search(board, SearchLimits(nodes=400))
    assert second.tree_reused > 1
    assert second.nodes <= 400
    check_tree(mcts.root)
    other = mcts.search(chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"), SearchLimits(50))
    assert other.tree_reused == 0


def test_policy_temperature_reshapes_the_priors(evaluator) -> None:
    board = chess.Board()
    raw = MCTS(evaluator, batch=8)
    raw.search(board, SearchLimits(nodes=1))
    p = raw.root.P
    for t in (0.5, 1.6):
        mcts = MCTS(evaluator, batch=8, policy_temperature=t)
        mcts.search(board, SearchLimits(nodes=1))
        want = p ** (1 / t) / (p ** (1 / t)).sum()
        assert np.allclose(mcts.root.P, want)
        assert mcts.root.P.sum() == pytest.approx(1.0)
    hot = MCTS(evaluator, batch=8, policy_temperature=2.0)
    hot.search(board, SearchLimits(nodes=1))
    assert hot.root.P.max() < p.max()  # flatter
    # children get the same treatment, and the search still plays legal moves
    result = hot.search(board, SearchLimits(nodes=200))
    assert result.best is not None and result.best.move in board.legal_moves
    check_tree(hot.root)


def test_c_puct_grows_with_visits(evaluator) -> None:
    flat = MCTS(evaluator, batch=8, c_puct=1.5)
    assert flat.exploration(0) == flat.exploration(10**6) == 1.5
    growing = MCTS(evaluator, batch=8, c_puct=1.5, c_puct_factor=2.0, c_puct_base=100.0)
    assert growing.exploration(0) == pytest.approx(1.5)
    assert growing.exploration(100) == pytest.approx(1.5 + 2.0 * math.log(2.0))
    assert growing.exploration(1000) > growing.exploration(100)
    result = growing.search(chess.Board(), SearchLimits(nodes=200))
    assert result.best is not None
    check_tree(growing.root)


def test_player_change_resets_the_tree(evaluator) -> None:
    mcts = MCTS(evaluator, batch=8)
    board = chess.Board()
    mcts.search(board, SearchLimits(nodes=50))
    mcts.player = 1
    assert mcts.search(board, SearchLimits(nodes=60)).tree_reused == 0


def test_transpositions_share_cached_evaluations(evaluator) -> None:
    evaluator.clear()
    a, b = chess.Board(), chess.Board()
    for move in ["g1f3", "g8f6", "d2d4"]:
        a.push_uci(move)
    for move in ["d2d4", "g8f6", "g1f3"]:
        b.push_uci(move)
    first = evaluator.evaluate([a], [0])[0]
    second = evaluator.evaluate([b], [0])[0]
    assert second is first
    assert (evaluator.hits, evaluator.misses) == (1, 1)
    assert evaluator.key(a, 0) != evaluator.key(a, 1)


def test_player_id_only_on_the_engines_side(evaluator, monkeypatch) -> None:
    from humannet.prep.encode import PlaneLayout

    stm = PlaneLayout(0).stm
    seen: list[tuple[int, bool]] = []
    run_all = evaluator._run_all

    def spy(planes, players):
        seen.extend((p, bool(x[stm, 0, 0])) for x, p in zip(planes, players, strict=True))
        return run_all(planes, players)

    monkeypatch.setattr(evaluator, "_run_all", spy)
    evaluator.clear()
    MCTS(evaluator, batch=8, player=3).search(chess.Board(), SearchLimits(nodes=120))
    assert {p for p, turn in seen if turn == chess.WHITE} == {3}
    assert {p for p, turn in seen if turn == chess.BLACK} == {0}


def test_values_come_from_the_generic_player(evaluator) -> None:
    planes = np.stack([evaluator.planes(chess.Board())] * 2)
    logits, wdl = evaluator.run(planes, [0, 2])
    assert np.allclose(wdl[0], wdl[1])
    assert not np.allclose(logits[0], logits[1])
    with torch.no_grad():
        _, raw = evaluator.model(torch.from_numpy(planes), torch.tensor([0, 2]))
    assert not np.allclose(torch.softmax(raw, 1)[1].numpy(), wdl[1])  # the player row differs


def test_padding_does_not_change_outputs(evaluator) -> None:
    boards = [chess.Board(), chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")]
    planes = np.stack([evaluator.planes(b) for b in boards])
    plain = evaluator.run(planes, [0, 1])
    evaluator.pad = True
    try:
        padded = evaluator.run(planes, [0, 1])
    finally:
        evaluator.pad = False
    assert np.allclose(plain[0], padded[0], atol=1e-5)
    assert np.allclose(plain[1], padded[1], atol=1e-6)


def test_infinite_search_runs_until_stopped(evaluator) -> None:
    stop = threading.Event()
    out = {}
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    worker = threading.Thread(
        target=lambda: out.setdefault(
            "r", MCTS(evaluator, batch=8).search(board, SearchLimits(infinite=True), stop=stop)
        )
    )
    worker.start()
    time.sleep(0.3)
    assert worker.is_alive()
    stop.set()
    worker.join(5)
    assert not worker.is_alive()
    assert out["r"].best.move.uci() == "a1a8"


def test_time_limit_and_searchmoves(evaluator) -> None:
    board = chess.Board()
    started = time.monotonic()
    result = MCTS(evaluator, batch=8).search(
        board,
        SearchLimits(deadline=time.monotonic() + 0.3),
        searchmoves=[chess.Move.from_uci("a2a3")],
    )
    assert time.monotonic() - started < 1.0
    assert [line.move.uci() for line in result.lines] == ["a2a3"]


def test_pick_move_and_policy_sampling(evaluator) -> None:
    board = chess.Board()
    result = MCTS(evaluator, batch=8).search(board, SearchLimits(nodes=200))
    rng = random.Random(1)
    assert pick_move(result, 0.0, rng) is result.lines[0]
    sampled = {pick_move(result, 2.0, rng).move for _ in range(200)}
    assert len(sampled) > 1 and sampled <= {line.move for line in result.lines if line.visits}

    greedy = policy_choice(evaluator, board, 0, 0.0, rng)
    assert greedy is not None
    assert greedy.move == greedy.moves[int(np.argmax(greedy.priors))]
    counts: dict[chess.Move, int] = {}
    for _ in range(3000):
        move = policy_choice(evaluator, board, 0, 1.0, rng).move
        counts[move] = counts.get(move, 0) + 1
    expected = dict(zip(greedy.moves, greedy.priors.tolist(), strict=True))
    for move, n in counts.items():
        assert abs(n / 3000 - expected[move]) < 0.03
    assert (
        policy_choice(evaluator, chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"), 0, 1, rng) is None
    )


def test_score_conversions() -> None:
    assert wdl_to_cp(0.0) == 0
    assert wdl_to_cp(0.5) == -wdl_to_cp(-0.5) == 89
    values = [wdl_to_cp(q) for q in np.linspace(-1, 1, 41)]
    assert values == sorted(values)
    assert 12_000 < wdl_to_cp(1.0) < 13_000
    assert wdl_from_q(0.2, 0.4) == pytest.approx((0.4, 0.4, 0.2))
    for wdl in [(0.3333, 0.3333, 0.3334), (1.0, 0.0, 0.0), (0.0005, 0.999, 0.0005)]:
        assert sum(wdl_permille(wdl)) == 1000


class _Pipelined(Evaluator):
    """A CPU evaluator that makes the search keep a batch in flight, as with CoreML."""

    @property
    def overlaps(self) -> bool:
        return True


@pytest.fixture(scope="module")
def pipelined(tiny_model_path) -> Evaluator:
    model, _ = load_model(tiny_model_path)
    return _Pipelined(model, "cpu", batch_size=8, cache_size=10_000)


def test_pipelined_search_keeps_the_tree_consistent(pipelined, random_positions) -> None:
    mcts = MCTS(pipelined, batch=8)
    boards = [b for b in random.Random(3).sample(random_positions, 40) if not b.is_game_over()]
    for board in boards[:20]:
        mcts.reset()
        result = mcts.search(board, SearchLimits(nodes=64))
        assert result.best is not None and result.best.move in board.legal_moves
        assert result.nodes <= 64
        check_tree(mcts.root)
    deadline = SearchLimits(deadline=time.monotonic() + 0.3)
    mcts.reset()
    result = mcts.search(chess.Board(), deadline)
    assert result.best is not None
    check_tree(mcts.root)


@pytest.mark.parametrize(("fen", "mate"), MATE_IN_ONE)
def test_pipelined_search_finds_mate_in_one(pipelined, fen: str, mate: str) -> None:
    mcts = MCTS(pipelined, batch=16)
    board = chess.Board(fen)
    result = mcts.search(board, SearchLimits(nodes=600))
    board.push(result.best.move)
    assert board.is_checkmate() and result.best.mate == 1


def test_folded_batch_norm_matches_the_network(evaluator) -> None:
    import copy

    from humannet.engine.evaluator import fold_batch_norm

    model = copy.deepcopy(evaluator.model)
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.running_mean.uniform_(-0.5, 0.5)
            module.running_var.uniform_(0.5, 2.0)
    planes = torch.from_numpy(np.stack([evaluator.planes(chess.Board())] * 3))
    players = torch.tensor([0, 1, 2])
    with torch.no_grad():
        ref = model(planes, players)
        out = fold_batch_norm(model)(planes, players)
    for a, b in zip(ref, out, strict=True):
        assert torch.allclose(a, b, atol=1e-4)


@pytest.mark.skipif(
    not __import__("humannet.engine.evaluator", fromlist=["x"]).coreml_available(),
    reason="ONNX Runtime has no CoreML provider here",
)
def test_coreml_backend_matches_torch(tiny_model_path) -> None:
    model, _ = load_model(tiny_model_path)
    torch_eval = Evaluator(model, "cpu", batch_size=8, backend="torch")
    coreml = Evaluator(model, "cpu", batch_size=8, backend="coreml")
    assert coreml.overlaps and not torch_eval.overlaps
    boards = [chess.Board(), chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")]
    planes = np.stack([torch_eval.planes(b) for b in boards])
    a, b = torch_eval.run(planes, [0, 1]), coreml.run(planes, [0, 1])
    assert np.abs(a[0] - b[0]).max() < 1e-3 and np.abs(a[1] - b[1]).max() < 1e-4
    result = MCTS(coreml, batch=8).search(chess.Board(), SearchLimits(nodes=80))
    assert result.best.move in chess.Board().legal_moves
    coreml.close()
