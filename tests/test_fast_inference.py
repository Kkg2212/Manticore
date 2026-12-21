"""The fast play path: batched plane encoding, the generic (player 0) network, the float16
Neural Engine runner and shared move lists."""

from __future__ import annotations

import chess
import numpy as np
import pytest
import torch

from conftest import save_tiny_model
from manticore.engine.evaluator import (
    Evaluator,
    GenericNet,
    coreml_available,
    export_generic_onnx,
)
from manticore.engine.mcts import MCTS, SearchLimits, legal_moves
from manticore.model.checkpoint import load_model
from manticore.prep.dataset import RATING_DIFF_EVEN
from manticore.prep.encode import board_features, encode_board, features_to_planes

needs_coreml = pytest.mark.skipif(
    not coreml_available(), reason="ONNX Runtime has no CoreML provider here"
)

# Knights out and back: the start position occurs again (repetition plane set).
SHUFFLE = ["g1f3", "g8f6", "f3g1", "f6g8"]
EXTRA_FENS = [
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",  # en passant
    "r3k2r/8/8/8/8/8/8/R3K2R b Kq - 57 40",  # black to move, partial rights, high clock
    "8/8/8/8/8/8/8/K6k w - - 255 200",
]


def boards_for_encoding(random_positions: list[chess.Board]) -> list[chess.Board]:
    boards = random_positions[::7] + [chess.Board(f) for f in EXTRA_FENS]
    shuffled = chess.Board()
    for uci in SHUFFLE:
        shuffled.push_uci(uci)
    return [*boards, shuffled]


def test_features_to_planes_matches_encode_board(random_positions) -> None:
    boards = boards_for_encoding(random_positions)
    assert any(b.is_repetition(2) for b in boards)
    assert any(b.has_legal_en_passant() for b in boards)
    batched = features_to_planes([board_features(b) for b in boards])
    single = np.stack([encode_board(b) for b in boards])
    assert batched.dtype == single.dtype == np.float32
    np.testing.assert_array_equal(batched, single)


def test_board_features_uses_the_given_repetition_flag() -> None:
    board = chess.Board()
    for uci in SHUFFLE:
        board.push_uci(uci)
    assert board_features(board)[-1] is True
    assert board_features(board, False)[-1] is False


@pytest.mark.parametrize(
    "shape",
    [{}, {"rating_conditioning": True}, {"value_rating_diff": True}],
    ids=["plain", "rating", "rating-diff"],
)
def test_generic_net_matches_player_zero(tmp_path, random_positions, shape) -> None:
    model, _ = load_model(save_tiny_model(tmp_path / "m.pt", seed=3, **shape))
    with torch.no_grad():  # non-trivial batch norm statistics, so folding is exercised
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.running_mean.uniform_(-0.5, 0.5)
                module.running_var.uniform_(0.5, 2.0)
        if model.diff_embed is not None:
            model.diff_embed.weight.normal_()
    x = torch.from_numpy(np.stack([encode_board(b) for b in random_positions[:16]]))
    n = len(x)
    with torch.no_grad():
        kwargs = {}
        if model.diff_embed is not None:
            kwargs["rating_diff"] = torch.full((n,), RATING_DIFF_EVEN, dtype=torch.long)
        policy, value = model(x, torch.zeros(n, dtype=torch.long), **kwargs)
        mine_policy, mine_wdl = GenericNet(model)(x)
    torch.testing.assert_close(mine_policy, policy, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(mine_wdl, torch.softmax(value, dim=1), atol=1e-5, rtol=1e-4)


def test_generic_onnx_has_a_fixed_batch(tiny_model_path) -> None:
    import onnx

    model, _ = load_model(tiny_model_path)
    graph = onnx.load_from_string(export_generic_onnx(model, 6, half=True)).graph
    (planes,) = graph.input
    dims = [d.dim_value for d in planes.type.tensor_type.shape.dim]
    assert dims == [6, model.shape.in_planes, 8, 8]
    assert planes.type.tensor_type.elem_type == onnx.TensorProto.FLOAT16


def test_unknown_precision_is_rejected(tiny_model_path) -> None:
    model, _ = load_model(tiny_model_path)
    with pytest.raises(ValueError, match="precision"):
        Evaluator(model, "cpu", precision="int8")


@needs_coreml
def test_fp16_runner_close_to_torch(tiny_model_path, random_positions) -> None:
    model, _ = load_model(tiny_model_path)
    torch_eval = Evaluator(model, "cpu", batch_size=8, backend="torch")
    fast = Evaluator(model, "cpu", batch_size=8, backend="coreml", precision="fp16")
    exact = Evaluator(model, "cpu", batch_size=8, backend="coreml", precision="fp32")
    assert fast.batch_size == 4
    # 11 rows: more than the fixed batch of 4, and not a multiple of it
    planes = np.stack([encode_board(b) for b in random_positions[:11]])
    zeros = [0] * len(planes)
    ref_logits, ref_wdl = torch_eval.run(planes, zeros)
    logits, wdl = fast.run(planes, zeros)
    assert logits.shape == ref_logits.shape and logits.dtype == np.float32
    assert np.abs(logits - ref_logits).max() < 0.05
    assert np.abs(wdl - ref_wdl).max() < 0.01
    np.testing.assert_allclose(wdl.sum(axis=1), 1.0, atol=1e-6)
    # any other player id goes to the float32 network with its embedding
    ids = [0, 1, 2, 0, 3]
    a, b = fast.run(planes[:5], ids), exact.run(planes[:5], ids)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    result = MCTS(fast, batch=8).search(chess.Board(), SearchLimits(nodes=60))
    assert result.best is not None and result.best.move in chess.Board().legal_moves
    for evaluator in (torch_eval, fast, exact):
        evaluator.close()


def test_leaf_inputs_give_the_same_evaluations(tiny_model_path, random_positions) -> None:
    model, _ = load_model(tiny_model_path)
    evaluator = Evaluator(model, "cpu", batch_size=8, cache_size=0)
    boards = random_positions[:10]
    keys = [evaluator.key(b) for b in boards]
    inputs = [evaluator.leaf_input(b, k) for b, k in zip(boards, keys, strict=True)]
    assert all(isinstance(i, tuple) for i in inputs)
    outputs = evaluator.submit(inputs, [0] * len(boards)).result()
    planes_out = evaluator.submit([evaluator.planes(b) for b in boards], [0] * 10).result()
    for (la, wa), (lb, wb) in zip(outputs, planes_out, strict=True):
        np.testing.assert_array_equal(la, lb)
        np.testing.assert_array_equal(wa, wb)
    evaluator.close()


def test_leaf_input_with_history_is_planes(tmp_path) -> None:
    model, _ = load_model(save_tiny_model(tmp_path / "h.pt", history_plies=2))
    evaluator = Evaluator(model, "cpu", batch_size=4)
    board = chess.Board()
    board.push_uci("e2e4")
    found = evaluator.leaf_input(board, evaluator.key(board))
    np.testing.assert_array_equal(found, encode_board(board, 2))


def test_legal_moves_are_shared_and_complete(random_positions) -> None:
    for board in random_positions[::5]:
        moves = legal_moves(board)
        assert moves == list(board.legal_moves)
        assert all(a is b for a, b in zip(moves, legal_moves(board), strict=True))
