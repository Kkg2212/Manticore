"""Network: output shapes, masked softmax, conditioning and parameter count."""

from __future__ import annotations

import chess
import numpy as np
import torch

from manticore.config import ModelConfig
from manticore.model.net import Manticore, NetShape, count_parameters, masked_logits
from manticore.prep.encode import encode_board, num_planes
from manticore.prep.moves import POLICY_SIZE, legal_mask


def small(**kwargs) -> Manticore:
    torch.manual_seed(0)
    return Manticore(NetShape(blocks=2, filters=16, **kwargs)).eval()


def test_forward_shapes() -> None:
    for history in (0, 3):
        model = small(history_plies=history)
        planes = torch.randn(5, num_planes(history), 8, 8)
        policy, value = model(planes)
        assert policy.shape == (5, POLICY_SIZE)
        assert value.shape == (5, 3)


def test_masked_softmax_sums_to_one_over_legal_moves() -> None:
    model = small()
    boards = [chess.Board(), chess.Board("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1")]
    planes = torch.from_numpy(np.stack([encode_board(b) for b in boards]))
    legal = torch.from_numpy(np.stack([legal_mask(b) for b in boards]))
    with torch.no_grad():
        policy, value = model(planes)
    probs = torch.softmax(masked_logits(policy, legal), dim=1)
    assert torch.allclose(probs.sum(1), torch.ones(2))
    assert (probs[~legal] == 0).all()
    assert torch.allclose(torch.softmax(value, 1).sum(1), torch.ones(2))


def test_player_zero_is_the_default_and_players_change_the_output() -> None:
    model = small()
    planes = torch.randn(3, num_planes(0), 8, 8)
    with torch.no_grad():
        default, _ = model(planes)
        generic, _ = model(planes, torch.zeros(3, dtype=torch.long))
        carlsen, _ = model(planes, torch.ones(3, dtype=torch.long))
    assert torch.equal(default, generic)
    assert not torch.allclose(default, carlsen)


def test_rating_conditioning_is_optional() -> None:
    plain = small()
    rated = small(rating_conditioning=True)
    assert plain.rating_embed is None and rated.rating_embed is not None
    planes = torch.randn(2, num_planes(0), 8, 8)
    with torch.no_grad():
        a, _ = rated(planes, rating=torch.tensor([10, 10]))
        b, _ = rated(planes, rating=torch.tensor([28, 28]))
    assert not torch.allclose(a, b)
    assert count_parameters(rated) > count_parameters(plain)


def test_default_config_parameter_count() -> None:
    shape = NetShape.from_config(ModelConfig(), history_plies=0)
    params = count_parameters(Manticore(shape))
    # 10 blocks x 128 filters with SE; see the phase 4 notes on the 5-10M target
    assert 3_000_000 < params < 4_000_000
