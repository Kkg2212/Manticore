"""ResNet policy/value network.

Input planes come from :mod:`manticore.prep.encode` (``(B, C, 8, 8)``, mover's view). The
policy head gives 4672 logits in the order of :mod:`manticore.prep.moves`; the value head
gives W/D/L logits from the mover's point of view.

Player conditioning: each player id (0 = generic human) has a 32-dim embedding that is
projected to one bias per trunk channel and added after the input convolution. A single
broadcast add was chosen over FiLM on every block because the elite data is small (a few
million positions per player), so one bias vector per player is much harder to overfit
than per-block scales and shifts, it costs almost nothing, and id 0 stays a plain network.
Rating buckets can condition the trunk the same way when ``rating_conditioning`` is on.

Optional parts (all off in older checkpoints, which load unchanged):

- ``value_rating_diff``: the value head also sees the rating difference between the mover
  and the opponent (an embedding added to its hidden layer). Game results depend on who
  was stronger, so a value head without it learns "the moves strong players choose win"
  (1.b3 looked better than 1.e4). With it, play asks for even ratings
  (``RATING_DIFF_EVEN``) and gets the value of the position itself.
- ``moves_left_head``: predicts the plies left in the game (auxiliary target).
- ``reply_head``: predicts the opponent's next move (auxiliary target, 4672 logits in the
  replier's frame).

``forward`` always returns ``(policy, value)``; :meth:`Manticore.forward_all` also returns
the auxiliary outputs for training.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from manticore.config import ModelConfig
from manticore.prep.dataset import RATING_DIFF_CODES, RATING_DIFF_EVEN
from manticore.prep.encode import MAX_RATING_BUCKET, num_planes
from manticore.prep.moves import POLICY_PLANES

# Value logits are ordered win, draw, loss for the side to move.
WIN, DRAW, LOSS = 0, 1, 2


@dataclass(frozen=True)
class NetShape:
    """Everything needed to rebuild a network, stored in checkpoints next to the weights."""

    blocks: int = 10
    filters: int = 128
    se: bool = True
    se_ratio: int = 4
    player_embed_dim: int = 32
    num_players: int = 16
    rating_conditioning: bool = False
    history_plies: int = 0
    value_rating_diff: bool = False
    moves_left_head: bool = False
    reply_head: bool = False

    @classmethod
    def from_config(cls, model: ModelConfig, history_plies: int) -> NetShape:
        return cls(
            blocks=model.blocks,
            filters=model.filters,
            se=model.se,
            se_ratio=model.se_ratio,
            player_embed_dim=model.player_embed_dim,
            num_players=model.num_players,
            rating_conditioning=model.rating_conditioning,
            history_plies=history_plies,
            value_rating_diff=model.value_rating_diff,
            moves_left_head=model.moves_left_head,
            reply_head=model.reply_head,
        )

    @property
    def in_planes(self) -> int:
        return num_planes(self.history_plies)


class SqueezeExcite(nn.Module):
    def __init__(self, channels: int, ratio: int) -> None:
        super().__init__()
        hidden = max(1, channels // ratio)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=(2, 3))
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))
        return x * s[:, :, None, None]


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, se: bool, se_ratio: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SqueezeExcite(channels, se_ratio) if se else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.se is not None:
            out = self.se(out)
        return F.relu(out + x)


class Manticore(nn.Module):
    """Policy/value ResNet with player (and optionally rating) conditioning."""

    def __init__(self, shape: NetShape) -> None:
        super().__init__()
        self.shape = shape
        f = shape.filters
        self.conv_in = nn.Conv2d(shape.in_planes, f, 3, padding=1, bias=False)
        self.bn_in = nn.BatchNorm2d(f)
        self.player_embed = nn.Embedding(shape.num_players, shape.player_embed_dim)
        self.player_proj = nn.Linear(shape.player_embed_dim, f, bias=False)
        if shape.rating_conditioning:
            self.rating_embed = nn.Embedding(MAX_RATING_BUCKET + 1, shape.player_embed_dim)
            self.rating_proj = nn.Linear(shape.player_embed_dim, f, bias=False)
        else:
            self.rating_embed = None
            self.rating_proj = None
        self.blocks = nn.Sequential(
            *(ResidualBlock(f, shape.se, shape.se_ratio) for _ in range(shape.blocks))
        )

        self.policy_conv = nn.Conv2d(f, f, 3, padding=1, bias=False)
        self.policy_bn = nn.BatchNorm2d(f)
        self.policy_out = nn.Conv2d(f, POLICY_PLANES, 1)

        self.value_conv = nn.Conv2d(f, 32, 1, bias=False)
        self.value_bn = nn.BatchNorm2d(32)
        self.value_fc = nn.Linear(32 * 64, 128)
        self.value_out = nn.Linear(128, 3)
        self.diff_embed = nn.Embedding(RATING_DIFF_CODES, 128) if shape.value_rating_diff else None
        if self.diff_embed is not None:
            nn.init.zeros_(self.diff_embed.weight)

        if shape.moves_left_head:
            self.ml_conv = nn.Conv2d(f, 8, 1, bias=False)
            self.ml_bn = nn.BatchNorm2d(8)
            self.ml_fc = nn.Linear(8 * 64, 128)
            self.ml_out = nn.Linear(128, 1)
        if shape.reply_head:
            self.reply_conv = nn.Conv2d(f, f, 3, padding=1, bias=False)
            self.reply_bn = nn.BatchNorm2d(f)
            self.reply_out = nn.Conv2d(f, POLICY_PLANES, 1)

        nn.init.normal_(self.player_embed.weight, std=0.02)
        if self.rating_embed is not None:
            nn.init.normal_(self.rating_embed.weight, std=0.02)

    def forward(
        self,
        planes: torch.Tensor,
        player: torch.Tensor | None = None,
        rating: torch.Tensor | None = None,
        rating_diff: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(policy_logits (B, 4672), value_logits (B, 3))``.

        ``player`` defaults to all zeros (generic human), ``rating`` to bucket 0 and
        ``rating_diff`` to even ratings. Illegal moves are not masked here; use
        :func:`masked_logits`.
        """
        out = self.forward_all(planes, player, rating, rating_diff, aux=False)
        return out["policy"], out["value"]

    def forward_all(
        self,
        planes: torch.Tensor,
        player: torch.Tensor | None = None,
        rating: torch.Tensor | None = None,
        rating_diff: torch.Tensor | None = None,
        aux: bool = True,
    ) -> dict[str, torch.Tensor]:
        """``policy``, ``value`` and, with ``aux``, ``moves_left`` (B,) and ``reply``
        (B, 4672) where the network has those heads."""
        batch = planes.shape[0]
        if player is None:
            player = torch.zeros(batch, dtype=torch.long, device=planes.device)
        x = self.bn_in(self.conv_in(planes))
        style = self.player_proj(self.player_embed(player))
        if self.rating_embed is not None and self.rating_proj is not None:
            if rating is None:
                rating = torch.zeros(batch, dtype=torch.long, device=planes.device)
            style = style + self.rating_proj(self.rating_embed(rating))
        x = F.relu(x + style[:, :, None, None])
        x = self.blocks(x)

        p = F.relu(self.policy_bn(self.policy_conv(x)))
        out = {"policy": self.policy_out(p).flatten(1)}

        v = self.value_fc(F.relu(self.value_bn(self.value_conv(x))).flatten(1))
        if self.diff_embed is not None:
            if rating_diff is None:
                rating_diff = torch.full(
                    (batch,), RATING_DIFF_EVEN, dtype=torch.long, device=planes.device
                )
            v = v + self.diff_embed(rating_diff)
        out["value"] = self.value_out(F.relu(v))
        if aux and self.shape.moves_left_head:
            m = F.relu(self.ml_bn(self.ml_conv(x)))
            out["moves_left"] = self.ml_out(F.relu(self.ml_fc(m.flatten(1)))).squeeze(1)
        if aux and self.shape.reply_head:
            r = F.relu(self.reply_bn(self.reply_conv(x)))
            out["reply"] = self.reply_out(r).flatten(1)
        return out


def masked_logits(logits: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    """Policy logits with illegal moves set to -inf (``legal`` is a bool mask, same shape)."""
    return logits.masked_fill(~legal, float("-inf"))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
