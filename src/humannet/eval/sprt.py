"""Sequential probability ratio test on the Elo difference (GSPRT), and Elo estimates.

Elo is logistic: a difference of ``e`` means an expected score of 1 / (1 + 10^(-e / 400)).
The test is the generalised SPRT in the form fishtest uses: with mean score ``x`` and
variance ``v`` of the per-sample scores over ``n`` samples, and ``s0``/``s1`` the expected
scores at ``elo0``/``elo1``,

    LLR = n * (s1 - s0) * (2x - s0 - s1) / (2v)

H1 (``elo1``) is accepted once the LLR reaches log((1 - beta) / alpha) and H0 (``elo0``)
once it falls to log(beta / (1 - alpha)). A sample is a game
(trinomial: loss, draw, win) or, for matches played in colour-swapped pairs on the same
opening, a pair (pentanomial: pair scores 0, 0.5, 1, 1.5, 2). Pairs are the right unit
there because the two games of a pair are not independent. Counts get a tiny floor before
the variance is taken, so a run of identical results gives a finite LLR.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

EPSILON = 1e-3
TRINOMIAL_SCORES = (0.0, 0.5, 1.0)
PENTANOMIAL_SCORES = (0.0, 0.25, 0.5, 0.75, 1.0)


def expected_score(elo: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-elo / 400.0))


def elo_from_score(score: float) -> float:
    """Elo difference for an expected score in (0, 1); infinite at 0 or 1."""
    if score <= 0.0:
        return -math.inf
    if score >= 1.0:
        return math.inf
    return -400.0 * math.log10(1.0 / score - 1.0)


def _mean_var(counts: Sequence[float], scores: Sequence[float]) -> tuple[float, float, float]:
    """(n, mean, variance) of a score distribution given as counts per outcome."""
    n = float(sum(counts))
    floored = [max(c, EPSILON) for c in counts]
    total = sum(floored)
    probs = [c / total for c in floored]
    mean = sum(p * s for p, s in zip(probs, scores, strict=True))
    var = sum(p * (s - mean) ** 2 for p, s in zip(probs, scores, strict=True))
    return n, mean, var


def llr(counts: Sequence[float], scores: Sequence[float], elo0: float, elo1: float) -> float:
    """GSPRT log-likelihood ratio for outcome ``counts`` with per-sample ``scores`` in [0, 1]."""
    n, mean, var = _mean_var(counts, scores)
    if n == 0 or var <= 0:
        return 0.0
    s0, s1 = expected_score(elo0), expected_score(elo1)
    return n * (s1 - s0) * (2.0 * mean - s0 - s1) / (2.0 * var)


def llr_trinomial(wins: int, draws: int, losses: int, elo0: float, elo1: float) -> float:
    return llr((losses, draws, wins), TRINOMIAL_SCORES, elo0, elo1)


def llr_pentanomial(pairs: Sequence[int], elo0: float, elo1: float) -> float:
    """``pairs[k]`` is the number of game pairs in which the candidate scored k / 2 points."""
    if len(pairs) != 5:
        raise ValueError("pentanomial counts need five entries (pair scores 0 .. 2)")
    return llr(pairs, PENTANOMIAL_SCORES, elo0, elo1)


def bounds(alpha: float, beta: float) -> tuple[float, float]:
    """(lower, upper) LLR bounds: H0 is accepted at or below lower, H1 at or above upper."""
    return math.log(beta / (1.0 - alpha)), math.log((1.0 - beta) / alpha)


@dataclass(frozen=True)
class SPRT:
    elo0: float = 0.0
    elo1: float = 10.0
    alpha: float = 0.05
    beta: float = 0.05
    max_games: int = 600
    min_games: int = 40

    def status(self, value: float, games: int) -> str:
        """``H1``, ``H0``, ``inconclusive`` (max games reached) or ``continue``.

        No decision before ``min_games``: after only a few games the score variance is
        badly underestimated (two identical pairs give almost zero), which inflates the
        LLR and could end a test on noise.
        """
        lower, upper = bounds(self.alpha, self.beta)
        if games < min(self.min_games, self.max_games):
            return "continue"
        if value >= upper:
            return "H1"
        if value <= lower:
            return "H0"
        if games >= self.max_games:
            return "inconclusive"
        return "continue"


@dataclass(frozen=True)
class EloEstimate:
    elo: float
    low: float
    high: float
    score: float
    samples: int


def elo_estimate(
    counts: Sequence[float], scores: Sequence[float], z: float = 1.959964
) -> EloEstimate:
    """Elo with a 95% interval from the score distribution (normal approximation)."""
    n, _, var = _mean_var(counts, scores)
    if n == 0:
        return EloEstimate(0.0, -math.inf, math.inf, 0.5, 0)
    score = sum(c * s for c, s in zip(counts, scores, strict=True)) / n
    half = z * math.sqrt(var / n)
    return EloEstimate(
        elo_from_score(score),
        elo_from_score(score - half),
        elo_from_score(score + half),
        score,
        int(n),
    )
