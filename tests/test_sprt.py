"""SPRT and Elo maths against hand-computed values and the exact likelihood ratio."""

from __future__ import annotations

import math

import pytest

from manticore.eval.sprt import (
    PENTANOMIAL_SCORES,
    SPRT,
    TRINOMIAL_SCORES,
    bounds,
    elo_estimate,
    elo_from_score,
    expected_score,
    llr,
    llr_pentanomial,
)


def exact_llr(counts, scores, elo0: float, elo1: float) -> float:
    """The generalised likelihood ratio itself: log-likelihood of the counts under the most
    likely outcome distribution with mean score s1, minus the same with mean s0.

    The constrained maximum has p_i = q_i / (1 + lam (a_i - s)) with q the observed
    frequencies; lam is found by bisection.
    """
    n = sum(counts)
    q = [c / n for c in counts]

    def loglik(s: float) -> float:
        def constraint(lam: float) -> float:
            return sum(qi * (a - s) / (1 + lam * (a - s)) for qi, a in zip(q, scores, strict=True))

        lo = -1 / (max(scores) - s) + 1e-12
        hi = 1 / (s - min(scores)) - 1e-12
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if constraint(mid) > 0 else (lo, mid)
        lam = (lo + hi) / 2
        p = [qi / (1 + lam * (a - s)) for qi, a in zip(q, scores, strict=True)]
        return sum(c * math.log(pi) for c, pi in zip(counts, p, strict=True) if c)

    return loglik(expected_score(elo1)) - loglik(expected_score(elo0))


def test_logistic_elo_round_trips() -> None:
    assert expected_score(0) == 0.5
    assert expected_score(400) == pytest.approx(10 / 11)
    for elo in (-350.0, -10.0, 0.0, 42.0, 600.0):
        assert elo_from_score(expected_score(elo)) == pytest.approx(elo)
    assert elo_from_score(0.75) == pytest.approx(190.848, abs=1e-3)
    assert elo_from_score(1.0) == math.inf and elo_from_score(0.0) == -math.inf


def test_bounds_for_five_percent_errors() -> None:
    lower, upper = bounds(0.05, 0.05)
    assert upper == pytest.approx(math.log(19)) == pytest.approx(2.944439, abs=1e-6)
    assert lower == pytest.approx(-upper)


def test_llr_matches_the_closed_form() -> None:
    # W = D = L: mean 0.5, variance 1/6, so LLR = 300 (s1 - s0)(1 - s0 - s1) / (1/3)
    # = -900 (s1 - 0.5)^2 with s1 = 1 / (1 + 10^(-1/40)).
    assert llr((100, 100, 100), TRINOMIAL_SCORES, 0, 10) == pytest.approx(-0.18629196140, abs=1e-9)
    # 60 wins, 20 draws, 20 losses: mean 0.7, variance 0.6*0.09 + 0.2*0.04 + 0.2*0.49 = 0.16.
    s0, s1 = 0.5, expected_score(10)
    expected = 100 * (s1 - s0) * (1.4 - s0 - s1) / 0.32
    assert llr((20, 20, 60), TRINOMIAL_SCORES, 0, 10) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    ("counts", "scores"),
    [
        ((120, 300, 140), TRINOMIAL_SCORES),
        ((95, 410, 105), TRINOMIAL_SCORES),
        ((10, 60, 150, 70, 12), PENTANOMIAL_SCORES),
        ((4, 50, 160, 60, 6), PENTANOMIAL_SCORES),
    ],
)
def test_llr_agrees_with_the_exact_likelihood_ratio(counts, scores) -> None:
    approx = llr(counts, scores, 0, 10)
    exact = exact_llr(counts, scores, 0, 10)
    assert approx == pytest.approx(exact, rel=0.02, abs=0.01)


def test_llr_direction_and_pentanomial() -> None:
    assert (
        llr((10, 30, 60), TRINOMIAL_SCORES, 0, 10) > 0 > llr((60, 30, 10), TRINOMIAL_SCORES, 0, 10)
    )
    assert llr((0, 0, 5), TRINOMIAL_SCORES, 0, 10) > 0  # floored counts keep it finite
    assert llr((0, 0, 0), TRINOMIAL_SCORES, 0, 10) == 0.0
    assert llr_pentanomial([0, 2, 10, 6, 2], 0, 10) > 0
    with pytest.raises(ValueError):
        llr_pentanomial([1, 2, 3], 0, 10)


def test_sprt_decisions() -> None:
    test = SPRT(elo0=0, elo1=10, alpha=0.05, beta=0.05, max_games=600)
    assert test.status(3.0, 100) == "H1"
    assert test.status(-3.0, 100) == "H0"
    assert test.status(0.5, 100) == "continue"
    assert test.status(0.5, 600) == "inconclusive"
    # A clearly stronger engine is accepted well before the game limit, a weaker one rejected.
    assert test.status(llr_pentanomial([5, 20, 60, 70, 45], 0, 10), 400) == "H1"
    assert test.status(llr_pentanomial([45, 70, 60, 20, 5], 0, 10), 400) == "H0"


def test_elo_estimate() -> None:
    even = elo_estimate((10, 20, 10), TRINOMIAL_SCORES)
    assert even.elo == pytest.approx(0) and even.low < 0 < even.high
    strong = elo_estimate((5, 10, 25), TRINOMIAL_SCORES)
    assert strong.score == pytest.approx(0.75)
    assert strong.elo == pytest.approx(190.848, abs=1e-3)
    assert strong.low < strong.elo < strong.high
    assert elo_estimate((0, 0, 0), TRINOMIAL_SCORES).samples == 0


def test_no_decision_before_the_minimum_number_of_games() -> None:
    from manticore.eval.sprt import SPRT, llr_pentanomial

    # two identical drawn pairs: the variance estimate is near zero, the LLR far below H0
    tiny = llr_pentanomial([0, 0, 2, 0, 0], 0, 30)
    assert tiny < -2.94
    test = SPRT(elo0=0, elo1=30, min_games=40, max_games=600)
    assert test.status(tiny, 4) == "continue"
    assert test.status(tiny, 40) == "H0"
    assert SPRT(max_games=2, min_games=40).status(0.0, 2) == "inconclusive"
