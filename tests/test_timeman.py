"""Time management: how long each move gets from the clocks."""

from __future__ import annotations

import pytest

from manticore.engine.timeman import (
    Clock,
    expected_moves_left,
    opponent_factor,
    plan_move,
    reserve_ms,
)


def test_expected_moves_left_falls_to_a_floor() -> None:
    assert expected_moves_left(1) == 50
    assert expected_moves_left(26) == pytest.approx(35)
    assert expected_moves_left(60) == expected_moves_left(200) == 20
    assert expected_moves_left(0) == 50


def test_reserve_follows_the_time_control() -> None:
    assert reserve_ms(Clock(60_000, base_ms=60_000)) == 3000  # 1+0: 5% of the clock
    assert reserve_ms(Clock(10_000, base_ms=60_000)) == 3000  # from the start, not now
    assert reserve_ms(Clock(15_000)) == 1000  # never under a second ...
    assert reserve_ms(Clock(900_000, base_ms=900_000)) == 10_000  # ... or over ten
    assert reserve_ms(Clock(180_000, 2000, base_ms=180_000)) == 5000  # 3+2: less two incs
    assert reserve_ms(Clock(900_000, 10_000, base_ms=900_000)) == 300  # big increment


def test_one_minute_game_spends_its_time_sensibly() -> None:
    first = plan_move(Clock(60_000, opp_ms=60_000, fullmove=1, base_ms=60_000), 30)
    assert not first.emergency
    assert first.soft_ms == pytest.approx((60_000 - 30 - 3000) / 50 * 0.6)
    assert first.hard_ms == pytest.approx(4 * first.soft_ms)
    middle = plan_move(Clock(40_000, opp_ms=40_000, fullmove=20, base_ms=60_000), 30)
    assert middle.soft_ms > first.soft_ms  # the opening ramp is over
    # forty moves at the planned pace still leave time on the clock
    clock, fullmove = 60_000.0, 1
    for fullmove in range(1, 41):
        clock -= plan_move(Clock(clock, opp_ms=clock, fullmove=fullmove, base_ms=60_000)).soft_ms
    assert clock > 3000


def test_increment_is_spent_and_never_overspent() -> None:
    plan = plan_move(Clock(20_000, 2000, opp_ms=20_000, opp_inc_ms=2000, fullmove=30), 30)
    assert plan.soft_ms > 2000  # roughly the increment plus a share of the clock
    assert plan.hard_ms <= 0.2 * (20_000 - 30)
    # low on the clock with a big increment: think about the increment, not the clock
    plan = plan_move(Clock(4000, 3000, opp_ms=4000, fullmove=40, base_ms=180_000), 30)
    assert not plan.emergency and plan.hard_ms <= 0.2 * 3970


def test_opponent_clock_shifts_the_time() -> None:
    even = Clock(60_000, opp_ms=60_000, fullmove=20)
    ahead = Clock(60_000, opp_ms=30_000, fullmove=20)
    behind = Clock(60_000, opp_ms=120_000, fullmove=20)
    assert opponent_factor(even) == 1.0
    assert opponent_factor(ahead) == pytest.approx(2**0.5)
    assert opponent_factor(behind) == pytest.approx(2**-0.5)
    assert opponent_factor(Clock(60_000, opp_ms=1000)) == pytest.approx(2**0.5)  # capped
    assert opponent_factor(Clock(60_000)) == 1.0  # unknown
    assert plan_move(ahead).soft_ms > plan_move(even).soft_ms > plan_move(behind).soft_ms


def test_movestogo_spreads_time_to_the_control() -> None:
    plan = plan_move(Clock(600_000, movestogo=10, fullmove=31, base_ms=5_400_000), 0)
    assert plan.soft_ms == pytest.approx((600_000 - 10_000) / 10)
    last = plan_move(Clock(600_000, movestogo=1, fullmove=40, base_ms=5_400_000), 0)
    assert last.hard_ms == pytest.approx(0.8 * 600_000)  # the clock refills after this move


def test_nearly_out_of_time_moves_fast() -> None:
    plan = plan_move(Clock(2500, opp_ms=30_000, fullmove=45, base_ms=60_000), 30)
    assert plan.emergency and plan.soft_ms == plan.hard_ms < 150
    assert "low on time" in plan.describe()
    # just above the reserve the plan would be tiny: fast mode starts there
    edge = plan_move(Clock(4000, opp_ms=30_000, fullmove=60, base_ms=60_000), 30)
    assert edge.emergency and 0 < edge.hard_ms <= 0.05 * 3970
    assert not plan_move(Clock(6000, opp_ms=6000, fullmove=60, base_ms=60_000), 30).emergency
    assert plan_move(Clock(6000, base_ms=6000), 30).emergency  # a 6-second game is all fast
    gone = plan_move(Clock(20, base_ms=60_000), 30)
    assert gone.emergency and gone.hard_ms == 0
    # an increment buys a little more, never more than half of what is left
    plan = plan_move(Clock(500, 1000, base_ms=60_000), 30)
    assert plan.emergency and plan.hard_ms <= 0.5 * 470


def test_scale_and_hard_factor() -> None:
    clock = Clock(own_ms=180_000, own_inc_ms=2000, fullmove=20)
    plain = plan_move(clock)
    more = plan_move(clock, scale=1.5, hard_factor=2.0)
    assert more.soft_ms == pytest.approx(1.5 * plain.soft_ms)
    assert more.hard_ms == pytest.approx(2.0 * more.soft_ms)
