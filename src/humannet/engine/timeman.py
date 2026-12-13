"""How long to think about a move when the clocks are running.

UCI's ``go`` brings both clocks (``wtime``/``btime``), both increments and, for "N moves in
T minutes" time controls, ``movestogo``. A move's plan takes into account:

- **The engine's own clock and increment.** The time above a small reserve is spread over
  the moves the game is still expected to last: ``movestogo`` when the GUI sends it, else
  50 at the start, falling to 20 late in the game. Every one of those moves also brings
  its increment.
- **The opponent's clock.** With more time than the opponent the engine spends up to 41%
  more per move. With less it spends up to 29% less, so it doesn't fall further behind.
- **The time control.** The starting clock (the largest one seen this game) sets the
  reserve: 5% of it, between 1 and 10 seconds, less two increments. Below the reserve, or
  once the time a move would get falls under 0.1 s (a fast move's cost), the engine is
  nearly out of time and plays almost at once (``emergency``): the caller runs a small,
  fixed search, limited to 5% of the clock.
- **The game phase.** The first few moves get somewhat less: the network knows openings
  well, and the time is worth more in the middlegame.

A plan has a soft limit and a hard limit. At the soft limit the search stops if the best
move is settled. If it isn't, the search may continue up to the hard limit, which is
never passed: 4 times the soft limit, and at most 20% of the clock (more when
``movestogo`` is small).
"""

from __future__ import annotations

from dataclasses import dataclass

MAX_MOVES_LEFT = 50.0  # expected moves still to play at the start of a game ...
MIN_MOVES_LEFT = 20.0  # ... falling to this late in the game
MOVES_LEFT_SLOPE = 0.6  # per move played
RESERVE_SHARE = 0.05  # of the starting clock, kept back for playing fast at the end
RESERVE_MIN_MS = 1000.0
RESERVE_MAX_MS = 10_000.0
RESERVE_FLOOR_MS = 300.0  # the least reserve, however large the increment
RESERVE_INCREMENTS = 2.0  # each increment shrinks the reserve by this many of it
OPENING_SCALE = 0.6  # share of the normal time on move 1, rising by ...
OPENING_STEP = 0.05  # ... this per move, to the full time by move 9
OPPONENT_RATIO_LIMIT = 2.0  # clock ratios beyond 2:1 count as 2:1
OPPONENT_POWER = 0.5  # time spent scales with the clock ratio to this power
INCREMENT_HORIZON = 20.0  # moves of increment counted when comparing the two clocks
HARD_FACTOR = 4.0  # an unsettled search may run on to this many times the soft limit
HARD_SHARE = 0.2  # and never more than this share of the clock ...
HARD_SHARE_MAX = 0.8  # ... or this much with a time control in sight (movestogo)
EMERGENCY_SHARE = 0.05  # nearly out of time: think this share of the clock at most
EMERGENCY_BELOW_MS = 100.0  # a plan under this (about a fast move's cost) means fast mode
MIN_THINK_MS = 10.0


@dataclass(frozen=True)
class Clock:
    """The clocks as ``go`` gives them, from the engine's side, plus the game so far."""

    own_ms: float
    own_inc_ms: float = 0.0
    opp_ms: float | None = None
    opp_inc_ms: float = 0.0
    movestogo: int | None = None
    fullmove: int = 1
    base_ms: float | None = None  # the starting clock, when known


@dataclass(frozen=True)
class TimePlan:
    """How long to think: ``soft_ms`` normally, up to ``hard_ms`` if the best move is still
    unsettled. ``emergency`` means nearly out of time: play almost at once."""

    soft_ms: float
    hard_ms: float
    emergency: bool = False

    def describe(self) -> str:
        if self.emergency:
            return f"low on time, moving fast ({self.hard_ms / 1000:.2f}s at most)"
        return f"thinking {self.soft_ms / 1000:.2f}s, up to {self.hard_ms / 1000:.2f}s"


def expected_moves_left(fullmove: int) -> float:
    """How many more moves the game is expected to last at move ``fullmove``."""
    return max(MIN_MOVES_LEFT, MAX_MOVES_LEFT - MOVES_LEFT_SLOPE * (max(fullmove, 1) - 1))


def reserve_ms(clock: Clock) -> float:
    """Time held back for the end of the game; below it the engine plays fast."""
    base = max(clock.base_ms or 0.0, clock.own_ms)
    reserve = min(max(RESERVE_SHARE * base, RESERVE_MIN_MS), RESERVE_MAX_MS)
    return max(reserve - RESERVE_INCREMENTS * clock.own_inc_ms, RESERVE_FLOOR_MS)


def opponent_factor(clock: Clock) -> float:
    """More time per move when ahead on the clock, less when behind."""
    if clock.opp_ms is None:
        return 1.0
    own = max(clock.own_ms + INCREMENT_HORIZON * clock.own_inc_ms, 1.0)
    opp = max(clock.opp_ms + INCREMENT_HORIZON * clock.opp_inc_ms, 1.0)
    ratio = min(max(own / opp, 1.0 / OPPONENT_RATIO_LIMIT), OPPONENT_RATIO_LIMIT)
    return ratio**OPPONENT_POWER


def plan_move(
    clock: Clock,
    overhead_ms: float = 30.0,
    *,
    scale: float = 1.0,
    hard_factor: float = HARD_FACTOR,
) -> TimePlan:
    """The thinking time for one move with ``clock``. ``overhead_ms`` is held back on every
    move for GUI and network lag. ``scale`` multiplies the normal (soft) time and
    ``hard_factor`` is how many times that an unsettled search may run on to (both still
    capped by the share of the clock above)."""
    available = clock.own_ms - overhead_ms
    reserve = reserve_ms(clock)
    left = max(available, 0.0)
    quick = min(EMERGENCY_SHARE * left + 0.5 * clock.own_inc_ms, 0.5 * left)
    fast = TimePlan(quick, quick, emergency=True)
    if available < reserve:
        return fast
    if clock.movestogo:
        moves_left = float(max(clock.movestogo, 1))
        hard_share = min(HARD_SHARE_MAX, max(HARD_SHARE, 1.5 / moves_left))
    else:
        moves_left = expected_moves_left(clock.fullmove)
        hard_share = HARD_SHARE
    future_inc = max(clock.own_inc_ms - overhead_ms, 0.0) * (moves_left - 1)
    per_move = (available - reserve + future_inc) / moves_left
    if per_move < EMERGENCY_BELOW_MS:  # the clock is all but spent, down to the reserve
        return fast
    phase = min(1.0, OPENING_SCALE + OPENING_STEP * (max(clock.fullmove, 1) - 1))
    soft = per_move * phase * opponent_factor(clock) * scale
    hard = min(hard_factor * soft, hard_share * available)
    soft = min(soft, hard)
    return TimePlan(max(soft, MIN_THINK_MS), max(hard, MIN_THINK_MS))
