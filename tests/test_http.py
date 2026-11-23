"""Shared HTTP plumbing: one request at a time, 429 back-off, retries and the cache."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from humannet.ingest.http import HttpCache, HttpClient, HttpError, RateLimiter
from humannet.ingest.state import StateDB


class FakeClock:
    """Monotonic clock whose sleep() just moves time forward."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def make_client(
    handler: Callable[[httpx.Request], httpx.Response], clock: FakeClock, **kwargs: object
) -> HttpClient:
    limiter = RateLimiter(clock=clock, sleep=clock.sleep)
    return HttpClient(
        "humannet-test/0.1",
        limiter=limiter,
        transport=httpx.MockTransport(handler),
        sleep=clock.sleep,
        retry_wait=1.0,
        **kwargs,
    )


def test_backoff_starts_at_a_minute_and_doubles() -> None:
    clock = FakeClock()
    limiter = RateLimiter(clock=clock, sleep=clock.sleep, backoff=60, backoff_max=300)
    assert [limiter.penalize() for _ in range(5)] == [60, 120, 240, 300, 300]
    limiter.reset()
    assert limiter.penalize() == 60
    assert limiter.penalize(retry_after=500) == 500


def test_a_429_delays_the_next_request() -> None:
    clock = FakeClock()
    limiter = RateLimiter(clock=clock, sleep=clock.sleep)
    limiter.penalize()
    with limiter.slot():
        pass
    assert clock.sleeps == [60]


def test_minimum_interval_between_requests() -> None:
    clock = FakeClock()
    limiter = RateLimiter(clock=clock, sleep=clock.sleep, min_interval=2.0)
    with limiter.slot():
        pass
    with limiter.slot():
        pass
    assert clock.sleeps == [2.0]


def test_only_one_request_at_a_time() -> None:
    limiter = RateLimiter()
    lock = threading.Lock()
    active = peak = 0

    def work() -> None:
        nonlocal active, peak
        with limiter.slot():
            with lock:
                active += 1
                peak = max(peak, active)
            time.sleep(0.005)
            with lock:
                active -= 1

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak == 1


def test_429_waits_at_least_a_minute_then_retries() -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429)
        return httpx.Response(200, json={"ok": True})

    clock = FakeClock()
    client = make_client(handler, clock)
    assert client.get_json("https://lichess.org/api/thing") == {"ok": True}
    assert len(calls) == 2
    assert max(clock.sleeps) >= 60
    assert client.limiter.current_backoff == 60  # reset once a request succeeded


def test_repeated_429s_back_off_exponentially() -> None:
    answers = iter([429, 429, 429, 200])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(next(answers), json={})

    clock = FakeClock()
    make_client(handler, clock).get("https://lichess.org/api/thing")
    assert clock.sleeps == [60, 120, 240]


def test_retry_after_header_is_respected() -> None:
    answers = iter([httpx.Response(429, headers={"Retry-After": "90"}), httpx.Response(200)])
    clock = FakeClock()
    make_client(lambda r: next(answers), clock).get("https://lichess.org/api/thing")
    assert clock.sleeps == [90]


def test_server_errors_get_short_retries() -> None:
    answers = iter([503, 502, 200])
    clock = FakeClock()
    make_client(lambda r: httpx.Response(next(answers)), clock).get("https://x.org/a")
    assert clock.sleeps == [1.0, 2.0]


def test_network_errors_are_retried() -> None:
    state = {"calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        state["calls"] += 1
        if state["calls"] == 1:
            raise httpx.ConnectError("no route")
        return httpx.Response(200, text="fine")

    clock = FakeClock()
    assert make_client(handler, clock).get("https://x.org/a").text == "fine"
    assert state["calls"] == 2


def test_gives_up_after_max_retries() -> None:
    calls = []
    clock = FakeClock()
    client = make_client(lambda r: calls.append(r) or httpx.Response(500), clock, max_retries=2)
    with pytest.raises(HttpError) as info:
        client.get("https://x.org/a")
    assert info.value.status == 500
    assert len(calls) == 3


def test_404_is_none_only_when_allowed() -> None:
    clock = FakeClock()
    client = make_client(lambda r: httpx.Response(404), clock)
    assert client.get("https://x.org/missing", allow_404=True) is None
    with pytest.raises(HttpError):
        client.get("https://x.org/missing")


def test_user_agent_and_token_headers() -> None:
    seen: list[httpx.Headers] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers)
        return httpx.Response(200)

    clock = FakeClock()
    make_client(handler, clock).get("https://x.org/a")
    make_client(handler, clock, token="lip_secret").get("https://x.org/a")
    assert seen[0]["user-agent"] == "humannet-test/0.1"
    assert "authorization" not in seen[0]
    assert seen[1]["authorization"] == "Bearer lip_secret"


def test_streams_hold_the_request_slot_until_closed() -> None:
    clock = FakeClock()
    client = make_client(lambda r: httpx.Response(200, text="a\nb\n"), clock)
    with client.stream("https://x.org/s") as response:
        assert response is not None
        assert client.limiter._lock.locked()
        assert list(response.iter_lines()) == ["a", "b"]
    assert not client.limiter._lock.locked()


def test_conditional_get_cache(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.headers.get("if-none-match") == '"v1"':
            return httpx.Response(304, headers={"etag": '"v1"'})
        return httpx.Response(200, json={"games": [1, 2]}, headers={"etag": '"v1"'})

    url = "https://api.chess.com/pub/player/x/games/2026/10"
    with StateDB(tmp_path / "state.sqlite") as state:
        cache = HttpCache(state, tmp_path / "cache")
        client = make_client(handler, FakeClock())
        first = client.fetch_cached(url, cache)
        assert first is not None and first.changed and first.json() == {"games": [1, 2]}
        cache.store(url, first)
        second = client.fetch_cached(url, cache)
        assert second is not None and not second.changed
        assert second.json() == {"games": [1, 2]}
        assert "if-none-match" not in seen[0].headers
        assert seen[1].headers["if-none-match"] == '"v1"'
