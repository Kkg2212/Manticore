"""HTTP plumbing shared by all ingesters.

Every request goes through one :class:`RateLimiter`, so the whole app makes one request at a
time. An HTTP 429 means wait at least a minute, then back off exponentially; 5xx answers and
network errors get a few short retries. :class:`HttpCache` keeps conditional-GET validators
(ETag / Last-Modified) and compressed bodies for archives that rarely change.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import zstandard

if TYPE_CHECKING:
    from humannet.ingest.state import StateDB

log = logging.getLogger(__name__)


class HttpError(RuntimeError):
    """A request that failed for good, or answered with an unexpected status."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class RateLimiter:
    """Process-wide request gate: one request at a time, and a growing pause after HTTP 429."""

    def __init__(
        self,
        *,
        min_interval: float = 0.0,
        backoff: float = 60.0,
        backoff_max: float = 900.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._lock = threading.Lock()
        self._clock = clock
        self._sleep = sleep
        self.min_interval = min_interval
        self.backoff_initial = backoff
        self.backoff_max = backoff_max
        self._backoff = backoff
        self._next = 0.0

    def configure(self, *, min_interval: float, backoff: float, backoff_max: float) -> None:
        self.min_interval = min_interval
        self.backoff_initial = backoff
        self.backoff_max = backoff_max
        self._backoff = backoff

    @property
    def current_backoff(self) -> float:
        return self._backoff

    @contextmanager
    def slot(self) -> Iterator[None]:
        """Hold the app-wide request slot, after waiting out any pending pause."""
        with self._lock:
            delay = self._next - self._clock()
            if delay > 0:
                self._sleep(delay)
            try:
                yield
            finally:
                self._next = max(self._next, self._clock() + self.min_interval)

    def penalize(self, retry_after: float | None = None) -> float:
        """Register an HTTP 429 and return how long to wait before the next request."""
        wait = max(self._backoff, retry_after or 0.0)
        self._backoff = min(self._backoff * 2, self.backoff_max)
        self._next = self._clock() + wait
        return wait

    def reset(self) -> None:
        """A request went through, so the next 429 starts the back-off from scratch."""
        self._backoff = self.backoff_initial


DEFAULT_LIMITER = RateLimiter()


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after", "")
    return float(value) if value.strip().isdigit() else None


@dataclass
class CachedResponse:
    """Body of a conditional GET; ``changed`` is False when the server answered 304."""

    body: bytes
    changed: bool
    etag: str | None
    last_modified: str | None

    def json(self) -> Any:
        return json.loads(self.body)


class HttpClient:
    """httpx client whose requests all go through the shared limiter, with retries."""

    def __init__(
        self,
        user_agent: str,
        *,
        token: str | None = None,
        limiter: RateLimiter | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 60.0,
        max_retries: int = 5,
        retry_wait: float = 5.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        headers = {"User-Agent": user_agent}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self._client = httpx.Client(
            headers=headers, transport=transport, timeout=timeout, follow_redirects=True
        )
        self.limiter = limiter or DEFAULT_LIMITER
        self.max_retries = max_retries
        self.retry_wait = retry_wait
        self._sleep = sleep

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> HttpClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _send(self, request: httpx.Request, *, stream: bool) -> httpx.Response:
        """Send while the caller holds the slot, retrying 429s, 5xx answers and network errors."""
        host = request.url.host
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.send(request, stream=stream)
            except httpx.TransportError as exc:
                if attempt == self.max_retries:
                    raise HttpError(f"{request.method} {request.url} failed: {exc}") from exc
                wait = self.retry_wait * (attempt + 1)
                log.warning("%s: %s; retrying in %.0f s", host, exc, wait)
                self._sleep(wait)
                continue
            status = response.status_code
            if status != 429 and status < 500:
                self.limiter.reset()
                return response
            response.close()
            if attempt == self.max_retries:
                raise HttpError(
                    f"{request.url} still answers {status} after {attempt + 1} tries", status
                )
            if status == 429:
                wait = self.limiter.penalize(_retry_after(response))
            else:
                wait = self.retry_wait * (attempt + 1)
            log.warning("%s answered %d; waiting %.0f s", host, status, wait)
            self._sleep(wait)
        raise AssertionError("unreachable")

    @staticmethod
    def _checked(response: httpx.Response, allow_404: bool) -> httpx.Response | None:
        if response.status_code == 404 and allow_404:
            return None
        if response.status_code >= 400:
            raise HttpError(f"{response.url} answered {response.status_code}", response.status_code)
        return response

    def get(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        allow_404: bool = False,
    ) -> httpx.Response | None:
        """GET with the body read; None for a 404 when ``allow_404`` is set."""
        request = self._client.build_request("GET", url, params=params, headers=headers)
        with self.limiter.slot():
            response = self._send(request, stream=False)
        return self._checked(response, allow_404)

    def get_json(self, url: str, **kwargs: Any) -> Any | None:
        response = self.get(url, **kwargs)
        return None if response is None else response.json()

    def post(
        self, url: str, *, content: str, headers: dict[str, str] | None = None
    ) -> httpx.Response:
        request = self._client.build_request("POST", url, content=content, headers=headers)
        with self.limiter.slot():
            response = self._send(request, stream=False)
        checked = self._checked(response, allow_404=False)
        assert checked is not None
        return checked

    @contextmanager
    def stream(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        allow_404: bool = False,
    ) -> Iterator[httpx.Response | None]:
        """Stream a response, holding the request slot until the body has been consumed."""
        request = self._client.build_request("GET", url, params=params, headers=headers)
        with self.limiter.slot():
            response = self._send(request, stream=True)
            try:
                yield self._checked(response, allow_404)
            finally:
                response.close()

    def fetch_cached(
        self, url: str, cache: HttpCache, *, allow_404: bool = False
    ) -> CachedResponse | None:
        """Conditional GET against ``cache``. Call ``cache.store`` once the body is processed."""
        entry = cache.lookup(url)
        headers = {}
        if entry is not None:
            if entry.etag:
                headers["If-None-Match"] = entry.etag
            if entry.last_modified:
                headers["If-Modified-Since"] = entry.last_modified
        response = self.get(url, headers=headers, allow_404=allow_404)
        if response is None:
            return None
        if response.status_code == 304:
            if entry is None:
                raise HttpError(f"{url} answered 304 to an unconditional request", 304)
            return CachedResponse(cache.load(entry), False, entry.etag, entry.last_modified)
        return CachedResponse(
            response.content,
            True,
            response.headers.get("etag"),
            response.headers.get("last-modified"),
        )


@dataclass(frozen=True)
class CacheEntry:
    url: str
    etag: str | None
    last_modified: str | None
    filename: str


class HttpCache:
    """Response bodies (zstd files) and their validators (state DB rows), keyed by URL."""

    def __init__(self, state: StateDB, directory: Path) -> None:
        self.state = state
        self.directory = directory

    def lookup(self, url: str) -> CacheEntry | None:
        row = self.state.http_cache_get(url)
        if row is None or not (self.directory / row[2]).is_file():
            return None
        etag, last_modified, filename = row
        return CacheEntry(url, etag, last_modified, filename)

    def load(self, entry: CacheEntry) -> bytes:
        return zstandard.decompress((self.directory / entry.filename).read_bytes())

    def store(self, url: str, response: CachedResponse) -> None:
        """Remember a response; a 304 needs nothing new."""
        if not response.changed:
            return
        filename = hashlib.sha1(url.encode("utf-8")).hexdigest() + ".json.zst"
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / filename).write_bytes(zstandard.compress(response.body, 10))
        self.state.http_cache_put(url, response.etag, response.last_modified, filename)
