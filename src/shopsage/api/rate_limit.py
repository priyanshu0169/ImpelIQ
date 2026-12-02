"""
Rate limiting and capacity, as two separate mechanisms.

A *request* is spent instantly; a *stream* is held for the whole length of an
answer. One number cannot express both, so:

* TokenBucket       - requests per client per window (429 when exceeded)
* ConcurrencyGuard  - streams open at once, per client (429) and in total (503)

429 means "you, slow down"; 503 means "we are full, not your fault". A customer
must never be told they are being throttled when the service is simply busy.

State is per process: with N replicas the effective allowance is N times larger.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

from shopsage import metrics
from shopsage.api.errors import RateLimited, ServiceUnavailable

MAX_TRACKED_CLIENTS = 10_000


@dataclass
class BucketState:
    tokens: float
    updated: float


@dataclass
class Decision:
    allowed: bool
    limit: int
    remaining: int
    reset_seconds: int  # until the allowance is completely refilled
    retry_after: int  # until ONE request is possible (only meaningful when refused)


class TokenBucket:
    """
    Each client has a bucket of `capacity` tokens that refills continuously.
    A request takes one token; an empty bucket means "wait".
    """

    def __init__(self, capacity: int, window_seconds: float) -> None:
        self.capacity = capacity
        self.refill_per_second = capacity / window_seconds
        self._buckets: dict[str, BucketState] = {}

    def take(self, key: str) -> Decision:
        now = time.monotonic()
        state = self._buckets.get(key) or BucketState(tokens=self.capacity, updated=now)
        state.tokens = min(
            self.capacity, state.tokens + (now - state.updated) * self.refill_per_second
        )
        state.updated = now

        allowed = state.tokens >= 1
        if allowed:
            state.tokens -= 1
        self._buckets[key] = state
        if len(self._buckets) > MAX_TRACKED_CLIENTS:  # forget the oldest client
            self._buckets.pop(next(iter(self._buckets)))

        missing = self.capacity - state.tokens
        return Decision(
            allowed=allowed,
            limit=self.capacity,
            remaining=int(state.tokens),
            reset_seconds=math.ceil(missing / self.refill_per_second),
            retry_after=0 if allowed else math.ceil((1 - state.tokens) / self.refill_per_second),
        )


class ConcurrencyGuard:
    def __init__(self, max_per_client: int, max_total: int) -> None:
        self.max_per_client = max_per_client
        self.max_total = max_total
        self._open: dict[str, int] = {}
        self._total = 0

    def acquire(self, key: str) -> Callable[[], None]:
        """
        Reserve a stream slot, or raise (429/503) *before* the stream opens.
        Returns a release function to call - exactly once - when the stream ends.
        (Not a `with` block: a streaming response keeps running after the route returns.)
        """
        if self._total >= self.max_total:
            metrics.requests_rejected.labels("at_capacity").inc()
            raise ServiceUnavailable(
                "The assistant is at capacity; please try again shortly",
                details={"scope": "service"},
                headers={"Retry-After": "5"},
            )
        if self._open.get(key, 0) >= self.max_per_client:
            metrics.requests_rejected.labels("rate_limited").inc()
            raise RateLimited(
                "Too many answers streaming at once",
                details={"scope": "client"},
                headers={"Retry-After": "2"},
            )
        self._open[key] = self._open.get(key, 0) + 1
        self._total += 1
        released = False

        def release() -> None:
            nonlocal released
            if released:
                return
            released = True
            self._total -= 1
            self._open[key] -= 1
            if self._open[key] == 0:
                del self._open[key]

        return release
