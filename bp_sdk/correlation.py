"""bp_sdk.correlation — SDK-side pending acks and pending peer results."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class _Pending:
    future: asyncio.Future[Any]
    deadline: float = field(default=0.0)


class PendingMap:
    """Generic correlation_id → Future map with timeout reaping.

    Late-arriving resolve()s for keys that have not been registered yet
    are buffered for a short window so a subsequent register() picks
    them up immediately. This handles the unavoidable race when the
    receive loop processes a result before the awaiting coroutine has
    registered its future (e.g. after a multi-step spawn → ack →
    register-result-future flow).

    `_buffered` is capped at `BUFFER_MAX_SIZE` and ordered insertion-
    first so the oldest entry is evicted when a new resolve would
    overflow. The reaper trims stale entries every second; the cap
    is the safety net for the window before `start_reaper` runs and
    for high-churn periods that exceed the reaper's tick rate. See
    review item SDK-H3.

    `BUFFER_RESOLVES_S` and `BUFFER_MAX_SIZE` are class attributes
    so an `AgentConfig` can override them per-deployment via
    `PendingMap.BUFFER_RESOLVES_S = config.pending_buffer_window_s`
    at process start (review item gemini-readiness #8). Slow-network
    deployments tune these without forking the SDK.
    """

    BUFFER_RESOLVES_S: float = 5.0
    BUFFER_MAX_SIZE: int = 1024

    def __init__(self, *, default_timeout_s: float) -> None:
        self._pending: dict[str, _Pending] = {}
        # `OrderedDict` so eviction picks the oldest insertion when
        # the cap fires — without ordering we'd evict at random.
        self._buffered: OrderedDict[str, tuple[Any, float]] = OrderedDict()
        self._default_timeout = default_timeout_s
        self._reaper: Optional[asyncio.Task] = None

    def register(
        self, correlation_id: str, *, timeout_s: Optional[float] = None
    ) -> asyncio.Future:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()

        # If a value was buffered for this id, hand it back immediately.
        buffered = self._buffered.pop(correlation_id, None)
        if buffered is not None:
            value, _ts = buffered
            if isinstance(value, BaseException):
                fut.set_exception(value)
            else:
                fut.set_result(value)
            return fut

        self._pending[correlation_id] = _Pending(
            fut, loop.time() + (timeout_s or self._default_timeout)
        )
        return fut

    def resolve(self, correlation_id: str, value: Any) -> bool:
        entry = self._pending.pop(correlation_id, None)
        if entry is None:
            # Buffer for late register(). `get_running_loop` (NOT
            # `get_event_loop`) — the latter is deprecated in 3.12+
            # and raises when no loop is running. Both resolve and
            # reject only run inside the dispatcher's recv loop, so
            # there's always a running loop on the call.
            self._buffer_late_value(correlation_id, value)
            return False
        if not entry.future.done():
            entry.future.set_result(value)
        return True

    def reject(self, correlation_id: str, exc: BaseException) -> bool:
        entry = self._pending.pop(correlation_id, None)
        if entry is None:
            self._buffer_late_value(correlation_id, exc)
            return False
        if not entry.future.done():
            entry.future.set_exception(exc)
        return True

    def _buffer_late_value(self, correlation_id: str, value: Any) -> None:
        """Insert into `_buffered` with FIFO eviction at the cap.

        Without the cap, a runaway recv loop or a stalled-then-restored
        consumer can let `_buffered` grow unbounded. With it, the
        oldest unmatched correlation gets evicted to make room.
        """
        loop = asyncio.get_running_loop()
        # Evict the oldest if at cap. `popitem(last=False)` pulls the
        # earliest insertion; OrderedDict preserves insertion order.
        if (
            len(self._buffered) >= self.BUFFER_MAX_SIZE
            and correlation_id not in self._buffered
        ):
            self._buffered.popitem(last=False)
        self._buffered[correlation_id] = (value, loop.time())

    def reject_all(self, exc: BaseException) -> int:
        rejected = 0
        for cid in list(self._pending):
            if self.reject(cid, exc):
                rejected += 1
        return rejected

    def start_reaper(self) -> None:
        if self._reaper is None or self._reaper.done():
            self._reaper = asyncio.create_task(self._reap())

    async def _reap(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            try:
                await asyncio.sleep(1.0)
                now = loop.time()
                expired = [cid for cid, p in self._pending.items() if p.deadline <= now]
                for cid in expired:
                    self.reject(cid, TimeoutError("correlation_timeout"))
                # Drop buffered entries older than BUFFER_RESOLVES_S.
                stale = [
                    cid
                    for cid, (_, ts) in self._buffered.items()
                    if now - ts > self.BUFFER_RESOLVES_S
                ]
                for cid in stale:
                    self._buffered.pop(cid, None)
            except asyncio.CancelledError:
                return
