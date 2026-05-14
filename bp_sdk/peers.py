"""bp_sdk.peers — How a handler invokes other agents."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, Optional, Union

from pydantic import BaseModel

from bp_protocol.frames import (
    AckFrame,
    NewTaskFrame,
    ProgressFrame,
    ResultFrame,
)
from bp_protocol.types import AgentInfo, TaskPriority

if TYPE_CHECKING:
    from bp_sdk.context import TaskContext
    from bp_sdk.dispatch import Dispatcher

logger = logging.getLogger(__name__)


class PeerCallError(Exception):
    """Raised when spawn/delegate fails before the destination accepts."""


class SpawnStream:
    """Handle returned by `peers.spawn(..., stream=True)`.

    Async-iterates the child task's `ProgressFrame`s as they arrive and
    exposes the terminal `ResultFrame` via `result()`. Iteration ends
    when the result lands; calling `result()` afterwards returns the
    cached frame without awaiting again.

    **Cleanup contract** (review items WS-H4, SDK-M5). The dispatcher
    keeps `_progress_subscribers[task_id] -> queue` mapping for the
    lifetime of the stream so it can route incoming `ProgressFrame`s.
    Normal completion (result arrives via `__anext__` or `result()`)
    pops the entry. But three abnormal exits used to leak it:

      - Caller breaks out of `async for ... in stream:` early.
      - `result(timeout_s=N)` times out before the result lands.
      - Caller drops the stream without iterating at all.

    The leak persisted forever — every Progress frame for that
    task_id then queued into a dict entry no consumer would ever
    drain. This class now exposes `aclose()` and an
    `__aenter__/__aexit__` pair so callers (and a `__del__` finalizer
    safety net) always pop the subscription, even on abandonment.
    """

    def __init__(
        self,
        *,
        task_id: str,
        queue: "asyncio.Queue",
        result_fut: "asyncio.Future",
        dispatcher: "Dispatcher",
    ) -> None:
        self.task_id = task_id
        self._queue = queue
        self._result_fut = result_fut
        self._dispatcher = dispatcher
        self._result: Optional[ResultFrame] = None
        self._closed = False

    def __aiter__(self) -> "SpawnStream":
        return self

    async def __anext__(self) -> ProgressFrame:
        if self._result is not None:
            # Result already received — clean up subscription on the
            # natural-end iteration path so the dispatcher's
            # `_progress_subscribers[task_id]` doesn't linger.
            self._unsubscribe()
            raise StopAsyncIteration
        item = await self._queue.get()
        if isinstance(item, ResultFrame):
            self._result = item
            self._unsubscribe()
            raise StopAsyncIteration
        return item

    async def __aenter__(self) -> "SpawnStream":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Release the dispatcher subscription and abort any pending
        result-future await. Idempotent — safe to call multiple times.

        Use `async with stream:` (or call this from a `finally`) when
        you might break out of iteration early or stop awaiting
        `result()` before it lands. Without it, `_progress_subscribers`
        leaks the queue entry forever.
        """
        if self._closed:
            return
        self._closed = True
        self._unsubscribe()
        # Cancel the pending-results future if still awaiting. The
        # dispatcher's resolve path is a no-op on already-completed
        # futures, so a late-arriving Result is safely discarded.
        if not self._result_fut.done():
            self._result_fut.cancel()

    def _unsubscribe(self) -> None:
        """Pop our `_progress_subscribers` entry. Idempotent."""
        self._dispatcher._progress_subscribers.pop(self.task_id, None)

    def __del__(self) -> None:
        # Safety net for callers who drop the stream without ever
        # iterating or calling aclose. Pops the dict entry directly
        # — no async work needed because this only mutates a Python
        # dict. The result-future cancel skipped here since we can't
        # await; agents that need that guarantee should use
        # `async with`.
        try:
            self._unsubscribe()
        except Exception:  # noqa: BLE001
            pass

    async def result(self, *, timeout_s: Optional[float] = None) -> ResultFrame:
        """Return the child's `ResultFrame`. Awaits if not yet delivered."""
        if self._result is not None:
            return self._result
        try:
            self._result = await asyncio.wait_for(
                asyncio.shield(self._result_fut), timeout=timeout_s
            )
        except asyncio.TimeoutError as exc:
            # Timing out means the agent abandoned waiting; release
            # the subscription so the dispatcher doesn't keep
            # queueing into a dead consumer.
            self._unsubscribe()
            raise PeerCallError(
                f"spawn result timeout for task {self.task_id}"
            ) from exc
        # Natural success — also unsubscribe in case the caller never
        # iterates progress.
        self._unsubscribe()
        return self._result


class PeerClient:
    """Per-task helper bound to one TaskContext."""

    def __init__(self, ctx: "TaskContext", dispatcher: "Dispatcher") -> None:
        self._ctx = ctx
        self._dispatcher = dispatcher

    # ------------------------------------------------------------------
    # Spawn / delegate
    # ------------------------------------------------------------------

    async def spawn(
        self,
        destination_agent_id: str,
        payload: BaseModel,
        *,
        wait: bool = True,
        stream: bool = False,
        timeout_s: Optional[float] = None,
        idempotency_key: Optional[str] = None,
    ) -> Union[ResultFrame, SpawnStream, str]:
        """Create a child task.

        Returns:
          * `wait=True, stream=False` (default): the child's `ResultFrame`.
          * `wait=True, stream=True`: a `SpawnStream` yielding child
            `ProgressFrame`s; await `.result()` for the terminal frame.
          * `wait=False`: the assigned `task_id` (the parent transitions
            to WAITING_CHILDREN until the result is delivered).
        """
        if stream and not wait:
            raise ValueError("stream=True requires wait=True (use SpawnStream.result())")

        frame = NewTaskFrame(
            agent_id=self._dispatcher.agent.info.agent_id,
            trace_id=self._ctx.trace_id,
            span_id=self._ctx.span_id,
            task_id=None,  # spawn
            parent_task_id=self._ctx.task_id,
            destination_agent_id=destination_agent_id,
            user_id=self._ctx.user_id,
            session_id=self._ctx.session_id,
            priority=TaskPriority.NORMAL,
            idempotency_key=idempotency_key,
            payload=payload.model_dump(),
        )

        # Register a pending ack so we can pick up the assigned
        # task_id. Routed through `register_for_task` so the
        # ack-future is rejected immediately if THIS handler exits
        # before the ack arrives (review item SDK-H1) — otherwise
        # the caller would wait out `correlation_timeout`.
        ack_fut = self._dispatcher.register_for_task(
            self._dispatcher.pending_acks,
            frame.correlation_id,
            self._ctx.task_id,
        )
        await self._dispatcher.transport.send(frame)
        try:
            ack = await ack_fut
        except TimeoutError as exc:
            raise PeerCallError("spawn ack timed out") from exc
        if not isinstance(ack, AckFrame) or not ack.accepted:
            reason = ack.reason if isinstance(ack, AckFrame) else "unknown"
            raise PeerCallError(f"router rejected spawn: {reason}")
        if ack.task_id is None:
            raise PeerCallError("router accepted spawn but did not assign task_id")

        if not wait:
            return ack.task_id

        if stream:
            # Subscribe BEFORE the first ProgressFrame can race in. The
            # dispatcher pushes ProgressFrames here as they arrive and
            # finally pushes the ResultFrame so iteration ends.
            progress_queue: asyncio.Queue = asyncio.Queue()
            self._dispatcher._progress_subscribers[ack.task_id] = progress_queue
            result_fut = self._dispatcher.register_for_task(
                self._dispatcher.pending_results,
                ack.task_id,
                self._ctx.task_id,
                timeout_s=timeout_s,
            )
            return SpawnStream(
                task_id=ack.task_id,
                queue=progress_queue,
                result_fut=result_fut,
                dispatcher=self._dispatcher,
            )

        # Register a pending Result keyed on the assigned task_id.
        result_fut = self._dispatcher.register_for_task(
            self._dispatcher.pending_results,
            ack.task_id,
            self._ctx.task_id,
            timeout_s=timeout_s,
        )
        try:
            result = await result_fut
        except TimeoutError as exc:
            raise PeerCallError(
                f"spawn result timeout for task {ack.task_id}"
            ) from exc
        if not isinstance(result, ResultFrame):
            raise PeerCallError("unexpected response while awaiting Result")
        return result

    async def delegate(
        self,
        destination_agent_id: str,
        payload: BaseModel,
        *,
        handoff_note: Optional[str] = None,
    ) -> None:
        """Hand off the current task. The current handler should return
        immediately afterwards — the delegated agent will terminate the
        task with the parent's task_id.
        """
        frame = NewTaskFrame(
            agent_id=self._dispatcher.agent.info.agent_id,
            trace_id=self._ctx.trace_id,
            span_id=self._ctx.span_id,
            task_id=self._ctx.task_id,  # delegate preserves task_id
            parent_task_id=self._ctx.parent_task_id,
            destination_agent_id=destination_agent_id,
            user_id=self._ctx.user_id,
            session_id=self._ctx.session_id,
            priority=TaskPriority.NORMAL,
            payload={
                **payload.model_dump(),
                **({"handoff_note": handoff_note} if handoff_note else {}),
            },
        )
        ack_fut = self._dispatcher.register_for_task(
            self._dispatcher.pending_acks,
            frame.correlation_id,
            self._ctx.task_id,
        )
        await self._dispatcher.transport.send(frame)
        try:
            ack = await ack_fut
        except TimeoutError as exc:
            raise PeerCallError("delegate ack timed out") from exc
        if not isinstance(ack, AckFrame) or not ack.accepted:
            raise PeerCallError(
                f"router rejected delegate: {ack.reason if isinstance(ack, AckFrame) else 'unknown'}"
            )

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------

    def visible(self, *, for_user_level: Optional[str] = None) -> dict[str, dict[str, Any]]:
        """Return the catalog from the last Welcome frame.

        If `for_user_level` is set, drop entries whose
        `callable_user_levels` does not include the level. By default
        the active task's `user_level` is used; pass `None` explicitly
        to bypass filtering (e.g. admin tooling).
        """
        welcome = getattr(self._dispatcher.transport, "welcome", None)
        catalog: dict[str, dict[str, Any]] = (
            welcome.available_destinations if welcome is not None else {}
        )
        level = for_user_level if for_user_level is not None else self._ctx.user_level
        if not level:
            return catalog
        return {
            agent_id: entry
            for agent_id, entry in catalog.items()
            if level in entry.get("callable_user_levels", [])
        }

    async def find(self, capability: str) -> list[AgentInfo]:
        """Visible agents that provide `capability` and are callable at
        the active task's user level."""
        out: list[AgentInfo] = []
        for agent_id, entry in self.visible().items():
            if capability in entry.get("capabilities", []):
                out.append(_entry_to_info(agent_id, entry))
        return out

    async def describe(self, agent_id: str) -> AgentInfo:
        """Full AgentInfo for a destination from the cached catalog."""
        entry = self.visible().get(agent_id)
        if entry is None:
            raise PeerCallError(f"agent {agent_id!r} not visible")
        return _entry_to_info(agent_id, entry)


def _entry_to_info(agent_id: str, entry: dict[str, Any]) -> AgentInfo:
    return AgentInfo(
        agent_id=agent_id,
        description=entry.get("description", ""),
        groups=entry.get("groups", []),
        capabilities=entry.get("capabilities", []),
        accepts_schema=entry.get("accepts_schema"),
        documentation_url=entry.get("documentation_url"),
        hidden=entry.get("hidden", False),
    )
