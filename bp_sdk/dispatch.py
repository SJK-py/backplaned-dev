"""bp_sdk.dispatch — Receive loop, send queue drain, heartbeat.

Runs the receive coroutine that classifies inbound frames:
  - NewTask → TaskContext build + handler invocation + Result emission
  - Result → resolve correlated peer-call Future
  - Cancel → trip cancel token on the matching task
  - Progress → forward to subscriber
  - Ack → resolve send-side Future
  - Ping → respond Pong
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from pydantic import BaseModel, ValidationError

from bp_protocol.frames import (
    AckFrame,
    CancelFrame,
    CatalogUpdateFrame,
    ErrorFrame,
    Frame,
    LlmDeltaFrame,
    LlmResultFrame,
    NewTaskFrame,
    PingFrame,
    PongFrame,
    ProgressFrame,
    ResultFrame,
)
from bp_protocol.types import AgentOutput, TaskStatus
from bp_sdk.context import CancelToken, TaskContext
from bp_sdk.correlation import PendingMap
from bp_sdk.errors import CancellationError, HandlerError

if TYPE_CHECKING:
    from bp_sdk.agent import Agent
    from bp_sdk.transport.base import Transport

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


@dataclass
class _ActiveTask:
    task_id: str
    cancel_token: CancelToken
    handler_task: asyncio.Task


class HandlerExited(Exception):
    """Raised on still-pending peer-call / LLM futures when the
    handler that registered them terminates (review item SDK-H1).

    The dispatcher's `_run_handler` finally drains
    `_task_correlations[task_id]` with this exception so callers
    awaiting those futures fail fast instead of timing out at the
    `correlation_timeout` boundary (default 30 s).

    Carries the originating task_id for log diagnostics. Distinct
    from `CancellationError` (cooperative cancel via cancel_token)
    and `TimeoutError` (correlation_timeout reaper).
    """

    def __init__(self, task_id: str) -> None:
        super().__init__(
            f"handler for task {task_id!r} exited with this future "
            "still pending"
        )
        self.task_id = task_id


class Dispatcher:
    """The runtime that ties Agent + Transport together."""

    def __init__(self, agent: "Agent", transport: "Transport") -> None:
        self.agent = agent
        self.transport = transport
        # Apply per-deployment overrides for the early-resolve buffer
        # tunables (review item gemini-readiness #8). Class-attribute
        # mutation is fine because PendingMap reads them on every
        # call — there's no captured-at-init copy.
        cfg = agent.config
        PendingMap.BUFFER_RESOLVES_S = cfg.pending_buffer_window_s
        PendingMap.BUFFER_MAX_SIZE = cfg.pending_buffer_max_size
        self.pending_acks = PendingMap(
            default_timeout_s=cfg.pending_acks_timeout_s,
        )
        self.pending_results = PendingMap(
            default_timeout_s=cfg.pending_results_timeout_s,
        )
        self._active: dict[str, _ActiveTask] = {}
        self._loops: list[asyncio.Task] = []
        # correlation_id → asyncio.Queue used by streaming LLM calls.
        # Keyed on the LlmRequest.correlation_id; LlmDelta frames are
        # pushed in arrival order and the terminal LlmResult is pushed
        # last, ending the SDK-side iterator.
        self._llm_streams: dict[str, asyncio.Queue] = {}
        # child task_id → asyncio.Queue. Populated by SpawnStream when an
        # agent calls peers.spawn(..., stream=True). _handle_progress
        # pushes ProgressFrames; the matching ResultFrame (handled in
        # _dispatch) is pushed last to terminate iteration.
        self._progress_subscribers: dict[str, asyncio.Queue] = {}
        # task_id → set of (PendingMap, correlation_id) registered
        # while the handler for that task is running. Used to reject
        # in-flight peer-call / LLM futures on handler termination
        # rather than waiting them out at `correlation_timeout`
        # (review item SDK-H1). `register_for_task` enrolls; the
        # done-callback wired on the future untracks on resolve;
        # `_drain_task_correlations` rejects whatever's left when
        # the handler exits.
        self._task_correlations: dict[str, set[tuple["PendingMap", str]]] = {}

    # ------------------------------------------------------------------
    # Run / shutdown
    # ------------------------------------------------------------------

    async def run_until(self, stop_event: asyncio.Event) -> None:
        self.pending_acks.start_reaper()
        self.pending_results.start_reaper()

        recv_loop = asyncio.create_task(self._recv_loop())
        self._loops = [recv_loop]

        # Wait for either external stop or the recv loop dying.
        stop_task = asyncio.create_task(stop_event.wait())
        done, pending = await asyncio.wait(
            [recv_loop, stop_task], return_when=asyncio.FIRST_COMPLETED
        )
        for t in pending:
            t.cancel()

        await self._drain_in_flight(grace_s=30.0)
        for t in self._loops:
            t.cancel()

    async def _drain_in_flight(self, *, grace_s: float) -> None:
        deadline = asyncio.get_running_loop().time() + grace_s
        while self._active:
            now = asyncio.get_running_loop().time()
            if now >= deadline:
                for entry in self._active.values():
                    entry.cancel_token.trip("shutdown")
                break
            await asyncio.sleep(0.1)

    # ------------------------------------------------------------------
    # Receive loop
    # ------------------------------------------------------------------

    async def _recv_loop(self) -> None:
        # Hard cap on consecutive recv failures before bailing out
        # (review item WS-H1). Without it, a synchronous bug in
        # `transport.recv()` (programming error, decoding bug, dead
        # supervisor) busy-loops at 100% CPU spamming `recv_failed`
        # logs forever — `run_until` never sees the dispatcher die.
        # Sixteen consecutive failures with bounded backoff means
        # we tolerate ~10 s of transient transport flakiness, then
        # surface the failure so the agent can shut down or
        # reconnect. The threshold is configurable via
        # `AgentConfig.recv_consecutive_failures_max` (review item
        # gemini-readiness #8) — tune for noisy networks or in
        # tests that want faster failure surfacing.
        MAX_CONSECUTIVE_FAILURES = (
            self.agent.config.recv_consecutive_failures_max
        )
        BACKOFF_INITIAL_S = 0.1
        BACKOFF_MAX_S = 5.0
        consecutive_failures = 0

        while True:
            try:
                frame = await self.transport.recv()
            except asyncio.CancelledError:
                return
            except Exception:  # noqa: BLE001
                consecutive_failures += 1
                logger.exception(
                    "recv_failed",
                    extra={
                        "event": "recv_failed",
                        "consecutive": consecutive_failures,
                    },
                )
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    logger.error(
                        "recv_loop_giving_up",
                        extra={
                            "event": "recv_loop_giving_up",
                            "consecutive": consecutive_failures,
                        },
                    )
                    # Bail; `run_until` watches this task and will
                    # surface the exit. Tasks that need cancel
                    # cleanup are tripped via the stop_event flow.
                    return
                # Exponential backoff with cap. Don't burn CPU
                # while transport recovers / reconnects.
                wait = min(
                    BACKOFF_INITIAL_S * (2 ** (consecutive_failures - 1)),
                    BACKOFF_MAX_S,
                )
                await asyncio.sleep(wait)
                continue

            # Reset on every successful recv — only consecutive
            # failures count toward the bail threshold.
            consecutive_failures = 0
            try:
                await self._dispatch(frame)
            except Exception:  # noqa: BLE001
                logger.exception(
                    "dispatch_failed",
                    extra={"event": "dispatch_failed", "type": frame.type},
                )

    async def _dispatch(self, frame: Frame) -> None:
        if isinstance(frame, NewTaskFrame):
            await self._handle_new_task(frame)
        elif isinstance(frame, ResultFrame):
            # Peer-call results are correlated by task_id (assigned during
            # the spawn ack). PendingMap accepts arbitrary keys.
            self.pending_results.resolve(frame.task_id, frame)
            # If a SpawnStream is iterating progress for this child task,
            # push the Result onto its queue so iteration ends cleanly.
            sub = self._progress_subscribers.pop(frame.task_id, None)
            if sub is not None:
                try:
                    sub.put_nowait(frame)
                except asyncio.QueueFull:
                    pass
        elif isinstance(frame, ProgressFrame):
            await self._handle_progress(frame)
        elif isinstance(frame, CancelFrame):
            await self._handle_cancel(frame)
        elif isinstance(frame, AckFrame):
            self.pending_acks.resolve(frame.ref_correlation_id, frame)
        elif isinstance(frame, PingFrame):
            pong = PongFrame(
                agent_id=self.agent.info.agent_id,
                trace_id=frame.trace_id,
                span_id=frame.span_id,
                ref_correlation_id=frame.correlation_id,
            )
            await self.transport.send(pong)
        elif isinstance(frame, PongFrame):
            self.pending_acks.resolve(frame.ref_correlation_id, frame)
        elif isinstance(frame, LlmDeltaFrame):
            await self._handle_llm_delta(frame)
        elif isinstance(frame, LlmResultFrame):
            await self._handle_llm_result(frame)
        elif isinstance(frame, CatalogUpdateFrame):
            self.transport.update_catalog(frame.available_destinations)
        elif isinstance(frame, ErrorFrame):
            logger.warning(
                "router_error_frame",
                extra={
                    "event": "router_error_frame",
                    "code": frame.code,
                    "message": frame.message,
                },
            )
        else:
            logger.warning(
                "unexpected_frame",
                extra={"event": "unexpected_frame", "type": frame.type},
            )

    # ------------------------------------------------------------------
    # NewTask → handler invocation
    # ------------------------------------------------------------------

    async def _handle_new_task(self, frame: NewTaskFrame) -> None:
        # Acknowledge admission immediately; the handler runs in the
        # background and emits a Result frame on completion.
        ack = AckFrame(
            agent_id=self.agent.info.agent_id,
            trace_id=frame.trace_id,
            span_id=frame.span_id,
            ref_correlation_id=frame.correlation_id,
            accepted=True,
            task_id=frame.task_id,
        )

        # Find a handler. If we can't, reject before acking.
        handler = self._resolve_handler_for(frame)
        if handler is None:
            ack = AckFrame(
                agent_id=self.agent.info.agent_id,
                trace_id=frame.trace_id,
                span_id=frame.span_id,
                ref_correlation_id=frame.correlation_id,
                accepted=False,
                reason="no_handler",
            )
            await self.transport.send(ack)
            return

        # Validate input.
        try:
            payload = handler.input_model.model_validate(frame.payload)
        except ValidationError as exc:
            await self.transport.send(
                AckFrame(
                    agent_id=self.agent.info.agent_id,
                    trace_id=frame.trace_id,
                    span_id=frame.span_id,
                    ref_correlation_id=frame.correlation_id,
                    accepted=False,
                    reason=f"validation_error: {exc.errors()[0]['msg']}",
                )
            )
            return

        await self.transport.send(ack)

        # Build TaskContext + run handler.
        cancel_token = CancelToken()
        ctx = self._build_context(frame, cancel_token)

        handler_task = asyncio.create_task(
            self._run_handler(handler, ctx, payload, frame)
        )
        # NewTaskFrame.task_id is None only on agent → router spawn frames
        # (router assigns the id and acks). Frames the router DELIVERS to
        # an agent always carry the assigned task_id; if we somehow see
        # one without, log and skip the active-tasks bookkeeping rather
        # than relying on `assert` (which `python -O` would strip).
        if frame.task_id is None:
            logger.warning(
                "newtask_without_task_id",
                extra={"event": "newtask_without_task_id"},
            )
            return
        self._active[frame.task_id] = _ActiveTask(
            task_id=frame.task_id,
            cancel_token=cancel_token,
            handler_task=handler_task,
        )

    def _resolve_handler_for(self, frame: NewTaskFrame):  # type: ignore[no-untyped-def]
        """Pick the right handler for the payload.

        Strategy: if exactly one handler is registered, use it. Otherwise,
        try to match by validating the payload against each registered
        input model — the first that passes wins. (A future enhancement
        would have NewTask carry an explicit input-model name.)
        """
        handlers = self.agent.registered_handlers
        if not handlers:
            return None
        if len(handlers) == 1:
            return next(iter(handlers.values()))
        for h in handlers.values():
            try:
                h.input_model.model_validate(frame.payload)
                return h
            except ValidationError:
                continue
        return None

    # ------------------------------------------------------------------
    # Per-task pending-future tracking (review item SDK-H1)
    # ------------------------------------------------------------------

    def register_for_task(
        self,
        pmap: "PendingMap",
        correlation_id: str,
        task_id: Optional[str],
        *,
        timeout_s: Optional[float] = None,
    ) -> "asyncio.Future":
        """Wrap `PendingMap.register` with task ownership tracking.

        When a handler for `task_id` raises (or returns) without
        awaiting the future the SDK is about to register on its
        behalf, `_drain_task_correlations` will reject this future
        immediately rather than letting the caller wait out the
        `correlation_timeout`.

        `task_id=None` (e.g. `<spawn>` placeholder for handler-bootstrap
        paths, or LLM calls outside a handler context) bypasses the
        tracker — the future falls back to the timeout-reaper path
        like before.
        """
        fut = pmap.register(correlation_id, timeout_s=timeout_s)
        if task_id is None or task_id == "<spawn>":
            return fut
        key = (pmap, correlation_id)
        self._task_correlations.setdefault(task_id, set()).add(key)

        # Untrack on natural resolution. `add_done_callback` runs the
        # callback on the next loop iteration if the future is already
        # done, otherwise when it's resolved/rejected. Either way the
        # tracker is cleaned promptly without polluting the resolve /
        # reject hot paths.
        def _untrack(_fut: "asyncio.Future", _key: tuple = key,
                     _tid: str = task_id) -> None:
            s = self._task_correlations.get(_tid)
            if s is not None:
                s.discard(_key)
                if not s:
                    self._task_correlations.pop(_tid, None)
        fut.add_done_callback(_untrack)
        return fut

    def _drain_task_correlations(
        self, task_id: str, exc: BaseException
    ) -> int:
        """Reject every still-pending future this task registered.

        Called from `_run_handler`'s finally so a raised handler
        doesn't leave child spawns / LLM calls hanging until their
        correlation_timeout fires.

        Returns the number of futures actually rejected (those still
        pending; already-resolved ones are skipped to avoid the
        PendingMap `_buffered` stale-entry footgun).
        """
        keys = self._task_correlations.pop(task_id, None)
        if not keys:
            return 0
        rejected = 0
        for pmap, cid in keys:
            # Only reject if the entry is still pending. If `resolve`
            # already popped it, calling `reject` would push the
            # exception into `_buffered` — a stale entry no register
            # would ever consume. Check `_pending` membership first.
            if cid in pmap._pending:
                if pmap.reject(cid, exc):
                    rejected += 1
        return rejected

    def _build_context(
        self, frame: NewTaskFrame, cancel_token: CancelToken
    ) -> TaskContext:
        from bp_sdk.files import ProxyFileManager  # noqa: PLC0415
        from bp_sdk.llm import LlmServiceClient  # noqa: PLC0415
        from bp_sdk.peers import PeerClient  # noqa: PLC0415
        from bp_sdk.progress import ProgressEmitter  # noqa: PLC0415

        bound_log = logger.getChild(self.agent.info.agent_id)
        # Construct service handles. None of them block on construction;
        # actual network/IO happens on first use.
        ctx = TaskContext(
            task_id=frame.task_id or "<spawn>",
            parent_task_id=frame.parent_task_id,
            user_id=frame.user_id,
            user_level=frame.user_level or "",
            session_id=frame.session_id,
            trace_id=frame.trace_id,
            span_id=frame.span_id,
            deadline=frame.deadline,
            cancel_token=cancel_token,
            log=bound_log,
            progress=None,  # filled below
            files=None,     # filled below
            llm=None,       # filled below
            peers=None,     # filled below
        )
        ctx.progress = ProgressEmitter(ctx, self)
        ctx.peers = PeerClient(ctx, self)
        ctx.llm = LlmServiceClient(ctx, self)
        ctx.files = ProxyFileManager(
            ctx,
            inbox_dir=Path(self.agent.config.state_dir) / "inbox" / (frame.task_id or "spawn"),
            router_url=self._http_router_url(),
            embedded=self.agent.config.embedded,
            auth_token=self.agent.config.auth_token,
        )
        return ctx

    def _http_router_url(self) -> str:
        # Derive http(s) base from ws(s) router_url for ProxyFile fetch fallbacks.
        url = self.agent.config.router_url
        if url.startswith("wss://"):
            return "https://" + url[len("wss://") :].split("/v1/")[0]
        if url.startswith("ws://"):
            return "http://" + url[len("ws://") :].split("/v1/")[0]
        return url

    async def _run_handler(
        self,
        handler,  # type: ignore[no-untyped-def]
        ctx: TaskContext,
        payload: BaseModel,
        frame: NewTaskFrame,
    ) -> None:
        status = TaskStatus.SUCCEEDED
        status_code = 200
        output: Optional[AgentOutput] = None
        error: Optional[dict[str, Any]] = None

        try:
            result = await handler.fn(ctx, payload)
            if isinstance(result, AgentOutput):
                output = result
            elif isinstance(result, BaseModel):
                # Coerce arbitrary BaseModel returns into AgentOutput.metadata
                output = AgentOutput(metadata=result.model_dump())
            elif result is None:
                output = AgentOutput()
            else:
                output = AgentOutput(content=str(result))
        except CancellationError as exc:
            status = TaskStatus.CANCELLED
            status_code = exc.status_code
            error = {"code": "cancelled", "message": str(exc)}
        except HandlerError as exc:
            status = TaskStatus.FAILED
            status_code = exc.status_code
            error = {"code": type(exc).__name__, "message": str(exc)}
        except Exception as exc:  # noqa: BLE001
            # Catch-all for unclassified handler failures. Emit a
            # FIXED message — never `str(exc)` — because the result
            # frame flows back through the router to the calling
            # parent agent (and from there to the admin Test Task
            # UI / programmatic consumers). Exception strings often
            # leak host names, file paths, env-variable hints,
            # internal SQL fragments, etc. The full traceback stays
            # in `logger.exception` for ops investigation. Mirrors
            # the router-side review3-M2 fix; the symmetric SDK-
            # side path was previously missed (review item
            # review5-M2).
            logger.exception(
                "handler_unhandled_exception",
                extra={
                    "event": "handler_unhandled_exception",
                    "bp.task_id": frame.task_id,
                },
            )
            status = TaskStatus.FAILED
            status_code = 500
            error = {"code": "InternalError", "message": "internal_error"}
        finally:
            if frame.task_id is not None:
                self._active.pop(frame.task_id, None)
                # Reject every still-pending peer-call / LLM future
                # registered while this handler ran (review item
                # SDK-H1). Without this, a handler that raised
                # before awaiting a child spawn would leave the
                # spawn's ack / result futures hanging until
                # `correlation_timeout` (default 30 s). The drain
                # short-circuits that wait so callers see the
                # failure immediately. `HandlerExited` is the sentinel
                # exception used to distinguish drained futures from
                # genuine timeouts in caller logs.
                self._drain_task_correlations(
                    frame.task_id, HandlerExited(frame.task_id)
                )
            # Tear down the per-task ProxyFile inbox dir (review item
            # SDK-H4). Without this, every task leaks its inbox tree
            # into `state_dir/inbox/<task_id>` until process exit —
            # the docstring on `ProxyFileManager.cleanup` advertised
            # dispatcher-managed lifecycle but no caller existed.
            # `cleanup` is best-effort and swallows its own errors,
            # but wrap defensively so the result-frame send below
            # still happens if some future cleanup path raises.
            files = ctx.files
            if files is not None:
                try:
                    await files.cleanup()
                except Exception:  # noqa: BLE001
                    logger.debug(
                        "files_cleanup_failed",
                        extra={
                            "event": "files_cleanup_failed",
                            "bp.task_id": frame.task_id,
                        },
                        exc_info=True,
                    )

        result_frame = ResultFrame(
            agent_id=self.agent.info.agent_id,
            trace_id=frame.trace_id,
            span_id=frame.span_id,
            task_id=frame.task_id or "",
            parent_task_id=frame.parent_task_id,
            status=status,
            status_code=status_code,
            output=output,
            error=error,
        )
        await self.transport.send(result_frame)

    async def _handle_progress(self, frame: ProgressFrame) -> None:
        # Forward to a SpawnStream iterating this child task, if any.
        # Best-effort: a slow consumer drops progress rather than stalling
        # the recv loop.
        queue = self._progress_subscribers.get(frame.task_id)
        if queue is None:
            return
        try:
            queue.put_nowait(frame)
        except asyncio.QueueFull:
            logger.warning(
                "progress_subscriber_full",
                extra={
                    "event": "progress_subscriber_full",
                    "bp.task_id": frame.task_id,
                },
            )

    async def _handle_cancel(self, frame: CancelFrame) -> None:
        # CancelFrame.task_id is Optional — the LLM-call abort variant
        # carries ref_correlation_id instead, but the router cancels
        # those router-side and does not forward a frame to the agent.
        # Guard explicitly so the dict.get(None) lookup is intentional.
        if frame.task_id is None:
            logger.debug(
                "cancel_without_task_id",
                extra={"event": "cancel_without_task_id"},
            )
            return
        active = self._active.get(frame.task_id)
        if active is not None:
            active.cancel_token.trip(frame.reason)

    # ------------------------------------------------------------------
    # LLM responses
    # ------------------------------------------------------------------

    async def _handle_llm_delta(self, frame: LlmDeltaFrame) -> None:
        from bp_sdk.llm import _frame_delta_to_delta  # noqa: PLC0415

        queue = self._llm_streams.get(frame.ref_correlation_id)
        if queue is None:
            return  # late delta after the iterator was abandoned
        await queue.put(_frame_delta_to_delta(frame))

    async def _handle_llm_result(self, frame: LlmResultFrame) -> None:
        # Streaming case: terminate the iterator queue.
        queue = self._llm_streams.get(frame.ref_correlation_id)
        if queue is not None:
            await queue.put(frame)
            return
        # Non-streaming case: resolve the pending future.
        self.pending_results.resolve(frame.ref_correlation_id, frame)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_dispatcher(agent: "Agent", transport: "Transport") -> Dispatcher:
    return Dispatcher(agent, transport)
