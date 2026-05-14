"""bp_router.dispatch — Frame-type → action dispatch.

The receive loop in `ws_hub` decodes one frame at a time and calls
`dispatch_frame`. Side effects are pushed to the right subsystem
(tasks, correlation, observability).
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, Optional

from bp_protocol.frames import (
    AckFrame,
    CancelFrame,
    ErrorCode,
    Frame,
    LlmDeltaFrame,
    LlmRequestFrame,
    LlmResultFrame,
    NewTaskFrame,
    PingFrame,
    PongFrame,
    ProgressFrame,
    ResultFrame,
)
from bp_protocol.types import TaskState
from bp_router.delivery import fanout_frame

if TYPE_CHECKING:
    from bp_router.app import AppState
    from bp_router.llm.service import TokenUsage, ToolCall
    from bp_router.ws_hub import SocketEntry

logger = logging.getLogger(__name__)


def _serialize_tool_calls(
    calls: "list[ToolCall | None]",
) -> "list[dict[str, Any]]":
    """Flatten neutral ToolCall dataclasses into wire-frame dicts.

    Each entry carries `id`, `name`, `args`, and an optional
    `thought_signature`. Gemini 3 returns a signature on the FIRST
    function call of any function-calling response and requires it
    round-tripped on the next turn — preserving it on the dict is the
    point of this serializer.
    """
    out: list[dict[str, Any]] = []
    for tc in calls:
        if tc is None:
            continue
        d: dict[str, Any] = {"id": tc.id, "name": tc.name, "args": tc.args}
        if tc.thought_signature is not None:
            d["thought_signature"] = tc.thought_signature
        out.append(d)
    return out


def _serialize_usage(usage: "TokenUsage") -> "dict[str, int]":
    """TokenUsage → wire-frame usage dict, omitting zero counts."""
    out: dict[str, int] = {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
    }
    if usage.thoughts_tokens:
        out["thoughts_tokens"] = usage.thoughts_tokens
    if usage.cache_read_tokens:
        out["cache_read_tokens"] = usage.cache_read_tokens
    if usage.cache_write_tokens:
        out["cache_write_tokens"] = usage.cache_write_tokens
    return out


async def dispatch_frame(
    state: "AppState",
    entry: "SocketEntry",
    frame: Frame,
) -> None:
    """Route an inbound frame to the right handler."""
    try:
        from bp_router.observability.metrics import frames_total  # noqa: PLC0415

        frames_total.labels(direction="recv", type=frame.type).inc()
    except Exception:  # noqa: BLE001
        pass

    if isinstance(frame, NewTaskFrame):
        await _handle_new_task(state, entry, frame)
    elif isinstance(frame, ResultFrame):
        await _handle_result(state, entry, frame)
    elif isinstance(frame, ProgressFrame):
        await _handle_progress(state, entry, frame)
    elif isinstance(frame, CancelFrame):
        await _handle_cancel(state, entry, frame)
    elif isinstance(frame, AckFrame):
        await _handle_ack(state, entry, frame)
    elif isinstance(frame, PingFrame):
        await _handle_ping(state, entry, frame)
    elif isinstance(frame, PongFrame):
        await _handle_pong(state, entry, frame)
    elif isinstance(frame, LlmRequestFrame):
        await _handle_llm_request(state, entry, frame)
    else:
        logger.warning(
            "unexpected_frame_in_dispatch",
            extra={"event": "unexpected_frame_in_dispatch", "type": frame.type},
        )


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------


async def _handle_new_task(
    state: "AppState", entry: "SocketEntry", frame: NewTaskFrame
) -> None:
    """Validate, ACL-check, admit, dispatch."""
    from bp_router.tasks import AdmitError, admit_task  # noqa: PLC0415

    try:
        task_id = await admit_task(state, frame, caller_agent_id=entry.agent_id)
    except AdmitError as exc:
        ack = AckFrame(
            agent_id="router",
            trace_id=frame.trace_id,
            span_id=frame.span_id,
            ref_correlation_id=frame.correlation_id,
            accepted=False,
            reason=exc.message,
        )
        await entry.outbox.put(ack)
        return
    except Exception:  # noqa: BLE001
        logger.exception(
            "admit_task_failed",
            extra={"event": "admit_task_failed"},
        )
        ack = AckFrame(
            agent_id="router",
            trace_id=frame.trace_id,
            span_id=frame.span_id,
            ref_correlation_id=frame.correlation_id,
            accepted=False,
            reason="internal_error",
        )
        await entry.outbox.put(ack)
        return

    # Acknowledge the spawn with the assigned task_id.
    ack = AckFrame(
        agent_id="router",
        trace_id=frame.trace_id,
        span_id=frame.span_id,
        ref_correlation_id=frame.correlation_id,
        accepted=True,
        task_id=task_id,
    )
    await entry.outbox.put(ack)


async def _handle_result(
    state: "AppState", entry: "SocketEntry", frame: ResultFrame
) -> None:
    """Persist + propagate to parent. Send Ack to the reporting agent."""
    from bp_router.tasks import complete_task  # noqa: PLC0415

    try:
        await complete_task(state, frame, reporting_agent_id=entry.agent_id)
    except Exception:  # noqa: BLE001
        logger.exception(
            "complete_task_failed",
            extra={"event": "complete_task_failed", "bp.task_id": frame.task_id},
        )
        ack = AckFrame(
            agent_id="router",
            trace_id=frame.trace_id,
            span_id=frame.span_id,
            ref_correlation_id=frame.correlation_id,
            accepted=False,
            reason="internal_error",
        )
        await entry.outbox.put(ack)
        return

    ack = AckFrame(
        agent_id="router",
        trace_id=frame.trace_id,
        span_id=frame.span_id,
        ref_correlation_id=frame.correlation_id,
        accepted=True,
    )
    await entry.outbox.put(ack)


async def _handle_progress(
    state: "AppState", entry: "SocketEntry", frame: ProgressFrame
) -> None:
    """Fan-out to the parent agent's socket. No persistence; best-effort.

    Consults `state.parent_agent_cache` first (review item M-3) — at
    line rate (a chatty agent emitting 100 Progress/s) the per-frame
    SQL JOIN this used to do saturated the default 10-conn pool.
    The cache is populated at admit time, so for any task admitted
    on this worker the lookup is O(1) and we skip the DB round-trip.
    Cache miss falls through to the original SQL; the result is
    back-filled so subsequent Progress frames hit cache — UNLESS
    the task is already in a terminal state, in which case we do
    NOT back-fill (review item review4-M1). Without that guard, a
    late or adversarial Progress frame for a terminal task would
    re-insert the cache entry, and `_notify_task_terminal`'s
    eviction has already fired — nothing else evicts it, so the
    cache grew without bound under sustained stale-Progress
    traffic.

    Caching `None` is meaningful — a root task has no parent, and
    we cache that fact so we don't re-query for it on every frame.
    """
    cache = getattr(state, "parent_agent_cache", None)
    parent_agent_id: Optional[str]
    if cache is not None and frame.task_id in cache:
        parent_agent_id = cache[frame.task_id]
    else:
        pool = state.db_pool  # type: ignore[attr-defined]
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT t.state, t.parent_task_id,
                       parent.agent_id AS parent_agent_id
                FROM tasks t
                LEFT JOIN tasks parent ON parent.task_id = t.parent_task_id
                WHERE t.task_id = $1
                """,
                frame.task_id,
            )
        if row is None:
            # Task doesn't exist (race with admit, or bogus frame).
            # Don't cache the miss — admit may still be in flight.
            return
        parent_agent_id = row["parent_agent_id"]
        # Skip back-fill on terminal rows (review item review4-M1).
        # `_notify_task_terminal` already evicted the cache entry at
        # transition time; if we re-insert here, nothing will evict
        # it again — and a chatty / adversarial agent pumping
        # Progress frames for stale task_ids would grow the cache
        # without bound. The Progress frame still gets fanned out
        # below (best-effort, matches existing behaviour for late
        # frames). `TaskState.is_terminal` is the single source of
        # truth for the membership test.
        if cache is not None and not TaskState(row["state"]).is_terminal:
            cache[frame.task_id] = parent_agent_id
    if parent_agent_id is None:
        return
    fanout_frame(state, [parent_agent_id], frame)


async def _handle_cancel(
    state: "AppState", entry: "SocketEntry", frame: CancelFrame
) -> None:
    """Cancel an in-flight LLM call or recursively cancel a task."""
    # LLM-call abort: cancel just the matching router-side asyncio.Task.
    if frame.ref_correlation_id is not None:
        task = entry.llm_tasks.pop(frame.ref_correlation_id, None)
        if task is not None and not task.done():
            task.cancel()
        return

    if frame.task_id is None:
        return  # malformed; nothing to do

    from bp_router.db import queries  # noqa: PLC0415
    from bp_router.tasks import cancel_task  # noqa: PLC0415

    pool = state.db_pool  # type: ignore[attr-defined]
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT user_id FROM tasks WHERE task_id = $1",
            frame.task_id,
        )
        if row is None:
            return

        # Authorise: the calling agent must be the assignee of the
        # task itself or any of its ancestors WITHIN the same user's
        # tree. Otherwise an agent A1 belonging to user U1 could
        # send Cancel{task_id=X} where X is owned by U2 and the
        # router would happily cancel U2's tree using U2's user_id.
        # The `user_id=row["user_id"]` scoping (review item DB-H3)
        # also stops a cross-user `parent_task_id` chain from
        # bridging the boundary if review item C1 ever regresses.
        authorised = await queries.task_has_ancestor_with_agent(
            conn,
            task_id=frame.task_id,
            agent_id=entry.agent_id,
            user_id=row["user_id"],
        )
    if not authorised:
        logger.warning(
            "cancel_unauthorised",
            extra={
                "event": "cancel_unauthorised",
                "agent_id": entry.agent_id,
                "task_id": frame.task_id,
                "task_user_id": row["user_id"],
            },
        )
        # Drop silently — emitting an explicit error here would let a
        # malicious agent enumerate task IDs (probing for "exists" vs
        # "not authorised" via response timing / shape). Audit the
        # attempt instead.
        return

    await cancel_task(
        state,
        frame.task_id,
        user_id=row["user_id"],
        reason=frame.reason,
        initiator=entry.agent_id,
    )


async def _handle_ack(
    state: "AppState", entry: "SocketEntry", frame: AckFrame
) -> None:
    """Resolve any pending ack for `frame.ref_correlation_id`.

    Scoped to this socket's `inflight_correlations` (review item
    H2 from the second-pass review). Without the membership
    check, agent A1 could craft `Ack{ref_correlation_id=<router→A2
    correlation>}` and resolve A2's pending future — letting a
    malicious agent unblock or short-circuit another agent's
    pending operations. Out-of-band acks are silently dropped
    rather than logged loudly: a chatty agent could otherwise
    log-spam by sending random correlation_ids. The drop is
    counted in `ws_unknown_correlation_total{frame_type="Ack"}`
    so the rate is visible on dashboards (review item L-1).
    """
    if frame.ref_correlation_id not in entry.inflight_correlations:
        from bp_router.observability.metrics import (  # noqa: PLC0415
            ws_unknown_correlation_total,
        )
        ws_unknown_correlation_total.labels(frame_type="Ack").inc()
        return
    state.correlation.resolve(frame.ref_correlation_id, frame)  # type: ignore[attr-defined]


async def _handle_ping(
    state: "AppState", entry: "SocketEntry", frame: PingFrame
) -> None:
    pong = PongFrame(
        agent_id="router",
        trace_id=frame.trace_id,
        span_id=frame.span_id,
        ref_correlation_id=frame.correlation_id,
    )
    await entry.outbox.put(pong)


async def _handle_pong(
    state: "AppState", entry: "SocketEntry", frame: PongFrame
) -> None:
    """Resolve heartbeat Ping for this socket only (review item H2).

    Same shape as `_handle_ack`: the `ref_correlation_id` MUST be a
    Ping THIS socket sent. Without the check, agent A1 sending
    `Pong{ref_correlation_id=<router→A2 ping>}` keeps A2's wedged
    socket alive past its heartbeat-timeout eviction (DoS-by-keepalive).
    The drop is counted in
    `ws_unknown_correlation_total{frame_type="Pong"}`
    so the rate is visible (review item L-1).
    """
    if frame.ref_correlation_id not in entry.inflight_correlations:
        from bp_router.observability.metrics import (  # noqa: PLC0415
            ws_unknown_correlation_total,
        )
        ws_unknown_correlation_total.labels(frame_type="Pong").inc()
        return
    state.correlation.resolve(frame.ref_correlation_id, frame)  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# LLM request handler
# ---------------------------------------------------------------------------


async def _handle_llm_request(
    state: "AppState", entry: "SocketEntry", frame: LlmRequestFrame
) -> None:
    """Run an LLM call against `state.llm_service` and stream/return the result.

    The router-side asyncio.Task is tracked on the SocketEntry so the
    disconnect handler can cancel in-flight LLM work and stop wasting
    provider tokens on a dead client.

    Rejects duplicate `correlation_id`s (review item review4-M5).
    Without the dedup check, a programming error or adversarial agent
    sending two LlmRequests with the same correlation_id would
    silently orphan the first router-side asyncio.Task: it stops
    being tracked in `entry.llm_tasks`, isn't cancelled on
    `_on_disconnect`, and keeps consuming provider tokens until the
    upstream completes naturally. The CancelFrame's
    `ref_correlation_id` abort path also can't reach it. We refuse
    the second request with a typed LlmResult error and leave the
    first request's task running unchanged — the original work
    isn't disrupted and the buggy agent gets a clean signal.
    """
    import asyncio  # noqa: PLC0415

    if frame.correlation_id in entry.llm_tasks:
        existing = entry.llm_tasks[frame.correlation_id]
        if not existing.done():
            logger.warning(
                "llm_request_duplicate_correlation_id",
                extra={
                    "event": "llm_request_duplicate_correlation_id",
                    "bp.agent_id": entry.agent_id,
                    "correlation_id": frame.correlation_id,
                },
            )
            await entry.outbox.put(LlmResultFrame(
                agent_id="router",
                trace_id=frame.trace_id,
                span_id=frame.span_id,
                ref_correlation_id=frame.correlation_id,
                error={
                    "code": ErrorCode.FRAME_INVALID,
                    "message": (
                        "duplicate correlation_id — another LlmRequest "
                        "with this correlation_id is still in flight"
                    ),
                },
            ))
            return
        # Done-but-not-yet-cleaned-up entry: cleanup callback hasn't
        # fired (task can finish before add_done_callback runs). The
        # `_cleanup` below uses identity (`is _t`) when popping, so
        # the prior task's pending callback won't accidentally remove
        # the new task we're about to register (review item review5-M1).

    task = asyncio.create_task(_run_llm_call(state, entry, frame))
    entry.llm_tasks[frame.correlation_id] = task

    def _cleanup(_t: "asyncio.Task") -> None:
        # Identity check (review item review5-M1). The prior fix's
        # `pop(..., None)` was idempotent for a MISSING key but
        # destructive when the key was live and pointed at a
        # DIFFERENT task — exactly the case in the done-but-not-
        # yet-cleaned-up branch above, where the OLD task's queued
        # cleanup would otherwise remove the NEW task from the
        # tracking dict, orphaning it (no _on_disconnect cancel,
        # no Cancel{ref_correlation_id} reachability).
        current = entry.llm_tasks.get(frame.correlation_id)
        if current is _t:
            entry.llm_tasks.pop(frame.correlation_id, None)

    task.add_done_callback(_cleanup)


async def _run_llm_call(
    state: "AppState", entry: "SocketEntry", frame: LlmRequestFrame
) -> None:
    from bp_router.llm.presets import (  # noqa: PLC0415
        PresetNotAllowedError,
        PresetUnknownError,
    )
    from bp_router.llm.retry_classification import (  # noqa: PLC0415
        LlmUpstreamError,
        StreamInterrupted,
    )
    from bp_router.llm.service import Message, ToolSpec  # noqa: PLC0415

    correlation = frame.correlation_id
    # `preset` wins when both are set; otherwise fall back to legacy
    # `model` (which resolves through the same default-preset names).
    preset_name = frame.preset or frame.model

    def _send(out_frame: Frame) -> "asyncio.Future":  # type: ignore[no-untyped-def]
        return entry.outbox.put(out_frame)

    def _err_result(
        message: str,
        *,
        code: str = "internal_error",
        retry_after_seconds: Optional[float] = None,
        upstream_class: Optional[str] = None,
    ) -> LlmResultFrame:
        # Pydantic v2 coerces the dict to `LlmResultError`; `retriable`
        # auto-derives from `code` via `RETRIABLE_LLM_CODES`.
        error_payload: dict[str, Any] = {"code": code, "message": message}
        if retry_after_seconds is not None:
            error_payload["retry_after_seconds"] = retry_after_seconds
        if upstream_class:
            error_payload["upstream_class"] = upstream_class
        return LlmResultFrame(
            agent_id="router",
            trace_id=frame.trace_id,
            span_id=frame.span_id,
            ref_correlation_id=correlation,
            error=error_payload,
        )

    # Look up the caller's user level for the tier gate.
    #
    # Failure handling: if the DB is unreachable, we *fail-closed for
    # tier-gated presets* but proceed for `*` presets (those don't
    # consult user_level anyway). The original code silently swallowed
    # the exception and continued with `user_level=None`, which made
    # tier-pinned routing collapse into "everyone gets `*` only" — a
    # quiet, hard-to-debug degradation. Now we surface a clean
    # `auth_lookup_failed` error code when the requested preset needs
    # the gate, so admins notice the DB outage immediately.
    preset_obj = None
    try:
        preset_obj = state.llm_service.get_preset(preset_name)  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        # `get_preset` shouldn't raise, but defensive — treat as unknown.
        preset_obj = None
    preset_needs_tier = (
        preset_obj is not None and preset_obj.min_user_level != "*"
    )

    user_level: Optional[str] = None
    if frame.user_id:
        # Peek the cache BEFORE acquiring a DB connection
        # (review item L-3). Most calls hit the warm cache; without
        # the peek, every LLM request paid the pool-acquire cost
        # even when no DB query was needed.
        user_level = state.llm_service.peek_user_level_cached(  # type: ignore[attr-defined]
            frame.user_id
        )
        if user_level is None:
            try:
                async with state.db_pool.acquire() as conn:
                    user_level = await state.llm_service.resolve_user_level(  # type: ignore[attr-defined]
                        conn, frame.user_id
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "llm_user_level_lookup_failed",
                    extra={
                        "event": "llm_user_level_lookup_failed",
                        "bp.user_id": frame.user_id,
                        "bp.agent_id": entry.agent_id,
                        "preset_needs_tier": preset_needs_tier,
                    },
                    exc_info=True,
                )
                if preset_needs_tier:
                    await _send(_err_result(
                        "user-level lookup unavailable; tier gate cannot be "
                        "evaluated for this preset",
                        code=ErrorCode.LLM_AUTH_LOOKUP_FAILED,
                    ))
                    return

    try:
        if frame.kind == "embed":
            text = frame.text or []
            vectors = await state.llm_service.embed(  # type: ignore[attr-defined]
                text,
                preset=preset_name,
                user_id=frame.user_id,
                user_level=user_level,
            )
            await _send(
                LlmResultFrame(
                    agent_id="router",
                    trace_id=frame.trace_id,
                    span_id=frame.span_id,
                    ref_correlation_id=correlation,
                    vectors=vectors,
                )
            )
            return

        if frame.kind == "count_tokens":
            messages = [
                Message(
                    role=m["role"],
                    content=m["content"],
                    name=m.get("name"),
                    tool_call_id=m.get("tool_call_id"),
                )
                for m in frame.messages
            ]
            total = await state.llm_service.count_tokens(  # type: ignore[attr-defined]
                messages,
                preset=preset_name,
                user_level=user_level,
            )
            await _send(
                LlmResultFrame(
                    agent_id="router",
                    trace_id=frame.trace_id,
                    span_id=frame.span_id,
                    ref_correlation_id=correlation,
                    total_tokens=total,
                )
            )
            return

        # Default: generate
        messages = [
            Message(
                role=m["role"],
                content=m["content"],
                name=m.get("name"),
                tool_call_id=m.get("tool_call_id"),
            )
            for m in frame.messages
        ]
        tools = (
            [
                ToolSpec(
                    name=t["name"],
                    description=t.get("description", ""),
                    parameters=t.get("parameters") or t.get("input_schema") or {},
                )
                for t in frame.tools
            ]
            if frame.tools
            else None
        )

        if not frame.stream:
            resp = await state.llm_service.generate(  # type: ignore[attr-defined]
                messages,
                preset=preset_name,
                tools=tools,
                tool_choice=frame.tool_choice,
                temperature=frame.temperature,
                max_tokens=frame.max_tokens,
                stream=False,
                provider_options=frame.provider_options,
                user_id=frame.user_id,
                user_level=user_level,
                task_id=frame.task_id,
            )
            await _send(
                LlmResultFrame(
                    agent_id="router",
                    trace_id=frame.trace_id,
                    span_id=frame.span_id,
                    ref_correlation_id=correlation,
                    text=resp.text,
                    tool_calls=_serialize_tool_calls(resp.tool_calls),
                    finish_reason=resp.finish_reason,
                    usage=_serialize_usage(resp.usage),
                    thought_summary=resp.thought_summary,
                    thought_signature=resp.thought_signature,
                    reasoning_blocks=resp.reasoning_blocks,
                )
            )
            return

        # Streaming
        iterator = await state.llm_service.generate(  # type: ignore[attr-defined]
            messages,
            preset=preset_name,
            tools=tools,
            tool_choice=frame.tool_choice,
            temperature=frame.temperature,
            max_tokens=frame.max_tokens,
            stream=True,
            provider_options=frame.provider_options,
            user_id=frame.user_id,
            user_level=user_level,
            task_id=frame.task_id,
        )

        # Aggregators below mirror EVERY field on TokenUsage so the
        # final LlmResultFrame.usage and the post-stream `_record`
        # call land complete data — not just the input/output/
        # thoughts subset (review item gemini-readiness #1). Without
        # cache_read / cache_write / cost aggregation, billing and
        # quota telemetry silently dropped those signals on every
        # streaming call (which is the dominant call shape for
        # chat-style agents). Anthropic emits cumulative usage in
        # message_delta — `max()` absorbs that without re-summing
        # partials. cost_microusd is a derived field some adapters
        # populate per-delta; max() is the right operator there too.
        final_finish = "stop"
        agg_in = agg_out = agg_thoughts = 0
        agg_cache_read = agg_cache_write = agg_cost = 0
        agg_reasoning: list[dict[str, Any]] = []
        async for delta in iterator:  # type: ignore[union-attr]
            # Meta deltas are status hints (e.g. "retry pending"
            # during streaming setup-retry backoff). Mutex with the
            # content fields per LlmDeltaFrame's validator — emit
            # alone, never alongside text / tool_call / etc.
            if delta.meta is not None:
                await _send(
                    LlmDeltaFrame(
                        agent_id="router",
                        trace_id=frame.trace_id,
                        span_id=frame.span_id,
                        ref_correlation_id=correlation,
                        meta=delta.meta,
                    )
                )
                continue
            await _send(
                LlmDeltaFrame(
                    agent_id="router",
                    trace_id=frame.trace_id,
                    span_id=frame.span_id,
                    ref_correlation_id=correlation,
                    text=delta.text,
                    tool_call=(
                        _serialize_tool_calls([delta.tool_call])[0]
                        if delta.tool_call
                        else None
                    ),
                    finish_reason=delta.finish_reason,
                    usage=_serialize_usage(delta.usage) if delta.usage else None,
                    thought=delta.thought,
                    thought_signature=delta.thought_signature,
                    reasoning_block=delta.reasoning_block,
                )
            )
            if delta.finish_reason:
                final_finish = delta.finish_reason
            if delta.usage:
                # Anthropic's `message_delta` usage is cumulative; max()
                # absorbs that without re-accumulating partials.
                agg_in = max(agg_in, delta.usage.input_tokens)
                agg_out = max(agg_out, delta.usage.output_tokens)
                agg_thoughts = max(agg_thoughts, delta.usage.thoughts_tokens)
                agg_cache_read = max(
                    agg_cache_read, delta.usage.cache_read_tokens
                )
                agg_cache_write = max(
                    agg_cache_write, delta.usage.cache_write_tokens
                )
                agg_cost = max(agg_cost, delta.usage.cost_microusd)
            if delta.reasoning_block:
                agg_reasoning.append(delta.reasoning_block)

        # Build a single TokenUsage from the aggregators and route it
        # through _serialize_usage so the wire shape exactly matches
        # the unary path (review item gemini-readiness #1). Hand-
        # building the dict here was how cache_read / cache_write /
        # cost slipped past for so long.
        from bp_router.llm.service import TokenUsage  # noqa: PLC0415

        final_usage = TokenUsage(
            input_tokens=agg_in,
            output_tokens=agg_out,
            thoughts_tokens=agg_thoughts,
            cache_read_tokens=agg_cache_read,
            cache_write_tokens=agg_cache_write,
            cost_microusd=agg_cost,
        )
        await _send(
            LlmResultFrame(
                agent_id="router",
                trace_id=frame.trace_id,
                span_id=frame.span_id,
                ref_correlation_id=correlation,
                finish_reason=final_finish,
                usage=_serialize_usage(final_usage),
                reasoning_blocks=agg_reasoning,
            )
        )
        # Land the same Prometheus counters the unary path lands
        # (review item gemini-readiness #1). Best-effort; the helper
        # internally swallows lookup / build failures so a telemetry
        # blip never disrupts agent-visible behaviour.
        state.llm_service.record_streaming_outcome(  # type: ignore[attr-defined]
            preset_name=preset_name,
            usage=final_usage,
            finish_reason=final_finish,
            user_id=frame.user_id,
            task_id=frame.task_id,
        )
    except asyncio.CancelledError:
        # Disconnect or supersede; don't send a result frame, the socket is gone.
        raise
    except PresetUnknownError as exc:
        logger.info(
            "llm_preset_unknown",
            extra={
                "event": "llm_preset_unknown",
                "bp.agent_id": entry.agent_id,
                "bp.preset": str(exc),
            },
        )
        try:
            await entry.outbox.put(
                _err_result(f"unknown preset: {exc}", code=ErrorCode.LLM_PRESET_UNKNOWN)
            )
        except Exception:  # noqa: BLE001
            pass
    except PresetNotAllowedError as exc:
        logger.info(
            "llm_preset_not_allowed",
            extra={
                "event": "llm_preset_not_allowed",
                "bp.agent_id": entry.agent_id,
                "bp.user_level": exc.user_level,
                "bp.preset": exc.preset_name,
                "bp.required_level": exc.required,
            },
        )
        try:
            await entry.outbox.put(
                _err_result(str(exc), code=ErrorCode.LLM_PRESET_NOT_ALLOWED)
            )
        except Exception:  # noqa: BLE001
            pass
    except StreamInterrupted as exc:
        # Mid-stream connection drop after deltas had been delivered.
        # Agent already has partial output, so this is NOT retriable.
        # Surface as the typed `stream_interrupted` code so SDK
        # clients distinguish it from "request never started" failures.
        logger.warning(
            "llm_stream_interrupted",
            extra={
                "event": "llm_stream_interrupted",
                "bp.agent_id": entry.agent_id,
                "after_n_deltas": exc.after_n_deltas,
                "upstream_class": exc.upstream_class,
            },
        )
        try:
            await entry.outbox.put(_err_result(
                exc.message,
                code=ErrorCode.LLM_STREAM_INTERRUPTED,
                upstream_class=exc.upstream_class or None,
            ))
        except Exception:  # noqa: BLE001
            pass
    except LlmUpstreamError as exc:
        # Classified provider failure on chain exhaustion. Emit the
        # typed code (and `retry_after_seconds` hint when present)
        # rather than the previous generic `internal_error`.
        logger.warning(
            "llm_upstream_error",
            extra={
                "event": "llm_upstream_error",
                "bp.agent_id": entry.agent_id,
                "code": exc.code,
                "upstream_class": exc.upstream_class,
                "retry_after_seconds": exc.retry_after_seconds,
            },
        )
        try:
            await entry.outbox.put(_err_result(
                exc.message,
                code=exc.code,
                retry_after_seconds=exc.retry_after_seconds,
                upstream_class=exc.upstream_class or None,
            ))
        except Exception:  # noqa: BLE001
            pass
    except Exception:  # noqa: BLE001
        # Catch-all for unclassified failures (programming errors,
        # provider SDK bugs, etc.). The `LlmUpstreamError` branch
        # above is the *expected* provider-failure path; reaching
        # here means something went wrong inside the router. Emit a
        # FIXED message — never `str(exc)` — because the result
        # frame flows back to the calling agent (in production: to
        # user-controlled code via `ctx.llm.generate(...)`), and
        # exception strings often leak host names, file paths, env
        # variable hints, internal SQL fragments, etc. The full
        # traceback stays in `logger.exception` for ops investigation
        # (review item M-2).
        logger.exception(
            "llm_call_failed",
            extra={
                "event": "llm_call_failed",
                "bp.agent_id": entry.agent_id,
            },
        )
        try:
            await entry.outbox.put(_err_result("internal_error"))
        except Exception:  # noqa: BLE001
            pass
