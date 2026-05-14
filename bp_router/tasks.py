"""bp_router.tasks — Task lifecycle helpers and background loops.

High-level operations on tasks:
- admit_task    — validate + ACL + create row + dispatch
- complete_task — persist Result + propagate to parent
- cancel_task   — recursive cancellation
- fail_task     — terminal-FAILED transition + result fan-out
- timeout_sweep_loop / file_gc_loop — background maintenance
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Optional

from bp_protocol.frames import (
    CancelFrame,
    NewTaskFrame,
    ResultFrame,
)
from bp_protocol.types import TaskState, TaskStatus
from bp_router.acl import is_allowed_for
from bp_router.db import queries
from bp_router.delivery import AgentNotConnected, deliver_frame
from bp_router.observability import metrics
from bp_router.state import IllegalTransition, TaskNotFound, task_transition

if TYPE_CHECKING:
    from bp_router.app import AppState

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _notify_task_terminal(state: "AppState", task_id: str) -> None:
    """Wake any caller awaiting this task's terminal-state event AND
    evict the parent-agent cache entry for this task.

    Called by `complete_task`, `cancel_task`, and `fail_task` AFTER
    their transaction commits, so a concurrent reader who wakes via
    the event sees the terminal row when it queries. Same-worker
    only — a multi-worker deployment whose terminal transition
    happens on a DIFFERENT worker won't fire the listener's local
    event; consumers (`POST /v1/admin/tasks/test`) compensate with
    a coarse fallback poll (review item H-2).

    Also evicts the `parent_agent_cache` entry for this task — a
    terminal task will never emit another Progress frame, so the
    cached fan-out target is dead weight (review item M-3).

    No-op when no listener / cache entry is registered for `task_id`.
    Safe to call unconditionally on every terminal transition.
    """
    events = getattr(state, "task_terminal_events", None)
    if events is not None:
        event = events.pop(task_id, None)
        if event is not None:
            event.set()
    cache = getattr(state, "parent_agent_cache", None)
    if cache is not None:
        cache.pop(task_id, None)


def _cache_parent_agent(
    state: "AppState", task_id: str, parent_agent_id: Optional[str]
) -> None:
    """Record the agent that owns this task's parent so a Progress
    frame from this task can be fanned out without a DB round-trip
    (review item M-3). Pass `None` for root tasks — that's a valid
    cached value meaning "no fan-out target," distinguishable from
    "not in cache."
    """
    cache = getattr(state, "parent_agent_cache", None)
    if cache is None:
        return
    cache[task_id] = parent_agent_id


# ---------------------------------------------------------------------------
# Errors surfaced to dispatch
# ---------------------------------------------------------------------------


class AdmitError(Exception):
    """Wraps an ACL/quota/validation refusal at admission time."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        retry_after_s: Optional[float] = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        # Populated by `quota_exceeded` so the admin API can emit a
        # `Retry-After` header. None for every other error code.
        self.retry_after_s = retry_after_s


# ---------------------------------------------------------------------------
# Admission (NewTask → tasks row → dispatch)
# ---------------------------------------------------------------------------


async def admit_task(
    state: "AppState",
    frame: NewTaskFrame,
    *,
    caller_agent_id: str,
) -> str:
    """Validate, ACL-check, persist, and dispatch a new task.

    Returns the assigned task_id. For idempotent retries (matching
    `idempotency_key`), the existing task_id is returned and no new
    work is scheduled.
    """
    pool = state.db_pool  # type: ignore[attr-defined]

    # 1. Idempotency lookup.
    if frame.idempotency_key:
        async with pool.acquire() as conn:
            existing = await queries.Scope.user(
                conn, frame.user_id
            ).find_idempotent(frame.idempotency_key)
        if existing is not None:
            return existing.task_id

    # 2. Look up caller and callee agent rows.
    async with pool.acquire() as conn:
        caller_row = await queries.get_agent(conn, caller_agent_id)
        callee_row = await queries.get_agent(conn, frame.destination_agent_id)
    if caller_row is None:
        raise AdmitError("agent_not_found", f"caller '{caller_agent_id}' unknown")
    if callee_row is None:
        raise AdmitError(
            "agent_not_found",
            f"destination '{frame.destination_agent_id}' unknown",
        )
    if callee_row.status != "active":
        raise AdmitError(
            "agent_not_found",
            f"destination '{frame.destination_agent_id}' not active",
        )

    # 3a. Payload schema validation.  Skip when the destination
    #     declared no `accepts_schema`; otherwise validate the payload
    #     before any task row is created.
    accepts_schema = (callee_row.agent_info or {}).get("accepts_schema")
    if accepts_schema:
        try:
            import jsonschema  # noqa: PLC0415

            jsonschema.validate(instance=frame.payload, schema=accepts_schema)
        except jsonschema.ValidationError as exc:
            raise AdmitError(
                "schema_mismatch",
                f"payload does not match destination's accepts_schema: {exc.message}",
            ) from exc
        except jsonschema.SchemaError as exc:
            # The destination's schema itself is malformed — that's a
            # router/admin-time bug, not a caller error. Surface it as
            # internal_error.
            raise AdmitError(
                "internal_error",
                f"destination's accepts_schema is invalid: {exc.message}",
            ) from exc

    # 3. ACL permission check.
    level = await _session_level(state, frame.user_id)
    if level is None:
        raise AdmitError(
            "user_unknown",
            f"user '{frame.user_id}' is unknown or suspended",
        )

    # 3b. Session-pair consistency. Two checks in one query:
    #     (a) the (user_id, session_id) pair points at a real row, so
    #         an agent can't tag a task as user A but route it through
    #         user B's session;
    #     (b) the session is still open. Closed sessions stop accepting
    #         new tasks; agents that see `session_closed` should drop
    #         their state and let the BFF open a fresh session.
    pool = state.db_pool  # type: ignore[attr-defined]
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT closed_at FROM sessions "
            "WHERE session_id = $1 AND user_id = $2",
            frame.session_id,
            frame.user_id,
        )
    if row is None:
        raise AdmitError(
            "session_unknown",
            f"session '{frame.session_id}' not found "
            f"or does not belong to user '{frame.user_id}'",
        )
    if row["closed_at"] is not None:
        raise AdmitError(
            "session_closed",
            f"session '{frame.session_id}' is closed; open a new session",
        )

    decision = is_allowed_for(
        state.rules.rules,  # type: ignore[attr-defined]
        caller_id=caller_row.agent_id,
        caller_groups=caller_row.groups,
        caller_capabilities=caller_row.capabilities,
        callee_id=callee_row.agent_id,
        callee_groups=callee_row.groups,
        callee_capabilities=callee_row.capabilities,
        user_level=level,
    )
    if not decision.allow:
        raise AdmitError(
            "acl_denied",
            f"caller '{caller_agent_id}' may not invoke "
            f"'{frame.destination_agent_id}' (rule={decision.rule_name})",
        )

    # 3c. Per-user admit-rate token bucket (WS-H3).
    #
    # See `docs/design/quota-enforcement.md` §7 for the design. Bucket
    # is per-`(user_id, level)` so two users at the same tier don't
    # share a bucket. `None` rate = no cap (admin / service defaults);
    # short-circuit before touching the bucket helper so the no-cap
    # path doesn't pay for a Redis round-trip.
    rate = state.settings.quota_admit_rate_per_s.get(level)  # type: ignore[attr-defined]
    burst = state.settings.quota_admit_burst.get(level)  # type: ignore[attr-defined]
    if rate is not None and burst is not None:
        bucket = state.admit_quota  # type: ignore[attr-defined]
        d = await bucket.try_consume(
            f"{frame.user_id}:{level}",
            rate_per_s=rate,
            burst=burst,
        )
        if not d.allowed:
            metrics.quota_exceeded_total.labels(
                counter="admit_rate", level=level
            ).inc()
            raise AdmitError(
                "quota_exceeded",
                f"per-user admit rate exceeded "
                f"(level={level}, retry after {d.retry_after_s:.2f}s)",
                retry_after_s=d.retry_after_s,
            )

    # 3d. Spawn-depth cap (review item WS-H2). Without this, agent
    # A → B → A → ... is unbounded and a runaway recursion bug or
    # adversarial topology would exhaust the DB connection pool,
    # the per-socket WS outbox, and the `tasks` row count.
    # `count_task_chain_depth` walks the parent chain via the same
    # recursive-CTE pattern (user-scoped + depth-bounded) used in
    # `list_descendants` / `task_has_ancestor_with_agent`. Cap is
    # configurable via `Settings.spawn_max_depth` (default 16);
    # the new task would be at depth `parent_depth + 1`.
    if frame.parent_task_id is not None:
        max_depth = state.settings.spawn_max_depth  # type: ignore[attr-defined]
        async with pool.acquire() as conn:
            parent_depth = await queries.count_task_chain_depth(
                conn,
                task_id=frame.parent_task_id,
                user_id=frame.user_id,
            )
        if parent_depth >= max_depth:
            raise AdmitError(
                "spawn_depth_exceeded",
                f"spawn would exceed max depth "
                f"({parent_depth + 1} > {max_depth}); "
                "agents may have entered a recursion cycle",
            )

    # 4. Persist task row + initial event.
    deadline = frame.deadline or (
        _now()
        + timedelta(seconds=state.settings.default_task_deadline_s)  # type: ignore[attr-defined]
    )
    async with pool.acquire() as conn:
        async with conn.transaction():
            # Re-check session validity INSIDE the transaction with
            # `FOR UPDATE` to close the TOCTOU window (review item
            # review4-M4). The pre-flight check at step 3b is fast
            # and preserves error-precedence ordering, but it runs
            # on a separate connection — between that read and this
            # insert, a concurrent `DELETE /v1/sessions/{id}` could
            # have closed the session. The FK on `tasks.session_id`
            # only checks row existence, NOT `closed_at IS NULL`, so
            # without this re-check a task could land in a closed
            # session and persist there until it terminates. The
            # `FOR UPDATE` row lock serialises admit-vs-close on
            # the same session_id; concurrent admits on different
            # sessions don't contend.
            sess_row = await conn.fetchrow(
                "SELECT closed_at FROM sessions "
                "WHERE session_id = $1 AND user_id = $2 "
                "FOR UPDATE",
                frame.session_id,
                frame.user_id,
            )
            if sess_row is None:
                raise AdmitError(
                    "session_unknown",
                    f"session '{frame.session_id}' not found "
                    f"or does not belong to user '{frame.user_id}'",
                )
            if sess_row["closed_at"] is not None:
                raise AdmitError(
                    "session_closed",
                    f"session '{frame.session_id}' was closed "
                    "between pre-flight and admit; open a new session",
                )

            try:
                task_row = await queries.Scope.user(
                    conn, frame.user_id
                ).create_task(
                    session_id=frame.session_id,
                    agent_id=frame.destination_agent_id,
                    parent_task_id=frame.parent_task_id,
                    priority=frame.priority,
                    deadline=deadline,
                    idempotency_key=frame.idempotency_key,
                    input=frame.payload,
                )
            except queries.CrossUserTaskAccess as exc:
                # `parent_task_id` either doesn't exist or belongs to
                # a different user (review item C1). Either way it's a
                # caller-supplied bad reference; refuse the admit with
                # the same `AdmitError` shape as other validation
                # failures rather than letting an asyncpg ForeignKey
                # violation bubble up.
                raise AdmitError(
                    "invalid_parent_task",
                    f"parent_task_id {exc.task_id!r} not found in caller's tree",
                ) from exc
            await queries.Scope.user(conn, frame.user_id).insert_task_event(
                task_id=task_row.task_id,
                kind="admitted",
                actor_agent_id=caller_agent_id,
                payload={"caller": caller_agent_id},
            )

    # Populate the parent-agent cache so subsequent ProgressFrames
    # from this task fan-out without a per-frame DB JOIN
    # (review item M-3). For root tasks (no parent) we still cache
    # `None` — the absence of a fan-out target is a stable fact for
    # the task's lifetime, so caching it short-circuits the SQL on
    # the next Progress frame too.
    _cache_parent_agent(
        state,
        task_row.task_id,
        caller_agent_id if frame.parent_task_id is not None else None,
    )

    # 5. Dispatch the NewTask frame to the destination's socket.
    delivery_frame = NewTaskFrame(
        agent_id="router",
        trace_id=frame.trace_id,
        span_id=frame.span_id,
        task_id=task_row.task_id,
        parent_task_id=task_row.parent_task_id,
        destination_agent_id=frame.destination_agent_id,
        user_id=frame.user_id,
        user_level=level,
        session_id=frame.session_id,
        priority=frame.priority,
        deadline=task_row.deadline,
        payload=frame.payload,
    )

    try:
        ack = await deliver_frame(
            state,
            frame.destination_agent_id,
            delivery_frame,
            await_ack=True,
            timeout_s=state.settings.pending_ack_timeout_s,  # type: ignore[attr-defined]
        )
    except AgentNotConnected:
        await fail_task(
            state,
            task_row.task_id,
            user_id=frame.user_id,
            status_code=503,
            reason="agent_disconnected",
            error={"code": "agent_disconnected"},
        )
        raise AdmitError("agent_disconnected", "destination agent has no live socket")
    except TimeoutError:
        await fail_task(
            state,
            task_row.task_id,
            user_id=frame.user_id,
            status_code=504,
            reason="ack_timeout",
            error={"code": "ack_timeout"},
        )
        raise AdmitError("ack_timeout", "destination agent did not ack in time")

    if ack is not None and not ack.accepted:
        await fail_task(
            state,
            task_row.task_id,
            user_id=frame.user_id,
            status_code=400,
            reason=ack.reason or "rejected",
            error={"code": "rejected", "reason": ack.reason},
        )
        raise AdmitError("rejected", ack.reason or "destination rejected the task")

    # 6. Transition QUEUED → RUNNING (the agent has accepted).
    async with pool.acquire() as conn:
        async with conn.transaction():
            try:
                await task_transition(
                    conn,
                    task_row.task_id,
                    TaskState.RUNNING,
                    reason="agent_accepted",
                    actor_agent_id=frame.destination_agent_id,
                )
            except (IllegalTransition, TaskNotFound):
                # Result may already have arrived for very fast handlers;
                # tolerate.
                pass

    return task_row.task_id


# ---------------------------------------------------------------------------
# Completion / fan-out
# ---------------------------------------------------------------------------


async def complete_task(
    state: "AppState",
    frame: ResultFrame,
    *,
    reporting_agent_id: str,
) -> None:
    """Persist a Result and forward it to the parent agent."""
    pool = state.db_pool  # type: ignore[attr-defined]
    async with pool.acquire() as conn:
        # Look up task to find user_id + parent.
        row = await conn.fetchrow(
            "SELECT user_id, parent_task_id, agent_id FROM tasks WHERE task_id = $1",
            frame.task_id,
        )
        if row is None:
            logger.warning(
                "result_for_unknown_task",
                extra={"event": "result_for_unknown_task", "bp.task_id": frame.task_id},
            )
            return
        parent_task_id = row["parent_task_id"]
        owning_agent_id = row["agent_id"]

        if reporting_agent_id != owning_agent_id:
            logger.warning(
                "result_from_wrong_agent",
                extra={
                    "event": "result_from_wrong_agent",
                    "bp.task_id": frame.task_id,
                    "expected": owning_agent_id,
                    "actual": reporting_agent_id,
                },
            )
            return

        new_state = _state_from_status(frame.status)
        async with conn.transaction():
            try:
                await task_transition(
                    conn,
                    frame.task_id,
                    new_state,
                    reason=f"result_{frame.status.value}",
                    actor_agent_id=reporting_agent_id,
                    status_code=frame.status_code,
                    output=(frame.output.model_dump() if frame.output else None),
                    error=frame.error,
                )
            except IllegalTransition:
                # Already terminal — drop the duplicate Result.
                logger.info(
                    "duplicate_result_dropped",
                    extra={
                        "event": "duplicate_result_dropped",
                        "bp.task_id": frame.task_id,
                    },
                )
                return

    # Wake any in-process listener waiting for this task's terminal
    # state (e.g. `POST /v1/admin/tasks/test`). Outside the connection
    # so the listener observes a committed row when it queries
    # (review item H-2).
    _notify_task_terminal(state, frame.task_id)

    # Fan out to parent agent (if any).
    if parent_task_id:
        async with pool.acquire() as conn:
            parent_row = await conn.fetchrow(
                "SELECT agent_id FROM tasks WHERE task_id = $1",
                parent_task_id,
            )
        if parent_row is not None:
            try:
                await deliver_frame(
                    state,
                    parent_row["agent_id"],
                    ResultFrame(
                        agent_id="router",
                        trace_id=frame.trace_id,
                        span_id=frame.span_id,
                        task_id=frame.task_id,
                        parent_task_id=parent_task_id,
                        status=frame.status,
                        status_code=frame.status_code,
                        output=frame.output,
                        error=frame.error,
                    ),
                    await_ack=False,
                )
            except AgentNotConnected:
                logger.info(
                    "parent_offline_result_dropped",
                    extra={
                        "event": "parent_offline_result_dropped",
                        "bp.task_id": frame.task_id,
                    },
                )


def _state_from_status(status: TaskStatus) -> TaskState:
    return {
        TaskStatus.SUCCEEDED: TaskState.SUCCEEDED,
        TaskStatus.FAILED: TaskState.FAILED,
        TaskStatus.CANCELLED: TaskState.CANCELLED,
        TaskStatus.TIMED_OUT: TaskState.TIMED_OUT,
    }[status]


# ---------------------------------------------------------------------------
# Cancellation (recursive)
# ---------------------------------------------------------------------------


async def cancel_task(
    state: "AppState",
    task_id: str,
    *,
    user_id: str,
    reason: str = "user_aborted",
    initiator: str = "user",
) -> int:
    """Cancel a task and all of its descendants.

    For each task in the cancelled set, this function:
      1. Atomically transitions to CANCELLED via `task_transition`.
         A row that's already terminal raises `IllegalTransition`,
         which we treat as "lost the race to a legitimate Result"
         and skip — the legitimate `complete_task` is fanning that
         Result out to the parent, so we mustn't double-emit.
      2. On a winning transition: emits a synthetic
         Result(CANCELLED) to the parent agent so the parent's
         `peers.spawn(...)` future resolves immediately. Without
         this, the parent's await would either hang until
         `correlation_timeout` (the agent's natural Result lands
         AFTER cancel and gets dropped by `complete_task` on
         `IllegalTransition`) or — if the agent never emits one —
         hang indefinitely (review item WS-H5).
      3. Sends a CancelFrame to the OWNING agent so it can stop
         doing the work.

    The "only emit Result on transition success" guarantee gives
    the protocol's "exactly one terminal frame per task" promise:
      - cancel won the race → cancel_task emits CANCELLED;
        agent's late Result is dropped by `complete_task`.
      - agent's Result won the race → `complete_task` emits
        SUCCEEDED/FAILED; cancel_task's transition raises
        IllegalTransition and skips the synthetic emit.
    """
    pool = state.db_pool  # type: ignore[attr-defined]
    cancelled = 0

    # Hold ONE connection across the entire DB sweep (review item M-4).
    # Previously this loop did `pool.acquire()` 2-3× per descendant
    # (transition + owner lookup + optional parent-owner lookup), which
    # under a deep cancel tree monopolised the default 10-conn pool
    # against legitimate user traffic. We collect everything needed for
    # frame delivery FIRST, then release the connection BEFORE
    # `deliver_frame` — those WS sends await Acks and must NOT hold a
    # DB connection across the wait.
    fanout_plan: list[dict[str, Any]] = []
    async with pool.acquire() as conn:
        scope = queries.Scope.user(conn, user_id)
        descendants = await scope.list_descendants(task_id)
        targets = [task_id, *(d.task_id for d in descendants)]

        for tid in targets:
            async with conn.transaction():
                try:
                    await task_transition(
                        conn,
                        tid,
                        TaskState.CANCELLED,
                        reason=reason,
                        actor_agent_id=initiator,
                    )
                    cancelled += 1
                except IllegalTransition:
                    continue
                except TaskNotFound:
                    continue

            owner = await conn.fetchrow(
                "SELECT agent_id, parent_task_id FROM tasks WHERE task_id = $1",
                tid,
            )
            # Wake any listener (review item H-2). Per-tid because a
            # cancel sweep can resolve N tasks at once.
            _notify_task_terminal(state, tid)
            if owner is None:
                continue

            parent_owner_agent_id: Optional[str] = None
            if owner["parent_task_id"] is not None:
                parent_owner_row = await conn.fetchrow(
                    "SELECT agent_id FROM tasks WHERE task_id = $1",
                    owner["parent_task_id"],
                )
                if parent_owner_row is not None:
                    parent_owner_agent_id = parent_owner_row["agent_id"]
            fanout_plan.append({
                "tid": tid,
                "owner_agent_id": owner["agent_id"],
                "parent_task_id": owner["parent_task_id"],
                "parent_owner_agent_id": parent_owner_agent_id,
            })

    # Connection released. Frame delivery below — these calls await
    # Acks and would block the pool if held.
    for plan in fanout_plan:
        tid = plan["tid"]
        # Fan a synthetic Result(CANCELLED) to the PARENT agent (if
        # any). Only reached when `task_transition` succeeded above
        # — `IllegalTransition` / `TaskNotFound` `continue`s before
        # appending to `fanout_plan`, so a legitimate `complete_task`
        # Result that won the race is never accompanied by our
        # synthetic CANCELLED. Review item WS-H5.
        if plan["parent_owner_agent_id"] is not None:
            try:
                await deliver_frame(
                    state,
                    plan["parent_owner_agent_id"],
                    ResultFrame(
                        agent_id="router",
                        trace_id="0" * 32,
                        span_id="0" * 16,
                        task_id=tid,
                        parent_task_id=plan["parent_task_id"],
                        status=TaskStatus.CANCELLED,
                        status_code=499,
                        error={
                            "code": "cancelled",
                            "message": reason,
                        },
                    ),
                    await_ack=False,
                )
            except AgentNotConnected:
                # Parent isn't connected; the recv-loop replay
                # on reconnect will pick up the terminal Result
                # via `tasks.state = CANCELLED` if needed.
                logger.info(
                    "parent_offline_cancel_result_dropped",
                    extra={
                        "event": "parent_offline_cancel_result_dropped",
                        "bp.task_id": tid,
                    },
                )

        try:
            await deliver_frame(
                state,
                plan["owner_agent_id"],
                CancelFrame(
                    agent_id="router",
                    trace_id="0" * 32,
                    span_id="0" * 16,
                    task_id=tid,
                    reason=reason,
                ),
                await_ack=False,
            )
        except AgentNotConnected:
            pass

    return cancelled


# ---------------------------------------------------------------------------
# Failure helper
# ---------------------------------------------------------------------------


async def fail_task(
    state: "AppState",
    task_id: str,
    *,
    user_id: Optional[str] = None,
    status_code: int,
    reason: str,
    error: Optional[dict[str, Any]] = None,
    actor_agent_id: Optional[str] = None,
    conn: Optional[Any] = None,
) -> None:
    """Transition a task to FAILED and propagate a Result to the parent.

    `conn` is an optional caller-held DB connection. When provided,
    `fail_task` reuses it for both the transition transaction AND
    the parent-owner lookup instead of acquiring two new
    connections from the pool. Used by `fail_inflight_for_agent`
    to fail an arbitrary number of an agent's tasks without
    monopolising the pool (review item M-4)."""
    pool = state.db_pool  # type: ignore[attr-defined]

    async def _do_db_work(c: Any) -> Optional[dict]:
        nonlocal user_id
        if user_id is None:
            row = await c.fetchrow(
                "SELECT user_id FROM tasks WHERE task_id = $1",
                task_id,
            )
            if row is None:
                return None
            user_id = row["user_id"]

        async with c.transaction():
            # Read the parent task_id WITHIN the transaction. The
            # column is immutable, but reading on the same connection
            # outside the transaction would put a follow-up read in
            # autocommit mode — a future maintainer adding a write
            # there would silently bypass atomicity. Keeping it inside
            # the transaction makes the boundary explicit.
            parent_row = await c.fetchrow(
                "SELECT parent_task_id FROM tasks WHERE task_id = $1",
                task_id,
            )
            if parent_row is None:
                return None
            try:
                await task_transition(
                    c,
                    task_id,
                    TaskState.FAILED,
                    reason=reason,
                    actor_agent_id=actor_agent_id,
                    status_code=status_code,
                    error=error or {"code": reason},
                )
            except IllegalTransition:
                return None
            except TaskNotFound:
                return None
        return dict(parent_row)

    if conn is not None:
        parent_row_data = await _do_db_work(conn)
    else:
        async with pool.acquire() as c:
            parent_row_data = await _do_db_work(c)

    if parent_row_data is None:
        return

    # Wake any in-process listener (review item H-2). Outside the
    # connection so the listener observes a committed row.
    _notify_task_terminal(state, task_id)

    if parent_row_data["parent_task_id"] is None:
        return

    if conn is not None:
        parent_owner = await conn.fetchrow(
            "SELECT agent_id FROM tasks WHERE task_id = $1",
            parent_row_data["parent_task_id"],
        )
    else:
        async with pool.acquire() as c:
            parent_owner = await c.fetchrow(
                "SELECT agent_id FROM tasks WHERE task_id = $1",
                parent_row_data["parent_task_id"],
            )
    if parent_owner is None:
        return
    try:
        await deliver_frame(
            state,
            parent_owner["agent_id"],
            ResultFrame(
                agent_id="router",
                trace_id="0" * 32,
                span_id="0" * 16,
                task_id=task_id,
                parent_task_id=parent_row_data["parent_task_id"],
                status=TaskStatus.FAILED,
                status_code=status_code,
                error=error or {"code": reason},
            ),
            await_ack=False,
        )
    except AgentNotConnected:
        pass


# ---------------------------------------------------------------------------
# Disconnect cleanup
# ---------------------------------------------------------------------------


async def fail_inflight_for_agent(
    state: "AppState", agent_id: str, *, reason: str = "agent_disconnected"
) -> int:
    """Fail every non-terminal task currently assigned to `agent_id`.

    Called from ws_hub._on_disconnect when the resume window does not
    apply.

    Holds ONE connection across the entire fail-loop (review item M-4).
    Each `fail_task` call would otherwise acquire 2 fresh connections;
    for an agent with N in-flight tasks, that's 2N + 1 acquires —
    enough to monopolise the default 10-conn pool when an agent with
    a long task list disconnects.
    """
    pool = state.db_pool  # type: ignore[attr-defined]
    failed = 0
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT task_id FROM tasks
            WHERE agent_id = $1
              AND state IN ('QUEUED','RUNNING','WAITING_CHILDREN')
            """,
            agent_id,
        )
        for r in rows:
            await fail_task(
                state,
                r["task_id"],
                status_code=503,
                reason=reason,
                error={"code": reason, "agent_id": agent_id},
                actor_agent_id="router",
                conn=conn,
            )
            failed += 1
    return failed


# ---------------------------------------------------------------------------
# Background loops
# ---------------------------------------------------------------------------


async def timeout_sweep_loop(
    state: "AppState", *, interval_s: float = 5.0
) -> None:
    while True:
        try:
            await asyncio.sleep(interval_s)
            await _sweep_once(state)
        except asyncio.CancelledError:
            return
        except Exception:  # noqa: BLE001
            logger.exception(
                "timeout_sweep_failed", extra={"event": "timeout_sweep_failed"}
            )


async def _sweep_once(state: "AppState") -> int:
    pool = state.db_pool  # type: ignore[attr-defined]
    timed_out = 0
    # Hold ONE connection across the sweep (review item M-4). Each
    # `fail_task` call would otherwise acquire 2 fresh connections;
    # for a 100-row sweep batch that's 201 acquires per 5-s tick —
    # enough to monopolise the default 10-conn pool against user
    # traffic. Pass the held conn through.
    async with pool.acquire() as conn:
        rows = await queries.find_expired_tasks(conn, now=_now(), limit=100)
        for row in rows:
            await fail_task(
                state,
                row.task_id,
                user_id=row.user_id,
                status_code=504,
                reason="deadline_exceeded",
                error={"code": "deadline_exceeded"},
                conn=conn,
            )
            timed_out += 1
    return timed_out


async def file_gc_loop(state: "AppState", *, interval_s: float = 300.0) -> None:
    while True:
        try:
            await asyncio.sleep(interval_s)
            await _gc_files_once(state)
        except asyncio.CancelledError:
            return
        except Exception:  # noqa: BLE001
            logger.exception(
                "file_gc_failed", extra={"event": "file_gc_failed"}
            )


async def _gc_files_once(state: "AppState") -> int:
    pool = state.db_pool  # type: ignore[attr-defined]
    deleted = 0
    storage_to_delete: list[tuple[str, str]] = []  # (file_id, sha256)

    # Hold ONE connection across the entire DB sweep (review item M-4).
    # The original code did `pool.acquire()` per file in a batch of up
    # to 1000 files — a 300-s sweep cycle could acquire a thousand
    # connections, contending with user traffic for the default
    # 10-conn pool. We collect storage-delete intents first and run
    # them AFTER the DB conn is released, since the storage backend
    # call (S3 PutObject for example) is slow network I/O that must
    # NOT hold a DB connection.
    async with pool.acquire() as conn:
        rows = await queries.find_expired_files(conn, now=_now(), limit=1000)
        for row in rows:
            # Cross-user dedup means user A and user B can each hold a
            # `files` row pointing at the same content-addressed
            # storage object. Delete the expired ROW first; only
            # delete the underlying STORAGE bytes when no other row
            # still references this `sha256`. Without this check, A's
            # expiry would silently 404 B's next download (review
            # item M6).
            async with conn.transaction():
                await queries.delete_file_row(conn, row.file_id)
                other_refs = await queries.count_other_file_refs(
                    conn, sha256=row.sha256, exclude_file_id=row.file_id
                )
            deleted += 1
            if other_refs > 0:
                # Storage bytes are still in use by another user —
                # leave them in place. The DB row is gone so this
                # entry won't be reconsidered on the next pass.
                continue
            storage_to_delete.append((row.file_id, row.sha256))

    # Connection released. Storage deletes happen here — these are
    # network I/O (S3, etc.) and would block the DB pool if held.
    for file_id, sha256 in storage_to_delete:
        try:
            await state.file_store.delete(sha256)  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            # Row is already deleted; storage bytes leak but don't
            # corrupt anything. Operator-actionable via the log line.
            logger.exception(
                "file_delete_failed",
                extra={"event": "file_delete_failed", "file_id": file_id},
            )
    return deleted


# ---------------------------------------------------------------------------
# Lifespan helper
# ---------------------------------------------------------------------------


async def session_gc_loop(
    state: "AppState",
    *,
    interval_s: float = 3_600.0,
    retention_days: int = 30,
) -> None:
    """Drop ephemeral admin-test sessions older than `retention_days`
    that have no remaining tasks. Conservative — never touches user
    sessions or sessions whose tasks are still around."""
    while True:
        try:
            await asyncio.sleep(interval_s)
            await _gc_admin_test_sessions(state, retention_days=retention_days)
        except asyncio.CancelledError:
            return
        except Exception:  # noqa: BLE001
            logger.exception(
                "session_gc_failed", extra={"event": "session_gc_failed"}
            )


async def _gc_admin_test_sessions(
    state: "AppState", *, retention_days: int
) -> int:
    pool = state.db_pool  # type: ignore[attr-defined]
    cutoff = _now() - timedelta(days=retention_days)
    async with pool.acquire() as conn:
        result = await conn.execute(
            """
            DELETE FROM sessions s
            WHERE s.metadata ->> 'kind' = 'admin_test'
              AND s.opened_at < $1
              AND NOT EXISTS (
                  SELECT 1 FROM tasks t WHERE t.session_id = s.session_id
              )
            """,
            cutoff,
        )
    parts = result.split()
    deleted = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
    if deleted:
        logger.info(
            "admin_test_sessions_gc",
            extra={"event": "admin_test_sessions_gc", "deleted": deleted},
        )
    return deleted


async def start_background_loops(state: "AppState") -> list[asyncio.Task]:
    return [
        asyncio.create_task(timeout_sweep_loop(state)),
        asyncio.create_task(file_gc_loop(state)),
        asyncio.create_task(session_gc_loop(state)),
    ]


# ---------------------------------------------------------------------------
# Session / role lookup helper
# ---------------------------------------------------------------------------


async def _session_level(state: "AppState", user_id: str) -> Optional[str]:
    """Return the principal level (admin | service | tierN) for the user,
    or None if the user is missing or suspended. A suspended user
    cannot have new tasks admitted on their behalf, even via an agent
    that's still alive from before the suspension."""
    pool = state.db_pool  # type: ignore[attr-defined]
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT level FROM users WHERE user_id = $1 AND suspended_at IS NULL",
            user_id,
        )
    if row is None:
        return None
    return row["level"]
