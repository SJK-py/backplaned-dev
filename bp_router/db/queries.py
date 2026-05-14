"""bp_router.db.queries — Query helpers with the user_id scoping invariant.

EVERY read of a user-owned table goes through `Scope.user(user_id)`. The
returned wrapper enforces `WHERE user_id = $1` on its method's queries.
CI greps for `SELECT|UPDATE|DELETE` patterns in this module that are not
behind `Scope` to catch invariant violations.

See `docs/security.md` §8 for the data isolation rationale.
"""

from __future__ import annotations

import logging
import secrets
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Optional

from bp_protocol.types import TaskPriority, TaskState
from bp_router.db.models import (
    AgentRow,
    FileRow,
    InvitationRow,
    LlmPresetRow,
    SessionRow,
    TaskEventRow,
    TaskRow,
    UserRow,
)

if TYPE_CHECKING:
    import asyncpg

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _new_id(prefix: str = "") -> str:
    return f"{prefix}{secrets.token_urlsafe(16)}"


# Maximum depth bound on recursive task-tree walks. The CTEs in
# `list_descendants` and `task_has_ancestor_with_agent` use this to
# guarantee termination even if a malformed `parent_task_id` chain
# forms a cycle (which the FK doesn't prevent — it only checks
# existence). 64 is comfortably above any realistic spawn depth and
# bounded enough that a malicious chain can't pin Postgres
# work-mem trying to enumerate the loop. See
# `docs/security.md` §8 / review item DB-M1.
_MAX_TASK_TREE_DEPTH = 64


class CrossUserTaskAccess(Exception):
    """Raised when a user-scoped operation references a task owned by
    a different user.

    The most consequential trigger is `Scope.create_task` receiving
    a `parent_task_id` that exists but belongs to another user — the
    FK on `tasks.parent_task_id` only checks existence, so without
    this guard the row would land with a foreign parent pointer
    (privacy + tree-integrity violation, see review item C1).

    Caller sites translate this to the appropriate user-facing error
    code (`AdmitError("invalid_parent_task", ...)` for `admit_task`,
    HTTP 403 / 404 for admin endpoints).
    """

    def __init__(self, task_id: str, message: str = "") -> None:
        super().__init__(message or f"task {task_id!r} not accessible to current user")
        self.task_id = task_id


# ---------------------------------------------------------------------------
# Scope wrapper — enforces WHERE user_id = $current_user
# ---------------------------------------------------------------------------


class Scope:
    """Data-access wrapper bound to a single user_id.

    Use as `await Scope.user(conn, user_id).get_session(session_id)`. The
    wrapper's queries always include `user_id = $X` in the WHERE clause.
    Callers that must read across users (admin endpoints) use `Scope.admin()`.
    """

    def __init__(self, conn: "asyncpg.Connection", user_id: Optional[str]) -> None:
        self._conn = conn
        self._user_id = user_id

    @classmethod
    def user(cls, conn: "asyncpg.Connection", user_id: str) -> "Scope":
        return cls(conn, user_id)

    @classmethod
    def admin(cls, conn: "asyncpg.Connection") -> "Scope":
        """Cross-user reads. Reserved for endpoints under `admin` role."""
        return cls(conn, None)

    @property
    def is_admin(self) -> bool:
        return self._user_id is None

    @property
    def user_id(self) -> Optional[str]:
        return self._user_id

    def _require_user(self) -> str:
        if self._user_id is None:
            raise RuntimeError("user_id-scoped query attempted in admin scope")
        return self._user_id

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------

    async def open_session(
        self, *, metadata: Optional[dict[str, Any]] = None
    ) -> SessionRow:
        user_id = self._require_user()
        session_id = _new_id("ses_")
        row = await self._conn.fetchrow(
            """
            INSERT INTO sessions (session_id, user_id, opened_at, metadata)
            VALUES ($1, $2, $3, $4)
            RETURNING session_id, user_id, opened_at, closed_at, metadata
            """,
            session_id,
            user_id,
            _now(),
            metadata or {},
        )
        return SessionRow.model_validate(dict(row))

    async def close_session(self, session_id: str) -> None:
        user_id = self._require_user()
        await self._conn.execute(
            """
            UPDATE sessions
            SET closed_at = $3
            WHERE session_id = $1 AND user_id = $2 AND closed_at IS NULL
            """,
            session_id,
            user_id,
            _now(),
        )

    async def get_session(self, session_id: str) -> Optional[SessionRow]:
        user_id = self._require_user()
        row = await self._conn.fetchrow(
            """
            SELECT session_id, user_id, opened_at, closed_at, metadata
            FROM sessions
            WHERE session_id = $1 AND user_id = $2
            """,
            session_id,
            user_id,
        )
        return SessionRow.model_validate(dict(row)) if row else None

    async def list_sessions(self, *, limit: int = 50) -> list[SessionRow]:
        user_id = self._require_user()
        rows = await self._conn.fetch(
            """
            SELECT session_id, user_id, opened_at, closed_at, metadata
            FROM sessions
            WHERE user_id = $1
            ORDER BY opened_at DESC
            LIMIT $2
            """,
            user_id,
            limit,
        )
        return [SessionRow.model_validate(dict(r)) for r in rows]

    # ------------------------------------------------------------------
    # Tasks
    # ------------------------------------------------------------------

    async def create_task(
        self,
        *,
        session_id: str,
        agent_id: str,
        parent_task_id: Optional[str],
        priority: TaskPriority,
        deadline: Optional[datetime],
        idempotency_key: Optional[str],
        input: dict[str, Any],
    ) -> TaskRow:
        user_id = self._require_user()
        task_id = _new_id("tsk_")
        # root_task_id propagates from parent or is set to self for new roots.
        root_task_id = task_id
        if parent_task_id is not None:
            row = await self._conn.fetchrow(
                "SELECT root_task_id FROM tasks WHERE task_id = $1 AND user_id = $2",
                parent_task_id,
                user_id,
            )
            if row is None:
                # Two cases collapse to the same outcome:
                #   1. `parent_task_id` doesn't exist anywhere — the FK
                #      below would reject the INSERT regardless, but we
                #      raise here so the caller sees a typed error rather
                #      than a generic asyncpg ForeignKeyViolation.
                #   2. `parent_task_id` exists but belongs to ANOTHER user
                #      — the FK would happily accept the row, leaving an
                #      orphaned cross-user pointer with `root_task_id`
                #      defaulted to self. Privacy + tree-integrity bug
                #      (review item C1).
                # Both cases are caller errors; refuse the create.
                raise CrossUserTaskAccess(parent_task_id)
            root_task_id = row["root_task_id"]
        now = _now()
        row = await self._conn.fetchrow(
            """
            INSERT INTO tasks (
                task_id, parent_task_id, root_task_id,
                user_id, session_id, agent_id, state,
                idempotency_key, priority, deadline,
                created_at, updated_at, input
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $11, $12)
            RETURNING *
            """,
            task_id,
            parent_task_id,
            root_task_id,
            user_id,
            session_id,
            agent_id,
            TaskState.QUEUED.value,
            idempotency_key,
            priority.value,
            deadline,
            now,
            input,
        )
        return TaskRow.model_validate(dict(row))

    async def get_task(self, task_id: str) -> Optional[TaskRow]:
        user_id = self._require_user()
        row = await self._conn.fetchrow(
            "SELECT * FROM tasks WHERE task_id = $1 AND user_id = $2",
            task_id,
            user_id,
        )
        return TaskRow.model_validate(dict(row)) if row else None

    async def get_task_for_update(self, task_id: str) -> Optional[TaskRow]:
        """SELECT ... FOR UPDATE — used by `task_transition`.

        The caller MUST hold an open transaction on the underlying
        connection. asyncpg's `conn.transaction()` is the standard way.
        """
        user_id = self._require_user()
        row = await self._conn.fetchrow(
            "SELECT * FROM tasks WHERE task_id = $1 AND user_id = $2 FOR UPDATE",
            task_id,
            user_id,
        )
        return TaskRow.model_validate(dict(row)) if row else None

    async def list_session_tasks(
        self, session_id: str, *, limit: int = 100
    ) -> list[TaskRow]:
        user_id = self._require_user()
        rows = await self._conn.fetch(
            """
            SELECT * FROM tasks
            WHERE user_id = $1 AND session_id = $2
            ORDER BY created_at DESC
            LIMIT $3
            """,
            user_id,
            session_id,
            limit,
        )
        return [TaskRow.model_validate(dict(r)) for r in rows]

    async def find_idempotent(self, idempotency_key: str) -> Optional[TaskRow]:
        user_id = self._require_user()
        row = await self._conn.fetchrow(
            """
            SELECT * FROM tasks
            WHERE user_id = $1 AND idempotency_key = $2
            """,
            user_id,
            idempotency_key,
        )
        return TaskRow.model_validate(dict(row)) if row else None

    async def list_descendants(self, task_id: str) -> list[TaskRow]:
        """Recursive CTE on `parent_task_id`. Used by cancel propagation.

        Bounded by `_MAX_TASK_TREE_DEPTH` via a depth counter so a
        malformed `parent_task_id` cycle (FK only checks existence,
        not acyclicity) can't pin Postgres work-mem looping
        indefinitely. Same defensive cap shape as
        `task_has_ancestor_with_agent`.
        """
        user_id = self._require_user()
        rows = await self._conn.fetch(
            """
            WITH RECURSIVE descendants AS (
                SELECT t.task_id, 0 AS _depth
                FROM tasks t
                WHERE t.parent_task_id = $1 AND t.user_id = $2
              UNION ALL
                SELECT t.task_id, d._depth + 1
                FROM tasks t
                JOIN descendants d ON t.parent_task_id = d.task_id
                WHERE t.user_id = $2 AND d._depth < $3
            )
            SELECT t.* FROM tasks t
            JOIN descendants d ON t.task_id = d.task_id
            """,
            task_id,
            user_id,
            _MAX_TASK_TREE_DEPTH,
        )
        return [TaskRow.model_validate(dict(r)) for r in rows]

    async def update_task_state(
        self,
        task_id: str,
        new_state: TaskState,
        *,
        status_code: Optional[int] = None,
        output: Optional[dict[str, Any]] = None,
        error: Optional[dict[str, Any]] = None,
    ) -> None:
        """Low-level state write. ONLY callable from `bp_router.state.task_transition`."""
        user_id = self._require_user()
        await self._conn.execute(
            """
            UPDATE tasks
            SET state = $3, status_code = COALESCE($4, status_code),
                output = COALESCE($5, output), error = COALESCE($6, error),
                updated_at = $7
            WHERE task_id = $1 AND user_id = $2
            """,
            task_id,
            user_id,
            new_state.value,
            status_code,
            output,
            error,
            _now(),
        )

    # ------------------------------------------------------------------
    # Task events (audit)
    # ------------------------------------------------------------------

    async def insert_task_event(
        self,
        *,
        task_id: str,
        kind: str,
        actor_agent_id: Optional[str],
        from_state: Optional[TaskState] = None,
        to_state: Optional[TaskState] = None,
        payload: Optional[dict[str, Any]] = None,
    ) -> TaskEventRow:
        """Append one row to `task_events` for the scoped user's task.

        Ownership enforced via `INSERT ... SELECT ... WHERE EXISTS`
        so the event row only lands when `task_id` belongs to the
        current user. Without this guard a misuse (or a future caller
        passing a user-supplied `task_id`) would write audit events
        under another user's task — the original implementation
        relied entirely on caller discipline (review item DB-M2).

        Raises `CrossUserTaskAccess` when the EXISTS clause fails;
        the wider audit transaction rolls back rather than silently
        skipping the event.
        """
        user_id = self._require_user()
        row = await self._conn.fetchrow(
            """
            INSERT INTO task_events
                (task_id, ts, kind, actor_agent_id, from_state, to_state, payload)
            SELECT $1, $2, $3, $4, $5, $6, $7
            WHERE EXISTS (
                SELECT 1 FROM tasks WHERE task_id = $1 AND user_id = $8
            )
            RETURNING event_id, task_id, ts, kind, actor_agent_id,
                      from_state, to_state, payload
            """,
            task_id,
            _now(),
            kind,
            actor_agent_id,
            from_state.value if from_state else None,
            to_state.value if to_state else None,
            payload or {},
            user_id,
        )
        if row is None:
            # EXISTS clause failed — task either doesn't exist or
            # belongs to another user. Treat both the same way the
            # rest of `Scope` does: surface as `CrossUserTaskAccess`
            # so callers get a typed error rather than a silent
            # skipped audit row.
            raise CrossUserTaskAccess(task_id)
        return TaskEventRow.model_validate(dict(row))

    async def list_task_events(
        self, task_id: str, *, limit: int = 200
    ) -> list[TaskEventRow]:
        # Cross-check ownership via the parent task before exposing events.
        user_id = self._require_user()
        owner = await self._conn.fetchval(
            "SELECT user_id FROM tasks WHERE task_id = $1",
            task_id,
        )
        if owner != user_id:
            return []
        rows = await self._conn.fetch(
            """
            SELECT event_id, task_id, ts, kind, actor_agent_id,
                   from_state, to_state, payload
            FROM task_events
            WHERE task_id = $1
            ORDER BY ts ASC
            LIMIT $2
            """,
            task_id,
            limit,
        )
        return [TaskEventRow.model_validate(dict(r)) for r in rows]

    # ------------------------------------------------------------------
    # Files
    # ------------------------------------------------------------------

    async def insert_file(
        self,
        *,
        sha256: str,
        session_id: Optional[str],
        task_id: Optional[str],
        byte_size: int,
        mime_type: Optional[str],
        storage_url: str,
        original_filename: Optional[str],
        expires_at: Optional[datetime],
    ) -> FileRow:
        user_id = self._require_user()
        # Content-addressed dedup: if the user already uploaded the same
        # bytes, return the existing row.
        existing = await self._conn.fetchrow(
            "SELECT * FROM files WHERE user_id = $1 AND sha256 = $2",
            user_id,
            sha256,
        )
        if existing is not None:
            return FileRow.model_validate(dict(existing))

        file_id = _new_id("fil_")
        row = await self._conn.fetchrow(
            """
            INSERT INTO files
                (file_id, sha256, user_id, session_id, task_id,
                 byte_size, mime_type, storage_url, original_filename,
                 created_at, expires_at)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
            RETURNING *
            """,
            file_id,
            sha256,
            user_id,
            session_id,
            task_id,
            byte_size,
            mime_type,
            storage_url,
            original_filename,
            _now(),
            expires_at,
        )
        return FileRow.model_validate(dict(row))

    async def get_file(self, file_id: str) -> Optional[FileRow]:
        user_id = self._require_user()
        row = await self._conn.fetchrow(
            "SELECT * FROM files WHERE file_id = $1 AND user_id = $2",
            file_id,
            user_id,
        )
        return FileRow.model_validate(dict(row)) if row else None

    async def get_file_by_sha256(self, sha256: str) -> Optional[FileRow]:
        """Content-addressed dedup lookup; user-scoped."""
        user_id = self._require_user()
        row = await self._conn.fetchrow(
            "SELECT * FROM files WHERE user_id = $1 AND sha256 = $2",
            user_id,
            sha256,
        )
        return FileRow.model_validate(dict(row)) if row else None


# ---------------------------------------------------------------------------
# Cross-user / admin reads (don't fit the Scope wrapper)
# ---------------------------------------------------------------------------


async def get_user_by_id(
    conn: "asyncpg.Connection", user_id: str
) -> Optional[UserRow]:
    row = await conn.fetchrow(
        "SELECT * FROM users WHERE user_id = $1",
        user_id,
    )
    return UserRow.model_validate(dict(row)) if row else None


async def get_user_by_email(
    conn: "asyncpg.Connection", email: str
) -> Optional[UserRow]:
    row = await conn.fetchrow(
        "SELECT * FROM users WHERE email = $1",
        email,
    )
    return UserRow.model_validate(dict(row)) if row else None


async def insert_user(
    conn: "asyncpg.Connection",
    *,
    user_id: Optional[str] = None,
    email: Optional[str],
    level: str,
    auth_kind: str,
    auth_secret_hash: Optional[str],
) -> UserRow:
    user_id = user_id or _new_id("usr_")
    row = await conn.fetchrow(
        """
        INSERT INTO users
            (user_id, email, level, auth_kind, auth_secret_hash, created_at)
        VALUES ($1, $2, $3, $4, $5, $6)
        RETURNING *
        """,
        user_id,
        email,
        level,
        auth_kind,
        auth_secret_hash,
        _now(),
    )
    return UserRow.model_validate(dict(row))


async def list_users(
    conn: "asyncpg.Connection",
    *,
    level: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
) -> list[UserRow]:
    """Admin-scope listing. Optional `level` filter; paginated."""
    if level is not None:
        rows = await conn.fetch(
            """
            SELECT * FROM users
            WHERE level = $1
            ORDER BY created_at DESC
            LIMIT $2 OFFSET $3
            """,
            level,
            limit,
            offset,
        )
    else:
        rows = await conn.fetch(
            """
            SELECT * FROM users
            ORDER BY created_at DESC
            LIMIT $1 OFFSET $2
            """,
            limit,
            offset,
        )
    return [UserRow.model_validate(dict(r)) for r in rows]


async def get_agent(
    conn: "asyncpg.Connection", agent_id: str
) -> Optional[AgentRow]:
    row = await conn.fetchrow(
        "SELECT * FROM agents WHERE agent_id = $1",
        agent_id,
    )
    return AgentRow.model_validate(dict(row)) if row else None


async def list_agents(conn: "asyncpg.Connection") -> list[AgentRow]:
    rows = await conn.fetch("SELECT * FROM agents ORDER BY agent_id")
    return [AgentRow.model_validate(dict(r)) for r in rows]


async def insert_agent(
    conn: "asyncpg.Connection",
    *,
    agent_id: str,
    kind: str,
    capabilities: list[str],
    groups: list[str],
    agent_info: dict[str, Any],
    auth_token_hash: Optional[str] = None,
    public_key: Optional[str] = None,
) -> AgentRow:
    row = await conn.fetchrow(
        """
        INSERT INTO agents (
            agent_id, kind, status, capabilities, groups,
            agent_info, auth_token_hash, public_key, registered_at
        )
        VALUES ($1, $2, 'active', $3, $4, $5, $6, $7, $8)
        RETURNING *
        """,
        agent_id,
        kind,
        capabilities,
        groups,
        agent_info,
        auth_token_hash,
        public_key,
        _now(),
    )
    return AgentRow.model_validate(dict(row))


async def update_agent_last_seen(
    conn: "asyncpg.Connection", agent_id: str
) -> None:
    await conn.execute(
        "UPDATE agents SET last_seen_at = $2 WHERE agent_id = $1",
        agent_id,
        _now(),
    )


async def suspend_agent(conn: "asyncpg.Connection", agent_id: str) -> None:
    await conn.execute(
        "UPDATE agents SET status = 'suspended' WHERE agent_id = $1",
        agent_id,
    )


async def unsuspend_agent(conn: "asyncpg.Connection", agent_id: str) -> None:
    """Restore a suspended agent to 'active'. The status guard prevents
    accidental promotion of a 'removed' or 'pending' row."""
    await conn.execute(
        "UPDATE agents SET status = 'active' "
        "WHERE agent_id = $1 AND status = 'suspended'",
        agent_id,
    )


async def evict_agent(conn: "asyncpg.Connection", agent_id: str) -> None:
    """Mark agent as `removed` (terminal). Row is preserved so that
    foreign keys from tasks and audit_log stay valid."""
    await conn.execute(
        "UPDATE agents SET status = 'removed' WHERE agent_id = $1",
        agent_id,
    )


async def task_has_ancestor_with_agent(
    conn: "asyncpg.Connection",
    *,
    task_id: str,
    agent_id: str,
    user_id: str,
) -> bool:
    """Return True if `task_id` (or any of its ancestors WITHIN
    `user_id`'s tree) was assigned to `agent_id`. Used by
    `_handle_cancel` to authorise an inbound `Cancel` from a WS-attached
    agent: an agent may cancel any task in its own subtree, but not
    arbitrary cross-user tasks.

    `user_id` scoping (review item DB-H3): the recursive walk filters
    on `tasks.user_id = $user_id` at every step. Without this, a
    malformed cross-user `parent_task_id` (which the FK doesn't reject
    — see review item C1) would let an agent in user V's tree authorise
    a Cancel against a task whose chain passes through V even though
    the leaf is owned by a different user. Even with C1 fixed, this is
    defense-in-depth: the user_id boundary is enforced at the walk too.

    Bounded by `_MAX_TASK_TREE_DEPTH` so a malformed cycle in
    `parent_task_id` (FK only checks existence, not acyclicity) can't
    pin Postgres work-mem looping.
    """
    row = await conn.fetchrow(
        """
        WITH RECURSIVE ancestors(task_id, agent_id, parent_task_id, _depth) AS (
            SELECT task_id, agent_id, parent_task_id, 0
            FROM tasks WHERE task_id = $1 AND user_id = $3
          UNION ALL
            SELECT t.task_id, t.agent_id, t.parent_task_id, a._depth + 1
            FROM tasks t
            JOIN ancestors a ON t.task_id = a.parent_task_id
            WHERE t.user_id = $3 AND a._depth < $4
        )
        SELECT 1 FROM ancestors WHERE agent_id = $2 LIMIT 1
        """,
        task_id,
        agent_id,
        user_id,
        _MAX_TASK_TREE_DEPTH,
    )
    return row is not None


async def count_task_chain_depth(
    conn: "asyncpg.Connection",
    *,
    task_id: str,
    user_id: str,
) -> int:
    """Return the depth of `task_id`'s ancestor chain (including
    `task_id` itself) within `user_id`'s tree.

    Used by `admit_task` to refuse a `peers.spawn(...)` whose
    parent's chain is already at the configured `spawn_max_depth`
    cap (review item WS-H2). Without the cap, agent A spawning B
    spawning A → ... is unbounded and exhausts the connection
    pool / WS outbox / `tasks` rows under runaway recursion or
    adversarial topology.

    Returns 0 when the task does not exist or belongs to a
    different user — caller should treat that as "no parent" or
    raise its own typed error.

    Bounded by `_MAX_TASK_TREE_DEPTH` (defense-in-depth against
    malformed cycles); the result is the minimum of actual depth
    and that cap.

    When the returned depth is exactly `_MAX_TASK_TREE_DEPTH` it
    likely indicates either a genuine deep chain at the safety
    cap OR a malformed `parent_task_id` cycle that the recursive
    CTE truncated (review item M3 from the second-pass review).
    Both cases are notable; the WARNING log lets operators
    distinguish "ordinary deep-spawn rejection" from "cycle in
    the data." Cycles shouldn't be possible without an FK
    integrity violation, but defence-in-depth: surfacing the
    saturation in logs catches a class of bugs the depth-cap
    silently hides.
    """
    row = await conn.fetchrow(
        """
        WITH RECURSIVE ancestors(task_id, parent_task_id, _depth) AS (
            SELECT task_id, parent_task_id, 1
            FROM tasks WHERE task_id = $1 AND user_id = $2
          UNION ALL
            SELECT t.task_id, t.parent_task_id, a._depth + 1
            FROM tasks t
            JOIN ancestors a ON t.task_id = a.parent_task_id
            WHERE t.user_id = $2 AND a._depth < $3
        )
        SELECT COALESCE(MAX(_depth), 0) AS depth FROM ancestors
        """,
        task_id,
        user_id,
        _MAX_TASK_TREE_DEPTH,
    )
    depth = int(row["depth"]) if row is not None else 0
    if depth >= _MAX_TASK_TREE_DEPTH:
        # Saturation: either a legitimate chain at the cap or a
        # cycle the CTE truncated. Either is operator-actionable.
        logger.warning(
            "task_chain_depth_saturated",
            extra={
                "event": "task_chain_depth_saturated",
                "bp.task_id": task_id,
                "bp.user_id": user_id,
                "depth": depth,
                "max_depth": _MAX_TASK_TREE_DEPTH,
            },
        )
    return depth


# ---------------------------------------------------------------------------
# Sweep helpers (background loops in `bp_router.tasks`)
# ---------------------------------------------------------------------------


async def list_tasks_by_agent(
    conn: "asyncpg.Connection",
    agent_id: str,
    *,
    limit: int = 100,
    offset: int = 0,
) -> list[TaskRow]:
    """Cross-user view — recent tasks owned by an agent across all users.
    Reserved for admin endpoints; bypasses the per-user `Scope` invariant
    by design. Most recent first."""
    rows = await conn.fetch(
        """
        SELECT * FROM tasks
        WHERE agent_id = $1
        ORDER BY created_at DESC
        LIMIT $2 OFFSET $3
        """,
        agent_id,
        limit,
        offset,
    )
    return [TaskRow.model_validate(dict(r)) for r in rows]


async def list_tasks_by_user(
    conn: "asyncpg.Connection",
    user_id: str,
    *,
    limit: int = 100,
    offset: int = 0,
) -> list[TaskRow]:
    """Cross-session view of one user's tasks. Reserved for admin
    endpoints; reads outside the per-user `Scope` wrapper because the
    caller is the admin, not the data subject."""
    rows = await conn.fetch(
        """
        SELECT * FROM tasks
        WHERE user_id = $1
        ORDER BY created_at DESC
        LIMIT $2 OFFSET $3
        """,
        user_id,
        limit,
        offset,
    )
    return [TaskRow.model_validate(dict(r)) for r in rows]


async def find_expired_tasks(
    conn: "asyncpg.Connection", *, now: datetime, limit: int = 100
) -> list[TaskRow]:
    """Tasks with deadline < now and a non-terminal state."""
    rows = await conn.fetch(
        """
        SELECT * FROM tasks
        WHERE deadline IS NOT NULL
          AND deadline < $1
          AND state IN ('QUEUED', 'RUNNING', 'WAITING_CHILDREN')
        ORDER BY deadline ASC
        LIMIT $2
        """,
        now,
        limit,
    )
    return [TaskRow.model_validate(dict(r)) for r in rows]


async def find_expired_files(
    conn: "asyncpg.Connection", *, now: datetime, limit: int = 1000
) -> list[FileRow]:
    rows = await conn.fetch(
        """
        SELECT * FROM files
        WHERE expires_at IS NOT NULL AND expires_at < $1
        ORDER BY expires_at ASC
        LIMIT $2
        """,
        now,
        limit,
    )
    return [FileRow.model_validate(dict(r)) for r in rows]


async def delete_file_row(conn: "asyncpg.Connection", file_id: str) -> None:
    await conn.execute("DELETE FROM files WHERE file_id = $1", file_id)


async def count_other_file_refs(
    conn: "asyncpg.Connection", *, sha256: str, exclude_file_id: str
) -> int:
    """Count rows in `files` referencing `sha256` other than
    `exclude_file_id`. Used by the GC to decide whether the
    underlying storage object can be safely deleted (review item
    M6) — per-user dedup means two users can independently hold
    rows pointing at the same content-addressed storage bytes.
    Caller is expected to hold the row-deleting transaction
    before calling this, so a row that's about-to-be-deleted
    isn't double-counted."""
    val = await conn.fetchval(
        "SELECT COUNT(*) FROM files WHERE sha256 = $1 AND file_id != $2",
        sha256,
        exclude_file_id,
    )
    return int(val or 0)


# ---------------------------------------------------------------------------
# Refresh tokens
# ---------------------------------------------------------------------------


async def insert_refresh_token(
    conn: "asyncpg.Connection",
    *,
    token_hash: str,
    user_id: str,
    expires_at: datetime,
) -> None:
    await conn.execute(
        """
        INSERT INTO auth_refresh_tokens (token_hash, user_id, issued_at, expires_at)
        VALUES ($1, $2, $3, $4)
        """,
        token_hash,
        user_id,
        _now(),
        expires_at,
    )


async def revoke_refresh_token(
    conn: "asyncpg.Connection", token_hash: str
) -> bool:
    """Mark a refresh token as used without rotating it (logout path).
    Returns True if a previously-unused row was revoked, False otherwise."""
    result = await conn.execute(
        """
        UPDATE auth_refresh_tokens
        SET used_at = $2
        WHERE token_hash = $1 AND used_at IS NULL
        """,
        token_hash,
        _now(),
    )
    return result.endswith(" 1")


async def delete_user_refresh_tokens(
    conn: "asyncpg.Connection", user_id: str
) -> int:
    """Drop every refresh token owned by `user_id`. Used by
    change-password to force re-login on every device."""
    result = await conn.execute(
        "DELETE FROM auth_refresh_tokens WHERE user_id = $1", user_id
    )
    # asyncpg returns "DELETE n"; parse the count for callers that care.
    parts = result.split()
    return int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0


async def consume_refresh_token(
    conn: "asyncpg.Connection",
    *,
    token_hash: str,
    replaced_by: str,
) -> Optional[str]:
    """Single-use exchange. Returns the user_id if accepted; None otherwise.

    On replay (used_at already set), invalidates the entire family for
    that user — the caller surfaces this to the audit log.
    """
    row = await conn.fetchrow(
        """
        SELECT user_id, used_at FROM auth_refresh_tokens
        WHERE token_hash = $1 AND expires_at > $2
        FOR UPDATE
        """,
        token_hash,
        _now(),
    )
    if row is None:
        return None
    if row["used_at"] is not None:
        # Replay → blow away the family
        await conn.execute(
            "DELETE FROM auth_refresh_tokens WHERE user_id = $1",
            row["user_id"],
        )
        return None
    await conn.execute(
        """
        UPDATE auth_refresh_tokens
        SET used_at = $2, replaced_by = $3
        WHERE token_hash = $1
        """,
        token_hash,
        _now(),
        replaced_by,
    )
    return row["user_id"]


# ---------------------------------------------------------------------------
# Invitations
# ---------------------------------------------------------------------------


async def insert_invitation(
    conn: "asyncpg.Connection",
    *,
    token_hash: str,
    level: str,
    expires_at: datetime,
    created_by: str,
    idempotency_key: Optional[str] = None,
) -> None:
    """Insert a new invitation row.

    `idempotency_key` (review item Adm-M2) is the per-admin retry
    key from the `Idempotency-Key` header. Two `POST /invitations`
    calls from the same admin with the same key violate the
    `(created_by, idempotency_key)` unique index — caller catches
    the asyncpg `UniqueViolationError` and falls back to looking
    up the existing row via `find_invitation_by_idempotency_key`.
    """
    await conn.execute(
        """
        INSERT INTO invitations
            (token_hash, level, expires_at, created_by, idempotency_key)
        VALUES ($1, $2, $3, $4, $5)
        """,
        token_hash,
        level,
        expires_at,
        created_by,
        idempotency_key,
    )


async def find_invitation_by_idempotency_key(
    conn: "asyncpg.Connection",
    *,
    created_by: str,
    idempotency_key: str,
) -> Optional[InvitationRow]:
    """Return the existing invitation a given admin previously
    issued with this `Idempotency-Key`, or None.

    Used by `POST /invitations` to dedupe network retries (review
    item Adm-M2). Per-admin scope so two admins can use the same
    client-side key without collision."""
    row = await conn.fetchrow(
        """
        SELECT * FROM invitations
        WHERE created_by = $1 AND idempotency_key = $2
        """,
        created_by,
        idempotency_key,
    )
    return InvitationRow.model_validate(dict(row)) if row else None


async def list_invitations(
    conn: "asyncpg.Connection",
    *,
    limit: int = 100,
    offset: int = 0,
    status_filter: Optional[str] = None,
    now: Optional[datetime] = None,
) -> list[InvitationRow]:
    """Admin-scope listing. Most recently created first.

    `status_filter` (review item Adm-M3) is applied IN-SQL so
    pagination boundaries are consistent — the previous code paginated
    first and filtered afterwards, which made `?status=valid` return 0
    rows when the first page happened to be all expired/used.

    `now` (review item Adm-M3) is the reference timestamp for the
    expiry comparison; defaults to `_now()`. Pass-through so the API
    layer can pin a single timestamp for the request and avoid clock-
    skew between the SQL `now()` server clock and the Python
    `_now()` admin-process clock.

    Order: `created_at DESC` (review item Adm-M4) — the docstring
    promises "most recently created first", but the previous SQL
    ordered by `expires_at DESC` which is a different shape (long-
    expiry tokens that were issued earlier could outrank fresh ones).
    Tie-break by `token_hash` so pagination is deterministic
    (review item Adm-M5).
    """
    if now is None:
        now = datetime.now(timezone.utc)

    where = ""
    args: list[Any] = []
    if status_filter == "valid":
        # Not used, not expired.
        args.append(now)
        where = "WHERE used_at IS NULL AND expires_at > $1"
    elif status_filter == "used":
        where = "WHERE used_at IS NOT NULL"
    elif status_filter == "expired":
        args.append(now)
        where = "WHERE used_at IS NULL AND expires_at <= $1"
    elif status_filter is not None:
        # Caller passed an unknown status; reject so the API surfaces
        # 400 rather than silently returning unfiltered rows.
        raise ValueError(f"unknown status_filter: {status_filter!r}")

    sql = f"""
        SELECT * FROM invitations
        {where}
        ORDER BY created_at DESC, token_hash DESC
        LIMIT ${len(args) + 1} OFFSET ${len(args) + 2}
    """
    args.extend([limit, offset])
    rows = await conn.fetch(sql, *args)
    return [InvitationRow.model_validate(dict(r)) for r in rows]


async def get_invitation(
    conn: "asyncpg.Connection", token_hash: str
) -> Optional[InvitationRow]:
    row = await conn.fetchrow(
        "SELECT * FROM invitations WHERE token_hash = $1", token_hash
    )
    return InvitationRow.model_validate(dict(row)) if row else None


async def delete_invitation(
    conn: "asyncpg.Connection", token_hash: str
) -> bool:
    """Hard-delete an unused invitation. Refuses to delete a used one
    (returns False) so the audit trail stays intact."""
    row = await conn.fetchrow(
        "SELECT used_at FROM invitations WHERE token_hash = $1 FOR UPDATE",
        token_hash,
    )
    if row is None:
        return False
    if row["used_at"] is not None:
        return False
    result = await conn.execute(
        "DELETE FROM invitations WHERE token_hash = $1 AND used_at IS NULL",
        token_hash,
    )
    return result.endswith(" 1")


async def consume_invitation(
    conn: "asyncpg.Connection",
    *,
    token_hash: str,
    used_by: str,
) -> Optional[dict[str, Any]]:
    """Mark an invitation used. Returns its claims or None if invalid/used."""
    row = await conn.fetchrow(
        """
        SELECT token_hash, level, expires_at, used_at
        FROM invitations
        WHERE token_hash = $1
        FOR UPDATE
        """,
        token_hash,
    )
    if row is None or row["used_at"] is not None or row["expires_at"] < _now():
        return None
    await conn.execute(
        """
        UPDATE invitations SET used_at = $2, used_by = $3
        WHERE token_hash = $1
        """,
        token_hash,
        _now(),
        used_by,
    )
    return {"level": row["level"]}


# ---------------------------------------------------------------------------
# ACL rule persistence — firewall-style rule list (see docs/acl.md)
# ---------------------------------------------------------------------------


from bp_router.db.models import AclRuleRow  # noqa: E402


async def list_acl_rules(conn: "asyncpg.Connection") -> list[AclRuleRow]:
    rows = await conn.fetch("SELECT * FROM acl_rules ORDER BY ord ASC")
    return [AclRuleRow.model_validate(dict(r)) for r in rows]


async def get_acl_rule(
    conn: "asyncpg.Connection", rule_id: str
) -> Optional[AclRuleRow]:
    row = await conn.fetchrow("SELECT * FROM acl_rules WHERE rule_id = $1", rule_id)
    return AclRuleRow.model_validate(dict(row)) if row else None


async def insert_acl_rule(
    conn: "asyncpg.Connection",
    *,
    ord: int,
    effect: str,
    user_level: str,
    caller_pattern: str,
    callee_pattern: str,
    name: Optional[str] = None,
    description: Optional[str] = None,
    created_by: Optional[str] = None,
) -> AclRuleRow:
    rule_id = _new_id("rule_")
    row = await conn.fetchrow(
        """
        INSERT INTO acl_rules
            (rule_id, ord, name, description, effect, user_level,
             caller_pattern, callee_pattern, created_at, created_by)
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
        RETURNING *
        """,
        rule_id,
        ord,
        name,
        description,
        effect,
        user_level,
        caller_pattern,
        callee_pattern,
        _now(),
        created_by,
    )
    return AclRuleRow.model_validate(dict(row))


_ACL_RULE_PATCHABLE_COLUMNS = frozenset(
    {"ord", "name", "description", "effect", "user_level",
     "caller_pattern", "callee_pattern"}
)


async def update_acl_rule(
    conn: "asyncpg.Connection",
    rule_id: str,
    *,
    fields: dict[str, Any],
) -> Optional[AclRuleRow]:
    """Patch one or more columns. Column names are validated against an
    internal allowlist — the dynamic SET clause never interpolates
    user-supplied keys, so SQL injection via column name is impossible.
    Values are bound via $-parameters."""
    if not fields:
        return await get_acl_rule(conn, rule_id)
    bad = set(fields) - _ACL_RULE_PATCHABLE_COLUMNS
    if bad:
        raise ValueError(f"update_acl_rule: disallowed columns {sorted(bad)}")
    columns = list(fields)
    set_clause = ", ".join(f"{c} = ${i+2}" for i, c in enumerate(columns))
    sql = f"UPDATE acl_rules SET {set_clause} WHERE rule_id = $1 RETURNING *"
    row = await conn.fetchrow(sql, rule_id, *(fields[c] for c in columns))
    return AclRuleRow.model_validate(dict(row)) if row else None


async def delete_acl_rule(conn: "asyncpg.Connection", rule_id: str) -> bool:
    result = await conn.execute("DELETE FROM acl_rules WHERE rule_id = $1", rule_id)
    return result.endswith(" 1")


async def replace_acl_rules(
    conn: "asyncpg.Connection",
    rules: list[dict[str, Any]],
    *,
    created_by: Optional[str],
) -> int:
    """Atomically swap the entire rule set. Returns row count inserted.

    Rules are stored at consecutive `ord` values starting at 0 in the
    order supplied by the caller. The caller is responsible for having
    validated the rules' grammar (use `bp_router.acl.Rule` model).
    """
    async with conn.transaction():
        await conn.execute("DELETE FROM acl_rules")
        for ord_, rule in enumerate(rules):
            await conn.execute(
                """
                INSERT INTO acl_rules
                    (rule_id, ord, name, description, effect, user_level,
                     caller_pattern, callee_pattern, created_at, created_by)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                """,
                _new_id("rule_"),
                ord_,
                rule.get("name"),
                rule.get("description"),
                rule["effect"],
                rule["user_level"],
                rule["caller_pattern"],
                rule["callee_pattern"],
                _now(),
                created_by,
            )
    return len(rules)


async def reorder_acl_rules(
    conn: "asyncpg.Connection",
    *,
    new_ords: dict[str, int],
) -> None:
    """Atomically renumber rules. Map of rule_id → new ord.

    Untouched rules are repacked into the lowest unused non-negative
    ords, preserving their original ascending order. Specified rules
    take exactly the requested ord. Raises ValueError on unknown
    rule_ids or duplicate target ords.
    """
    if not new_ords:
        return

    # Reject duplicate target ords up front — otherwise the second
    # write would hit UNIQUE(ord) and the whole transaction aborts.
    if len(set(new_ords.values())) != len(new_ords):
        raise ValueError("reorder targets contain duplicate ords")

    async with conn.transaction():
        rows = await conn.fetch(
            "SELECT rule_id, ord FROM acl_rules ORDER BY ord ASC FOR UPDATE"
        )
        existing_ids = {r["rule_id"] for r in rows}
        unknown = set(new_ords) - existing_ids
        if unknown:
            raise ValueError(f"reorder references unknown rule_ids: {sorted(unknown)}")

        # Phase 1: park every row in negative ord-space so the positive
        # range is free for unconstrained writes.
        await conn.execute("UPDATE acl_rules SET ord = -ord - 1")

        # Phase 2: explicit assignments for the supplied rule_ids.
        for rid, ord_ in new_ords.items():
            await conn.execute(
                "UPDATE acl_rules SET ord = $2 WHERE rule_id = $1", rid, ord_
            )

        # Phase 3: untouched rules get the lowest unused non-negative
        # ords, preserving their original order.
        used = set(new_ords.values())
        next_ord = 0
        untouched = [r for r in rows if r["rule_id"] not in new_ords]
        for r in untouched:
            while next_ord in used:
                next_ord += 1
            await conn.execute(
                "UPDATE acl_rules SET ord = $2 WHERE rule_id = $1",
                r["rule_id"],
                next_ord,
            )
            used.add(next_ord)
            next_ord += 1


# ---------------------------------------------------------------------------
# Audit log
# ---------------------------------------------------------------------------


_AUDIT_LOCK_KEY = 0x4144_5544_4954_0001  # ascii "ADUDIT" + sentinel


async def append_audit_event(
    conn: "asyncpg.Connection",
    *,
    actor_kind: str,
    actor_id: Optional[str],
    event: str,
    target_kind: Optional[str] = None,
    target_id: Optional[str] = None,
    payload: Optional[dict[str, Any]] = None,
) -> None:
    """Hash-chained append.

    The chain links rows by sha256(prev_hash + body). Concurrent writers
    must agree on the same `prev_hash` to keep the chain linear, which
    means the read-then-write needs to be serialised. We achieve that
    via an advisory lock held for the duration of the write transaction:

      `SELECT pg_advisory_xact_lock(_AUDIT_LOCK_KEY)`

    Why advisory lock instead of `SELECT … FOR UPDATE LIMIT 1`:
    `FOR UPDATE` on the *most recent row* serialises only that row.
    When the table is empty (initial install / fresh DB), there is no
    row to lock, so two concurrent `INSERT`s both observe `prev=None`
    and both insert genesis rows with `prev_hash=""`. The chain then
    has two roots and integrity verification breaks forever. The
    advisory lock works on a sentinel key — no row required — and is
    released automatically when the transaction commits / aborts.
    """
    import hashlib  # noqa: PLC0415
    import json  # noqa: PLC0415

    async with conn.transaction():
        # Serialise the chain append. The lock is per-transaction; it
        # releases on commit / rollback.
        await conn.execute("SELECT pg_advisory_xact_lock($1)", _AUDIT_LOCK_KEY)
        prev = await conn.fetchrow(
            """
            SELECT self_hash FROM audit_log
            ORDER BY ts DESC, event_id DESC
            LIMIT 1
            """
        )
        prev_hash = prev["self_hash"] if prev else ""
        now = _now()
        body = json.dumps(
            {
                "ts": now.isoformat(),
                "actor_kind": actor_kind,
                "actor_id": actor_id,
                "event": event,
                "target_kind": target_kind,
                "target_id": target_id,
                "payload": payload or {},
                "prev_hash": prev_hash,
            },
            sort_keys=True,
            default=str,
        )
        self_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()
        await conn.execute(
            """
            INSERT INTO audit_log
                (ts, actor_kind, actor_id, event, target_kind, target_id,
                 payload, prev_hash, self_hash)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
            """,
            now,
            actor_kind,
            actor_id,
            event,
            target_kind,
            target_id,
            payload or {},
            prev_hash or None,
            self_hash,
        )


# ---------------------------------------------------------------------------
# LLM presets
# ---------------------------------------------------------------------------


_PRESET_PATCHABLE_COLUMNS = frozenset({
    "description",
    "provider",
    "concrete_model",
    "api_key_ref",
    "api_key",
    "base_url",
    "min_user_level",
    "default_temperature",
    "default_max_tokens",
    "default_provider_options",
    "fallback_preset",
    "max_retries",
})


_PRESET_COLUMNS = (
    "name, description, provider, concrete_model, api_key_ref, api_key, "
    "base_url, min_user_level, default_temperature, default_max_tokens, "
    "default_provider_options, fallback_preset, max_retries, "
    "created_at, updated_at, created_by"
)


async def list_llm_presets(conn: "asyncpg.Connection") -> list[LlmPresetRow]:
    rows = await conn.fetch(
        f"SELECT {_PRESET_COLUMNS} FROM llm_presets ORDER BY name",
    )
    return [LlmPresetRow.model_validate(dict(r)) for r in rows]


async def get_llm_preset(
    conn: "asyncpg.Connection", name: str
) -> Optional[LlmPresetRow]:
    row = await conn.fetchrow(
        f"SELECT {_PRESET_COLUMNS} FROM llm_presets WHERE name = $1",
        name,
    )
    return LlmPresetRow.model_validate(dict(row)) if row else None


async def insert_llm_preset(
    conn: "asyncpg.Connection",
    *,
    name: str,
    description: Optional[str],
    provider: str,
    concrete_model: str,
    api_key_ref: str,
    min_user_level: str,
    default_temperature: Optional[float],
    default_max_tokens: Optional[int],
    default_provider_options: Optional[dict[str, Any]],
    created_by: Optional[str],
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    fallback_preset: Optional[str] = None,
    max_retries: int = 0,
) -> LlmPresetRow:
    """Insert a new preset. Raises asyncpg.UniqueViolationError on
    duplicate name; the admin API maps that to a 409."""
    row = await conn.fetchrow(
        f"""
        INSERT INTO llm_presets
            (name, description, provider, concrete_model, api_key_ref, api_key,
             base_url, min_user_level, default_temperature, default_max_tokens,
             default_provider_options, fallback_preset, max_retries, created_by)
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14)
        RETURNING {_PRESET_COLUMNS}
        """,
        name,
        description,
        provider,
        concrete_model,
        api_key_ref,
        api_key,
        base_url,
        min_user_level,
        default_temperature,
        default_max_tokens,
        default_provider_options or {},
        fallback_preset,
        max_retries,
        created_by,
    )
    return LlmPresetRow.model_validate(dict(row))


async def update_llm_preset(
    conn: "asyncpg.Connection",
    name: str,
    *,
    fields: dict[str, Any],
) -> Optional[LlmPresetRow]:
    """Patch the columns named in `fields`. The set of allowed columns
    is enforced here — silently ignoring unknown keys would let admin
    API bugs corrupt data, so we raise instead."""
    bad = set(fields) - _PRESET_PATCHABLE_COLUMNS
    if bad:
        raise ValueError(f"unknown preset columns: {sorted(bad)}")
    if not fields:
        return await get_llm_preset(conn, name)

    set_clauses: list[str] = []
    values: list[Any] = []
    for col, val in fields.items():
        values.append(val)
        set_clauses.append(f"{col} = ${len(values)}")
    set_clauses.append("updated_at = now()")
    values.append(name)
    sql = f"""
        UPDATE llm_presets
        SET {", ".join(set_clauses)}
        WHERE name = ${len(values)}
        RETURNING {_PRESET_COLUMNS}
    """
    row = await conn.fetchrow(sql, *values)
    return LlmPresetRow.model_validate(dict(row)) if row else None


async def delete_llm_preset(conn: "asyncpg.Connection", name: str) -> bool:
    result = await conn.execute("DELETE FROM llm_presets WHERE name = $1", name)
    # asyncpg returns "DELETE n"; match on the leading-space form so we
    # consistently distinguish "1 row" from "11 rows" (the rest of this
    # file uses ` 1`). The PK uniqueness means rowcount is always 0 or
    # 1 here, so this is cosmetic — but cosmetic-as-discipline.
    return result.endswith(" 1")
