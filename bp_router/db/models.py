"""bp_router.db.models — Row dataclasses for DB results.

Pydantic-validated for runtime safety; cheap to instantiate from
asyncpg `Record` rows via `Model.model_validate(dict(record))`.

Schema is owned by Alembic migrations. Adding a column means adding a
migration AND updating the model here. CI checks the two stay in sync.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from bp_protocol.types import TaskPriority, TaskState


class _Row(BaseModel):
    model_config = ConfigDict(from_attributes=True, extra="forbid")


# ---------------------------------------------------------------------------
# Identity / users
# ---------------------------------------------------------------------------


class UserRow(_Row):
    user_id: str
    level: str  # admin | service | tierN  (see bp_router.principals)
    auth_kind: str  # password | oidc | api_key
    auth_secret_hash: Optional[str]  # password hash, OIDC sub, or API key hash
    email: Optional[str]
    created_at: datetime
    suspended_at: Optional[datetime] = None


class SessionRow(_Row):
    session_id: str
    user_id: str
    opened_at: datetime
    closed_at: Optional[datetime] = None
    metadata: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------


class AgentRow(_Row):
    agent_id: str
    kind: str  # external | embedded
    status: str  # active | suspended | pending
    capabilities: list[str]
    groups: list[str]
    agent_info: dict[str, Any]
    auth_token_hash: Optional[str]
    public_key: Optional[str]
    registered_at: datetime
    last_seen_at: Optional[datetime] = None


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------


class TaskRow(_Row):
    task_id: str
    parent_task_id: Optional[str]
    root_task_id: str
    user_id: str
    session_id: str
    agent_id: str
    state: TaskState
    status_code: Optional[int] = None
    idempotency_key: Optional[str] = None
    priority: TaskPriority = TaskPriority.NORMAL
    deadline: Optional[datetime] = None
    created_at: datetime
    updated_at: datetime
    input: dict[str, Any] = {}
    output: Optional[dict[str, Any]] = None
    error: Optional[dict[str, Any]] = None


class TaskEventRow(_Row):
    # `event_id` is declared `UUID` (not `str`) to match the DB
    # column type — `task_events.event_id` is `uuid PRIMARY KEY
    # DEFAULT gen_random_uuid()`, and asyncpg returns it as a
    # `uuid.UUID` object. Typing it as `str` here was a real bug:
    # every `INSERT INTO task_events ... RETURNING *` round-trip
    # crashed `TaskEventRow.model_validate` with `Input should be
    # a valid string` (upstream-bug #12, surfaced by the
    # examples test drive's first admit_task call). Pydantic
    # serialises `UUID` as the canonical string at JSON-encode
    # time, so the wire shape is unchanged.
    event_id: UUID
    task_id: str
    ts: datetime
    kind: str  # transition | dispatch | ack | grant | progress
    actor_agent_id: Optional[str]
    from_state: Optional[TaskState] = None
    to_state: Optional[TaskState] = None
    payload: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


class FileRow(_Row):
    file_id: str
    sha256: str
    user_id: str
    session_id: Optional[str] = None
    task_id: Optional[str] = None
    byte_size: int
    mime_type: Optional[str] = None
    storage_url: str  # backend-internal locator (e.g. s3://bucket/key)
    original_filename: Optional[str] = None
    created_at: datetime
    expires_at: Optional[datetime] = None


# ---------------------------------------------------------------------------
# ACL / audit / invitations
# ---------------------------------------------------------------------------


class AclRuleRow(_Row):
    rule_id: str
    ord: int
    name: Optional[str] = None
    description: Optional[str] = None
    effect: str  # allow | deny
    user_level: str  # * | admin | service | tierN
    caller_pattern: str
    callee_pattern: str
    created_at: datetime
    created_by: Optional[str] = None


class AuditLogRow(_Row):
    # Same `uuid`-typed column as `TaskEventRow.event_id`
    # (upstream-bug #12 audit). `audit_log.event_id` is
    # `uuid PRIMARY KEY DEFAULT gen_random_uuid()`; asyncpg
    # returns a `UUID` object.
    event_id: UUID
    ts: datetime
    actor_kind: str  # user | agent | admin | system
    actor_id: Optional[str]
    event: str
    target_kind: Optional[str] = None
    target_id: Optional[str] = None
    payload: dict[str, Any] = {}
    prev_hash: Optional[str] = None
    self_hash: str


class InvitationRow(_Row):
    token_hash: str
    level: str  # admin | service | tierN — see bp_router.principals
    expires_at: datetime
    used_at: Optional[datetime] = None
    used_by: Optional[str] = None
    created_by: str
    # Migration 0006 (Adm-M2 / Adm-M3-fix). `created_at` was
    # previously assumed to exist by the model + list ORDER BY but
    # the column wasn't added until this migration; existing rows
    # backfilled to migration time. `idempotency_key` is the
    # per-admin retry-dedup key from the `Idempotency-Key` header.
    created_at: datetime
    idempotency_key: Optional[str] = None


class RefreshTokenRow(_Row):
    token_hash: str
    user_id: str
    issued_at: datetime
    expires_at: datetime
    used_at: Optional[datetime] = None
    replaced_by: Optional[str] = None


# ---------------------------------------------------------------------------
# LLM presets
# ---------------------------------------------------------------------------


class LlmPresetRow(_Row):
    """A bundled provider + model + sampling-defaults configuration
    that agents reference by name. See `bp_router.llm.presets`.

    `min_user_level` follows the ACL user-level grammar:
      * | admin | service | tierN
    Callers must satisfy this gate via `acl._user_level_satisfies`.

    `api_key` is the inline alternative to `api_key_ref` — when set,
    it wins. The admin API never returns it; it's masked into a
    `has_api_key: bool` indicator on the response view.

    `fallback_preset` + `max_retries` form the retry / fallback chain
    consulted by `LlmService._call_with_fallback`. See the service
    docstring for the exact attempt order.
    """

    name: str
    description: Optional[str]
    provider: str  # gemini | anthropic | openai | openai-embeddings | openai-compatible | openai-compatible-embeddings
    concrete_model: str
    api_key_ref: str
    api_key: Optional[str] = None
    # Endpoint base URL for openai-compatible(-embeddings) providers
    # (vLLM / LM Studio / llama.cpp-server / etc.). Required for those
    # providers; unused for hosted ones.
    base_url: Optional[str] = None
    min_user_level: str  # * | admin | service | tierN
    default_temperature: Optional[float] = None
    default_max_tokens: Optional[int] = None
    default_provider_options: dict[str, Any] = {}
    fallback_preset: Optional[str] = None
    max_retries: int = 0
    created_at: datetime
    updated_at: datetime
    created_by: Optional[str] = None
