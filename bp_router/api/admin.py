"""bp_router.api.admin — Admin-only endpoints (invitations, users, ACL, agents, audit)."""

from __future__ import annotations

import asyncio
import hashlib
import secrets as _secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from pydantic import BaseModel, EmailStr, Field, field_validator

from bp_router.acl import (
    Rule,
    TraceStep,
    deployment_levels,
    is_allowed,
    is_valid_pattern,
    is_valid_rule_user_level,
)
from bp_router.db import queries
from bp_router.principals import is_valid_level
from bp_router.security.jwt import SessionPrincipal, require_admin
from bp_router.security.passwords import hash_password

router = APIRouter()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _ensure_utc(dt: Optional[datetime]) -> Optional[datetime]:
    """Coerce a naive datetime to UTC (review item Adm-H4).

    Postgres `timestamptz` columns interpret naive datetimes in the
    session's `TIMEZONE` setting, which silently shifts results around
    DST boundaries. Treat anything without explicit `tzinfo` as UTC —
    that's the convention every timestamp the admin UI generates
    follows, and FastAPI's default datetime parser accepts ISO-8601
    strings either with or without a timezone suffix."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Invitations
# ---------------------------------------------------------------------------


class IssueInvitationRequest(BaseModel):
    level: str
    expires_in_s: int = 86_400

    @field_validator("level")
    @classmethod
    def _level_grammar(cls, v: str) -> str:
        if not is_valid_level(v):
            raise ValueError("level must be admin | service | tierN")
        return v


class InvitationCreated(BaseModel):
    invitation_token: str
    expires_at: datetime


@router.post("/invitations", response_model=InvitationCreated, status_code=201)
async def issue_invitation(
    req: IssueInvitationRequest,
    request: Request,
    principal: SessionPrincipal = Depends(require_admin),
    idempotency_key: Optional[str] = Header(
        default=None, alias="Idempotency-Key"
    ),
) -> InvitationCreated:
    """Issue a new invitation token.

    Send an `Idempotency-Key` header to make the call retry-safe
    (review item Adm-M2). A network retry with the same key
    returns the EXISTING invitation row instead of creating a
    second valid token (which the operator would otherwise have
    to manually revoke).

    Scope is per-admin: two admins using the same client-side
    idempotency key get independent invitations. Without the
    header, every call creates a fresh token (legacy behavior
    preserved for backward compat).

    Note: the response token field is the original plaintext
    token (only available at issue time). On an idempotent
    retry, we DON'T have the original plaintext — only the
    hash — so the response is a 409 instead. Clients that need
    retry-safety must persist the token from the first call.
    """
    import asyncpg  # noqa: PLC0415

    state = request.app.state.bp
    token = _secrets.token_urlsafe(32)
    expires_at = _now() + timedelta(seconds=req.expires_in_s)

    async with state.db_pool.acquire() as conn:
        # Atomic mutation + audit: if the audit append fails (advisory
        # lock contention, JSON encode error, conn reset), the
        # invitation insert MUST roll back. Otherwise we'd ship a live
        # invitation token whose creation isn't in the audit log —
        # silent privilege grant. `append_audit_event` opens its own
        # transaction; nested inside this outer one it becomes a
        # savepoint so a failure aborts both halves cleanly.
        # See review item DB-H1.
        async with conn.transaction():
            try:
                await queries.insert_invitation(
                    conn,
                    token_hash=_hash(token),
                    level=req.level,
                    expires_at=expires_at,
                    created_by=principal.user_id,
                    idempotency_key=idempotency_key,
                )
            except asyncpg.UniqueViolationError as exc:
                # Idempotency-Key collision (review item Adm-M2). The
                # admin previously issued an invitation with this key;
                # we can't return its plaintext token (we never store
                # plaintext, only the hash), so surface as 409 with a
                # message instructing the caller to re-use the original
                # response. The transaction rolls back so we don't
                # double-audit.
                #
                # Inspect `constraint_name` (review item H4 from the
                # second-pass review) so the 409 only fires for the
                # ACTUAL idempotency-key uniqueness conflict — NOT for
                # an unrelated unique violation (e.g. token_hash PK
                # collision, or a future schema change adding another
                # unique index). Without this, any UniqueViolation
                # silently becomes a misleading "Idempotency-Key
                # already used" response.
                if (
                    idempotency_key is None
                    or getattr(exc, "constraint_name", None)
                    != "invitations_created_by_idempotency_key_uniq"
                ):
                    # Either there's no header to translate against,
                    # OR the violated constraint isn't ours — re-raise
                    # so FastAPI surfaces the underlying error rather
                    # than the wrong 409 message.
                    raise
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"Idempotency-Key {idempotency_key!r} already used "
                        "for an invitation by this admin; reuse the "
                        "original response token (server has only the "
                        "hash, not the plaintext)"
                    ),
                ) from exc
            await queries.append_audit_event(
                conn,
                actor_kind="admin",
                actor_id=principal.user_id,
                event="invitation.issued",
                payload={
                    "level": req.level,
                    "idempotent": idempotency_key is not None,
                },
            )

    return InvitationCreated(invitation_token=token, expires_at=expires_at)


# ---------------------------------------------------------------------------
# Users
# ---------------------------------------------------------------------------


class CreateUserRequest(BaseModel):
    email: EmailStr
    level: str
    initial_password: Optional[str] = None

    @field_validator("level")
    @classmethod
    def _level_grammar(cls, v: str) -> str:
        if not is_valid_level(v):
            raise ValueError("level must be admin | service | tierN")
        return v


class UpdateUserRequest(BaseModel):
    level: Optional[str] = None
    suspended: Optional[bool] = None

    @field_validator("level")
    @classmethod
    def _level_grammar(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not is_valid_level(v):
            raise ValueError("level must be admin | service | tierN")
        return v


class UserView(BaseModel):
    user_id: str
    email: Optional[str] = None
    level: str
    auth_kind: str
    created_at: datetime
    suspended_at: Optional[datetime] = None


def _user_to_view(row) -> UserView:  # type: ignore[no-untyped-def]
    return UserView(
        user_id=row.user_id,
        email=row.email,
        level=row.level,
        auth_kind=row.auth_kind,
        created_at=row.created_at,
        suspended_at=row.suspended_at,
    )


@router.post("/users", status_code=201, response_model=UserView)
async def create_user(
    req: CreateUserRequest,
    request: Request,
    principal: SessionPrincipal = Depends(require_admin),
) -> UserView:
    state = request.app.state.bp
    auth_kind = "password" if req.initial_password else "api_key"
    auth_secret_hash = hash_password(req.initial_password) if req.initial_password else None

    async with state.db_pool.acquire() as conn:
        existing = await queries.get_user_by_email(conn, req.email)
        if existing is not None:
            raise HTTPException(status_code=409, detail="email already registered")

        # Atomic insert + audit (review item DB-H1).
        async with conn.transaction():
            user = await queries.insert_user(
                conn,
                email=req.email,
                level=req.level,
                auth_kind=auth_kind,
                auth_secret_hash=auth_secret_hash,
            )
            await queries.append_audit_event(
                conn,
                actor_kind="admin",
                actor_id=principal.user_id,
                event="user.created",
                target_kind="user",
                target_id=user.user_id,
                payload={"level": req.level},
            )
    return _user_to_view(user)


@router.get("/users", response_model=list[UserView])
async def list_users(
    request: Request,
    level: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    principal: SessionPrincipal = Depends(require_admin),
) -> list[UserView]:
    if level is not None and not is_valid_level(level):
        raise HTTPException(status_code=400, detail="invalid level filter")
    state = request.app.state.bp
    async with state.db_pool.acquire() as conn:
        rows = await queries.list_users(conn, level=level, limit=limit, offset=offset)
    return [_user_to_view(r) for r in rows]


@router.get("/users/{user_id}", response_model=UserView)
async def get_user(
    user_id: str,
    request: Request,
    principal: SessionPrincipal = Depends(require_admin),
) -> UserView:
    state = request.app.state.bp
    async with state.db_pool.acquire() as conn:
        user = await queries.get_user_by_id(conn, user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="user not found")
    return _user_to_view(user)


# Whitelist of columns the PATCH endpoint may set. The dynamic SET clause
# below interpolates only names from this set — never user-supplied keys —
# so SQL injection via column name is impossible. Values are always bound
# via $-parameters.
_USER_PATCHABLE_COLUMNS = frozenset({"level", "suspended_at"})


@router.patch("/users/{user_id}", response_model=UserView)
async def update_user(
    user_id: str,
    req: UpdateUserRequest,
    request: Request,
    principal: SessionPrincipal = Depends(require_admin),
) -> UserView:
    state = request.app.state.bp
    fields: list[str] = []
    values: list[Any] = []
    # Each transition emits its own audit event. Combined PATCHes
    # produce one event per change so the audit log keeps the
    # narrative granular ("level_changed" + "suspended" rather than
    # one ambiguous "updated").
    audit_events: list[tuple[str, dict[str, Any]]] = []

    if req.level is not None:
        fields.append("level")
        values.append(req.level)
        audit_events.append(("user.level_changed", {"level": req.level}))
    if req.suspended is True:
        fields.append("suspended_at")
        values.append(_now())
        audit_events.append(("user.suspended", {}))
    elif req.suspended is False:
        fields.append("suspended_at")
        values.append(None)
        audit_events.append(("user.unsuspended", {}))

    if not fields:
        async with state.db_pool.acquire() as conn:
            existing = await queries.get_user_by_id(conn, user_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="user not found")
        return _user_to_view(existing)

    # Defense-in-depth: every name we interpolate must be in the
    # allowlist. The code paths above only ever produce names from
    # `_USER_PATCHABLE_COLUMNS`, so this branch fires only on a future
    # maintainer adding a request-model field without updating the
    # allowlist — a real internal bug, not caller error. Surface it
    # as a structured 500 rather than a bare `RuntimeError` so the
    # client sees a clean error envelope and the operator's metrics
    # see a 500-coded response (review item L-2). Use `assert`-free
    # code because `python -O` strips asserts.
    bad = [name for name in fields if name not in _USER_PATCHABLE_COLUMNS]
    if bad:
        raise HTTPException(
            status_code=500,
            detail="internal: user column allowlist drift",
        )

    set_clause = ", ".join(f"{name} = ${i+2}" for i, name in enumerate(fields))
    sql = f"UPDATE users SET {set_clause} WHERE user_id = $1 RETURNING *"

    async with state.db_pool.acquire() as conn:
        # Atomic update + audit (review item DB-H1). The 404 raise
        # below happens BEFORE entering the transaction so it short-
        # circuits without needing rollback.
        async with conn.transaction():
            row = await conn.fetchrow(sql, user_id, *values)
            if row is None:
                raise HTTPException(status_code=404, detail="user not found")
            for event, payload in audit_events:
                await queries.append_audit_event(
                    conn,
                    actor_kind="admin",
                    actor_id=principal.user_id,
                    event=event,
                    target_kind="user",
                    target_id=user_id,
                    payload=payload,
                )
    # If the level changed OR the user was suspended/unsuspended, drop
    # the LLM service's cached level so a demotion / suspension takes
    # effect immediately on the next call rather than waiting out the
    # 60s TTL. (Suspended users return None from resolve_user_level,
    # which the tier gate then denies on every preset other than `*`.)
    cache_invalidating = {"user.level_changed", "user.suspended", "user.unsuspended"}
    if any(event in cache_invalidating for event, _ in audit_events):
        try:
            state.llm_service.invalidate_user_level(user_id)
        except AttributeError:
            pass
    from bp_router.db.models import UserRow  # noqa: PLC0415
    return _user_to_view(UserRow.model_validate(dict(row)))


# ---------------------------------------------------------------------------
# ACL — firewall rule list (see docs/acl.md)
# ---------------------------------------------------------------------------


class RuleView(BaseModel):
    rule_id: str
    ord: int
    name: Optional[str] = None
    description: Optional[str] = None
    effect: str
    user_level: str
    caller_pattern: str
    callee_pattern: str
    created_at: datetime


def _row_to_rule_view(row) -> RuleView:  # type: ignore[no-untyped-def]
    return RuleView(
        rule_id=row.rule_id,
        ord=row.ord,
        name=row.name,
        description=row.description,
        effect=row.effect,
        user_level=row.user_level,
        caller_pattern=row.caller_pattern,
        callee_pattern=row.callee_pattern,
        created_at=row.created_at,
    )


def _row_to_rule(row) -> Rule:  # type: ignore[no-untyped-def]
    return Rule(
        rule_id=row.rule_id,
        ord=row.ord,
        name=row.name,
        description=row.description,
        effect=row.effect,  # type: ignore[arg-type]
        user_level=row.user_level,
        caller_pattern=row.caller_pattern,
        callee_pattern=row.callee_pattern,
    )


class CreateRuleRequest(BaseModel):
    ord: int = Field(ge=0)
    name: Optional[str] = None
    description: Optional[str] = None
    effect: str
    user_level: str
    caller_pattern: str
    callee_pattern: str

    @field_validator("effect")
    @classmethod
    def _eff(cls, v: str) -> str:
        if v not in ("allow", "deny"):
            raise ValueError("effect must be allow|deny")
        return v

    @field_validator("user_level")
    @classmethod
    def _lvl(cls, v: str) -> str:
        if not is_valid_rule_user_level(v):
            raise ValueError("user_level must be * | admin | service | tierN")
        return v

    @field_validator("caller_pattern", "callee_pattern")
    @classmethod
    def _pat(cls, v: str) -> str:
        if not is_valid_pattern(v):
            raise ValueError("pattern must be <group>/<cap> or @<agent_id>")
        return v


class UpdateRuleRequest(BaseModel):
    ord: Optional[int] = Field(default=None, ge=0)
    name: Optional[str] = None
    description: Optional[str] = None
    effect: Optional[str] = None
    user_level: Optional[str] = None
    caller_pattern: Optional[str] = None
    callee_pattern: Optional[str] = None

    @field_validator("effect")
    @classmethod
    def _eff(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        if v not in ("allow", "deny"):
            raise ValueError("effect must be allow|deny")
        return v

    @field_validator("user_level")
    @classmethod
    def _lvl(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        if not is_valid_rule_user_level(v):
            raise ValueError("user_level must be * | admin | service | tierN")
        return v

    @field_validator("caller_pattern", "callee_pattern")
    @classmethod
    def _pat(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        if not is_valid_pattern(v):
            raise ValueError("pattern must be <group>/<cap> or @<agent_id>")
        return v


class ReplaceRulesRequest(BaseModel):
    rules: list[CreateRuleRequest]


class ReorderRequest(BaseModel):
    new_ords: dict[str, int]


class SimulateRequest(BaseModel):
    caller_id: str
    callee_id: str
    user_level: str

    @field_validator("user_level")
    @classmethod
    def _lvl(cls, v: str) -> str:
        if not is_valid_level(v):
            raise ValueError("user_level must be admin | service | tierN")
        return v


class SimulateResponse(BaseModel):
    allow: bool
    rule_name: Optional[str]
    trace: list[dict[str, Any]]


# Process-local lock serialising `_apply_rule_change` (review item
# DB-M3). Without this, two concurrent admins running mutating
# endpoints can interleave their DB-read + in-memory rule replace:
#   t0  admin A commits patch X
#   t1  admin B commits patch Y
#   t2  admin B's _apply_rule_change reads (sees X+Y), replaces cache
#   t3  admin A's _apply_rule_change reads (sees X+Y), replaces cache
# Final state is correct, but the OPPOSITE interleave (B reloads
# before B commits, etc.) leaves the cache lagging the DB until the
# next mutation. The single asyncio.Lock serialises the read+replace
# so the cache always reflects the latest commit.
#
# `RuleSet.replace` itself is already safe — `sorted(rules, key=...)`
# returns a new list and the attribute assignment is atomic in CPython.
# The lock is purely about the read-replace pair, not the rebind.
_apply_rule_change_lock = asyncio.Lock()

# Stable bigint key for `pg_advisory_xact_lock`. Used to extend the
# in-process serialisation above across multiple FastAPI workers
# that share a Postgres pool (review item M2). Without this, a
# multi-worker deployment loses the read+replace serialisation as
# soon as the two contending coroutines live in different
# processes. The value is arbitrary-but-stable; picked from the
# top of the int64 range so it doesn't collide with anything else
# the codebase might advisory-lock in future. Encodes "ACL\0RELD"
# in ASCII for grep-ability.
_APPLY_RULE_CHANGE_PG_LOCK_KEY = 0x41434C0052454C44


async def _apply_rule_change(state) -> int:  # type: ignore[no-untyped-def]
    """Reload `state.rules` from `acl_rules`, then push `CatalogUpdate`
    to every connected agent so their cached catalog reflects any
    `callable_user_levels` shift.

    Serialised at TWO levels (review items DB-M3, M2):

      - In-process: `_apply_rule_change_lock` (asyncio.Lock) so
        coroutines on the SAME worker can't interleave the
        read+replace.
      - Cross-process: `pg_advisory_xact_lock` so coroutines on
        DIFFERENT workers (multi-worker FastAPI deployment) also
        serialise on the same logical operation. The lock is held
        for the duration of the read transaction and auto-releases
        on commit, so the in-memory cache update happens once the
        lock is gone — the lock's only job is bounding the DB-read
        ordering across workers.
    """
    from bp_router.catalog import push_catalog_update_to_all  # noqa: PLC0415

    async with _apply_rule_change_lock:
        async with state.db_pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    "SELECT pg_advisory_xact_lock($1)",
                    _APPLY_RULE_CHANGE_PG_LOCK_KEY,
                )
                rows = await queries.list_acl_rules(conn)
        state.rules.replace([_row_to_rule(r) for r in rows])
        await push_catalog_update_to_all(state)
    return len(rows)


@router.get("/acl/rules", response_model=list[RuleView])
async def list_rules(
    request: Request,
    principal: SessionPrincipal = Depends(require_admin),
) -> list[RuleView]:
    state = request.app.state.bp
    async with state.db_pool.acquire() as conn:
        rows = await queries.list_acl_rules(conn)
    return [_row_to_rule_view(r) for r in rows]


@router.put("/acl/rules", response_model=list[RuleView])
async def replace_rules(
    req: ReplaceRulesRequest,
    request: Request,
    principal: SessionPrincipal = Depends(require_admin),
) -> list[RuleView]:
    state = request.app.state.bp
    payload = [r.model_dump() for r in req.rules]
    async with state.db_pool.acquire() as conn:
        # Atomic rule swap + audit (review items DB-H1, DB-M5). Without
        # this, `replace_acl_rules` opens its own transaction and
        # commits separately from the audit append — a crash between
        # them leaves rules updated with no audit row.
        async with conn.transaction():
            await queries.replace_acl_rules(
                conn, payload, created_by=principal.user_id
            )
            await queries.append_audit_event(
                conn,
                actor_kind="admin",
                actor_id=principal.user_id,
                event="acl.rules_replaced",
                payload={"rule_count": len(payload)},
            )
            # Read-back inside the same transaction so the response
            # reflects exactly what was committed.
            rows = await queries.list_acl_rules(conn)
    await _apply_rule_change(state)
    return [_row_to_rule_view(r) for r in rows]


@router.post("/acl/rules", response_model=RuleView, status_code=201)
async def add_rule(
    req: CreateRuleRequest,
    request: Request,
    principal: SessionPrincipal = Depends(require_admin),
) -> RuleView:
    import asyncpg  # noqa: PLC0415
    state = request.app.state.bp
    async with state.db_pool.acquire() as conn:
        # Atomic insert + audit (review item DB-H1). The
        # UniqueViolationError raise is BEFORE the transaction
        # commits, so it short-circuits cleanly without rollback.
        async with conn.transaction():
            try:
                row = await queries.insert_acl_rule(
                    conn,
                    ord=req.ord,
                    effect=req.effect,
                    user_level=req.user_level,
                    caller_pattern=req.caller_pattern,
                    callee_pattern=req.callee_pattern,
                    name=req.name,
                    description=req.description,
                    created_by=principal.user_id,
                )
            except asyncpg.UniqueViolationError as exc:
                raise HTTPException(
                    status_code=409,
                    detail=f"ord {req.ord} already in use by another rule",
                ) from exc
            await queries.append_audit_event(
                conn,
                actor_kind="admin",
                actor_id=principal.user_id,
                event="acl.rule_added",
                target_kind="acl_rule",
                target_id=row.rule_id,
                payload=req.model_dump(),
            )
    await _apply_rule_change(state)
    return _row_to_rule_view(row)


_RULE_PATCHABLE_COLUMNS = frozenset(
    {"ord", "name", "description", "effect", "user_level", "caller_pattern", "callee_pattern"}
)


@router.patch("/acl/rules/{rule_id}", response_model=RuleView)
async def update_rule(
    rule_id: str,
    req: UpdateRuleRequest,
    request: Request,
    principal: SessionPrincipal = Depends(require_admin),
) -> RuleView:
    import asyncpg  # noqa: PLC0415
    state = request.app.state.bp
    # `exclude_unset=True` (NOT `exclude_none`) so a PATCH with an
    # explicit JSON null clears the column, while a PATCH that omits
    # the field leaves it unchanged. The previous `exclude_none=True`
    # collapsed both into "omitted" — admins couldn't clear `name`
    # or `description` once set on an ACL rule (review item H1
    # from the second-pass review; same fix shape PR #67 applied to
    # `update_llm_preset`).
    fields = req.model_dump(exclude_unset=True)
    # `update_acl_rule` enforces the column allowlist itself; this is a
    # defense-in-depth check for future call sites. Use a real raise
    # instead of `assert` (review item Adm-H3) — `assert` is stripped
    # under `python -O` so the safety net would silently disappear in
    # optimized deployments. Surface as a structured 500 rather than
    # a bare RuntimeError so the client gets a clean envelope and
    # operator metrics see a 500-coded response (review item L-2).
    bad = [c for c in fields if c not in _RULE_PATCHABLE_COLUMNS]
    if bad:
        raise HTTPException(
            status_code=500,
            detail="internal: rule column allowlist drift",
        )
    async with state.db_pool.acquire() as conn:
        # Atomic update + audit (review item DB-H1).
        async with conn.transaction():
            try:
                row = await queries.update_acl_rule(conn, rule_id, fields=fields)
            except asyncpg.UniqueViolationError as exc:
                raise HTTPException(
                    status_code=409,
                    detail=f"ord {fields.get('ord')} already in use by another rule",
                ) from exc
            except asyncpg.NotNullViolationError as exc:
                # `exclude_unset=True` lets admins send explicit null to
                # clear nullable columns. NOT NULL columns (`ord`,
                # `effect`, `user_level`, etc.) reject null at the DB
                # level — surface as 400 with the column name (review
                # item H1).
                column = getattr(exc, "column_name", None) or "<unknown>"
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"column {column!r} cannot be set to null; "
                        "omit the field to leave it unchanged"
                    ),
                ) from exc
            if row is None:
                raise HTTPException(status_code=404, detail="rule not found")
            await queries.append_audit_event(
                conn,
                actor_kind="admin",
                actor_id=principal.user_id,
                event="acl.rule_updated",
                target_kind="acl_rule",
                target_id=rule_id,
                payload=fields,
            )
    await _apply_rule_change(state)
    return _row_to_rule_view(row)


@router.delete("/acl/rules/{rule_id}", status_code=204)
async def delete_rule(
    rule_id: str,
    request: Request,
    principal: SessionPrincipal = Depends(require_admin),
) -> None:
    state = request.app.state.bp
    async with state.db_pool.acquire() as conn:
        existing = await queries.get_acl_rule(conn, rule_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="rule not found")
        # Atomic delete + audit (review item DB-H1).
        async with conn.transaction():
            await queries.delete_acl_rule(conn, rule_id)
            await queries.append_audit_event(
                conn,
                actor_kind="admin",
                actor_id=principal.user_id,
                event="acl.rule_removed",
                target_kind="acl_rule",
                target_id=rule_id,
                payload={
                    "ord": existing.ord,
                    "effect": existing.effect,
                    "user_level": existing.user_level,
                    "caller_pattern": existing.caller_pattern,
                    "callee_pattern": existing.callee_pattern,
                },
            )
    await _apply_rule_change(state)


@router.post("/acl/rules/reorder", status_code=200)
async def reorder_rules(
    req: ReorderRequest,
    request: Request,
    principal: SessionPrincipal = Depends(require_admin),
) -> dict[str, int]:
    state = request.app.state.bp
    async with state.db_pool.acquire() as conn:
        # Atomic reorder + audit (review item DB-H1).
        async with conn.transaction():
            await queries.reorder_acl_rules(conn, new_ords=req.new_ords)
            await queries.append_audit_event(
                conn,
                actor_kind="admin",
                actor_id=principal.user_id,
                event="acl.rules_reordered",
                payload={"changes": req.new_ords},
            )
    await _apply_rule_change(state)
    return {"updated": len(req.new_ords)}


@router.post("/acl/rules/simulate", response_model=SimulateResponse)
async def simulate_rule(
    req: SimulateRequest,
    request: Request,
    principal: SessionPrincipal = Depends(require_admin),
) -> SimulateResponse:
    state = request.app.state.bp
    async with state.db_pool.acquire() as conn:
        caller = await queries.get_agent(conn, req.caller_id)
        callee = await queries.get_agent(conn, req.callee_id)
    if caller is None:
        raise HTTPException(status_code=404, detail=f"caller {req.caller_id!r} not found")
    if callee is None:
        raise HTTPException(status_code=404, detail=f"callee {req.callee_id!r} not found")

    from bp_router.acl import _view  # noqa: PLC0415

    trace_steps: list[TraceStep] = []
    decision = is_allowed(
        state.rules.rules,
        caller=_view(caller.agent_id, caller.groups, caller.capabilities),
        callee=_view(callee.agent_id, callee.groups, callee.capabilities),
        user_level=req.user_level,
        trace=trace_steps,
    )
    return SimulateResponse(
        allow=decision.allow,
        rule_name=decision.rule_name,
        trace=[
            {
                "rule_id": s.rule_id,
                "rule_name": s.rule_name,
                "matched": s.matched,
                "skipped_reason": s.skipped_reason,
            }
            for s in trace_steps
        ],
    )


# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------


class AgentSummaryView(BaseModel):
    agent_id: str
    kind: str
    status: str
    groups: list[str]
    capabilities: list[str]
    registered_at: Optional[datetime] = None
    last_seen_at: Optional[datetime] = None


class AgentDetailView(AgentSummaryView):
    """Agent summary plus everything an admin would want for inspection.
    `auth_token_hash` is deliberately excluded — admins shouldn't be
    able to fingerprint the hash via the API."""

    agent_info: dict[str, Any]
    public_key: Optional[str] = None


def _agent_to_summary(row) -> AgentSummaryView:  # type: ignore[no-untyped-def]
    return AgentSummaryView(
        agent_id=row.agent_id,
        kind=row.kind,
        status=row.status,
        groups=row.groups,
        capabilities=row.capabilities,
        registered_at=row.registered_at,
        last_seen_at=row.last_seen_at,
    )


def _agent_to_detail(row) -> AgentDetailView:  # type: ignore[no-untyped-def]
    return AgentDetailView(
        agent_id=row.agent_id,
        kind=row.kind,
        status=row.status,
        groups=row.groups,
        capabilities=row.capabilities,
        registered_at=row.registered_at,
        last_seen_at=row.last_seen_at,
        agent_info=row.agent_info,
        public_key=row.public_key,
    )


@router.get("/agents", response_model=list[AgentSummaryView])
async def list_agents(
    request: Request,
    principal: SessionPrincipal = Depends(require_admin),
) -> list[AgentSummaryView]:
    state = request.app.state.bp
    async with state.db_pool.acquire() as conn:
        rows = await queries.list_agents(conn)
    return [_agent_to_summary(r) for r in rows]


@router.get("/agents/{agent_id}", response_model=AgentDetailView)
async def get_agent(
    agent_id: str,
    request: Request,
    principal: SessionPrincipal = Depends(require_admin),
) -> AgentDetailView:
    state = request.app.state.bp
    async with state.db_pool.acquire() as conn:
        agent = await queries.get_agent(conn, agent_id)
    if agent is None:
        raise HTTPException(status_code=404, detail="agent not found")
    return _agent_to_detail(agent)


@router.post("/agents/{agent_id}/suspend", status_code=202)
async def suspend_agent(
    agent_id: str,
    request: Request,
    principal: SessionPrincipal = Depends(require_admin),
) -> dict[str, Any]:
    state = request.app.state.bp
    async with state.db_pool.acquire() as conn:
        agent = await queries.get_agent(conn, agent_id)
        if agent is None:
            raise HTTPException(status_code=404, detail="agent not found")
        # Atomic suspend + audit (review item DB-H1).
        async with conn.transaction():
            await queries.suspend_agent(conn, agent_id)
            await queries.append_audit_event(
                conn,
                actor_kind="admin",
                actor_id=principal.user_id,
                event="agent.suspended",
                target_kind="agent",
                target_id=agent_id,
            )

    # Force-close the live socket if present.
    entry = state.socket_registry.get(agent_id)
    if entry is not None:
        try:
            await entry.websocket.close(code=4003, reason="agent_suspended")
        except Exception:  # noqa: BLE001
            pass
        entry.closed.set()

    # Fail any in-flight tasks.
    from bp_router.catalog import push_catalog_update_to_all  # noqa: PLC0415
    from bp_router.tasks import fail_inflight_for_agent  # noqa: PLC0415

    failed = await fail_inflight_for_agent(state, agent_id, reason="agent_suspended")
    await push_catalog_update_to_all(state)
    return {"agent_id": agent_id, "failed_tasks": failed}


@router.post("/agents/{agent_id}/unsuspend", status_code=202)
async def unsuspend_agent(
    agent_id: str,
    request: Request,
    principal: SessionPrincipal = Depends(require_admin),
) -> dict[str, Any]:
    """Restore a suspended agent to `active`.

    Idempotent on already-active rows. Refuses to act on `removed`
    (eviction is terminal) or `pending` (reserved). After the status
    flip the agent's SDK reconnect supervisor will pick up on its
    next backoff tick; admit-time `agent_disconnected` covers the
    interim window.
    """
    state = request.app.state.bp
    async with state.db_pool.acquire() as conn:
        agent = await queries.get_agent(conn, agent_id)
        if agent is None:
            raise HTTPException(status_code=404, detail="agent not found")
        if agent.status == "active":
            return {"agent_id": agent_id, "failed_tasks": 0}
        if agent.status != "suspended":
            raise HTTPException(
                status_code=409,
                detail=f"cannot unsuspend agent in status {agent.status!r}",
            )
        # Atomic unsuspend + audit (review item DB-H1).
        async with conn.transaction():
            await queries.unsuspend_agent(conn, agent_id)
            await queries.append_audit_event(
                conn,
                actor_kind="admin",
                actor_id=principal.user_id,
                event="agent.unsuspended",
                target_kind="agent",
                target_id=agent_id,
            )

    from bp_router.catalog import push_catalog_update_to_all  # noqa: PLC0415

    await push_catalog_update_to_all(state)
    return {"agent_id": agent_id, "failed_tasks": 0}


@router.post("/agents/{agent_id}/evict", status_code=202)
async def evict_agent(
    agent_id: str,
    request: Request,
    principal: SessionPrincipal = Depends(require_admin),
) -> dict[str, Any]:
    """Permanently remove an agent from the catalog.

    Sets status to 'removed' (terminal — agents in this state cannot be
    re-onboarded with the same `agent_id`; the row is preserved so
    foreign keys from `tasks` and `audit_log` stay valid). Force-closes
    the live socket, fails in-flight tasks, and pushes a CatalogUpdate
    to remaining peers.

    Distinct from `/suspend`: suspend is reversible (unsuspend endpoint
    pending), evict is final.
    """
    state = request.app.state.bp
    async with state.db_pool.acquire() as conn:
        agent = await queries.get_agent(conn, agent_id)
        if agent is None:
            raise HTTPException(status_code=404, detail="agent not found")
        if agent.status == "removed":
            return {"agent_id": agent_id, "failed_tasks": 0, "already_removed": True}
        # Atomic evict + audit (review item DB-H1).
        async with conn.transaction():
            await queries.evict_agent(conn, agent_id)
            await queries.append_audit_event(
                conn,
                actor_kind="admin",
                actor_id=principal.user_id,
                event="agent.evicted",
                target_kind="agent",
                target_id=agent_id,
            )

    entry = state.socket_registry.get(agent_id)
    if entry is not None:
        try:
            await entry.websocket.close(code=4003, reason="agent_evicted")
        except Exception:  # noqa: BLE001
            pass
        entry.closed.set()

    from bp_router.catalog import push_catalog_update_to_all  # noqa: PLC0415
    from bp_router.tasks import fail_inflight_for_agent  # noqa: PLC0415

    failed = await fail_inflight_for_agent(state, agent_id, reason="agent_evicted")
    await push_catalog_update_to_all(state)
    return {"agent_id": agent_id, "failed_tasks": failed}


# ---------------------------------------------------------------------------
# Cross-user task views (admin)
# ---------------------------------------------------------------------------


class TaskSummaryView(BaseModel):
    task_id: str
    parent_task_id: Optional[str] = None
    user_id: str
    session_id: str
    agent_id: str
    state: str
    status_code: Optional[int] = None
    priority: str
    deadline: Optional[datetime] = None
    created_at: datetime
    updated_at: datetime


def _task_to_summary(row) -> TaskSummaryView:  # type: ignore[no-untyped-def]
    return TaskSummaryView(
        task_id=row.task_id,
        parent_task_id=row.parent_task_id,
        user_id=row.user_id,
        session_id=row.session_id,
        agent_id=row.agent_id,
        state=row.state.value,
        status_code=row.status_code,
        priority=row.priority.value,
        deadline=row.deadline,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


@router.get("/agents/{agent_id}/tasks", response_model=list[TaskSummaryView])
async def list_agent_tasks(
    agent_id: str,
    request: Request,
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    principal: SessionPrincipal = Depends(require_admin),
) -> list[TaskSummaryView]:
    """Cross-user view of recent tasks owned by `agent_id`.

    Bypasses the per-user `Scope` invariant by design — admin-only.
    """
    state = request.app.state.bp
    async with state.db_pool.acquire() as conn:
        existing = await queries.get_agent(conn, agent_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="agent not found")
        rows = await queries.list_tasks_by_agent(
            conn, agent_id, limit=limit, offset=offset
        )
    return [_task_to_summary(r) for r in rows]


@router.get("/users/{user_id}/tasks", response_model=list[TaskSummaryView])
async def list_user_tasks(
    user_id: str,
    request: Request,
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    principal: SessionPrincipal = Depends(require_admin),
) -> list[TaskSummaryView]:
    """Cross-session view of recent tasks owned by `user_id`."""
    state = request.app.state.bp
    async with state.db_pool.acquire() as conn:
        existing = await queries.get_user_by_id(conn, user_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="user not found")
        rows = await queries.list_tasks_by_user(
            conn, user_id, limit=limit, offset=offset
        )
    return [_task_to_summary(r) for r in rows]


# ---------------------------------------------------------------------------
# Test task — admin-driven admit for spot-checking agents
# ---------------------------------------------------------------------------


class TestTaskRequest(BaseModel):
    destination_agent_id: str
    payload: dict[str, Any] = Field(default_factory=dict)
    act_as_user_id: Optional[str] = None
    """When set (and `ROUTER_ADMIN_TEST_ALLOW_ACT_AS=true`), admit the
    task with this user's level. Defaults to the calling admin's
    own user_id."""
    session_id: Optional[str] = None
    """Opaque pass-through. If supplied, used verbatim — the router
    does not validate ownership. If missing, the endpoint opens a
    fresh ephemeral session for the acting user; those sessions are
    GC'd after 30 days when they have no remaining tasks."""
    wait: bool = True
    timeout_s: float = Field(default=30.0, ge=0.1, le=300.0)


class TestTaskResponse(BaseModel):
    task_id: str
    session_id: str
    caller_user_id: str
    caller_user_level: str
    status: Optional[str] = None
    status_code: Optional[int] = None
    output: Optional[dict[str, Any]] = None
    error: Optional[dict[str, Any]] = None
    duration_s: Optional[float] = None


@router.post("/tasks/test", response_model=TestTaskResponse)
async def test_task(
    req: TestTaskRequest,
    request: Request,
    principal: SessionPrincipal = Depends(require_admin),
) -> TestTaskResponse:
    """Admit a task as the synthetic `admin_console` agent and (when
    `wait=true`) return its terminal `Result`.

    Uses the same admit/dispatch path real spawns go through, so this
    exercises ACL evaluation, schema validation, delivery, and the
    state machine end-to-end. Use `/v1/admin/acl/rules/simulate` for
    pure ACL dry-runs.
    """
    import asyncio  # noqa: PLC0415
    import time  # noqa: PLC0415
    from bp_protocol.frames import NewTaskFrame  # noqa: PLC0415
    from bp_protocol.types import AgentOutput, TaskPriority, TaskStatus  # noqa: PLC0415
    from bp_router.tasks import AdmitError, admit_task  # noqa: PLC0415

    state = request.app.state.bp
    settings = state.settings

    # Acting user resolution.
    if req.act_as_user_id is not None:
        if not settings.admin_test_allow_act_as:
            raise HTTPException(
                status_code=403,
                detail=(
                    "act_as_user_id is disabled in this deployment "
                    "(set ROUTER_ADMIN_TEST_ALLOW_ACT_AS=true to enable)"
                ),
            )
        acting_user_id = req.act_as_user_id
    else:
        acting_user_id = principal.user_id

    async with state.db_pool.acquire() as conn:
        acting_user = await queries.get_user_by_id(conn, acting_user_id)
    if acting_user is None:
        raise HTTPException(
            status_code=404,
            detail=f"acting user {acting_user_id!r} not found",
        )
    if acting_user.suspended_at is not None:
        raise HTTPException(
            status_code=409,
            detail=f"acting user {acting_user_id!r} is suspended",
        )

    # Session pass-through. Open a fresh ephemeral session if not
    # supplied. The router validates session ownership and open-state
    # in admit_task itself (session_unknown / session_closed); the
    # `except AdmitError` block below surfaces those as 404 / 409.
    if req.session_id is not None:
        session_id = req.session_id
    else:
        async with state.db_pool.acquire() as conn:
            row = await queries.Scope.user(conn, acting_user_id).open_session(
                metadata={
                    "kind": "admin_test",
                    "admin_id": principal.user_id,
                },
            )
        session_id = row.session_id

    # Synthesize the spawn frame as if from `admin_console`.
    frame = NewTaskFrame(
        agent_id="admin_console",
        trace_id="0" * 32,
        span_id="0" * 16,
        task_id=None,
        parent_task_id=None,
        destination_agent_id=req.destination_agent_id,
        user_id=acting_user_id,
        session_id=session_id,
        priority=TaskPriority.NORMAL,
        payload=req.payload,
    )

    started = time.monotonic()
    try:
        task_id = await admit_task(state, frame, caller_agent_id="admin_console")
    except AdmitError as exc:
        # Map known admit error codes to HTTP statuses. Defaults to
        # 400 (bad request) for caller-fixable errors.
        status_for_code = {
            "user_unknown": 404,
            "session_unknown": 404,
            "agent_not_found": 404,
            "session_closed": 409,
            "acl_denied": 403,
            "schema_mismatch": 400,
            "quota_exceeded": 429,
            "agent_disconnected": 503,
            "ack_timeout": 504,
            "rejected": 400,
            "internal_error": 500,
        }
        # `quota_exceeded` carries `retry_after_s` so admin clients
        # can back off rather than hot-loop. Round up to the next
        # whole second per RFC 7231 §7.1.3 (delta-seconds form).
        headers: dict[str, str] = {}
        if exc.code == "quota_exceeded" and exc.retry_after_s is not None:
            headers["Retry-After"] = str(max(1, int(exc.retry_after_s) + 1))
        raise HTTPException(
            status_code=status_for_code.get(exc.code, 400),
            detail={"code": exc.code, "message": exc.message},
            headers=headers,
        ) from exc

    async with state.db_pool.acquire() as conn:
        await queries.append_audit_event(
            conn,
            actor_kind="admin",
            actor_id=principal.user_id,
            event="task.test_dispatched",
            target_kind="task",
            target_id=task_id,
            payload={
                "destination": req.destination_agent_id,
                "session_id": session_id,
                "acted_as": acting_user_id,
                "wait": req.wait,
            },
        )

    if not req.wait:
        return TestTaskResponse(
            task_id=task_id,
            session_id=session_id,
            caller_user_id=acting_user_id,
            caller_user_level=acting_user.level,
        )

    # Wait for terminal state (review item H-2). Replaces a 50-ms
    # busy-poll that acquired a fresh DB connection per iteration —
    # worst case 6_000 acquires per request, which starved the
    # default 10-conn pool against legitimate user traffic. Now:
    #
    #   - Register an `asyncio.Event` BEFORE reading so we don't
    #     miss a notification that fires between the read and the
    #     register.
    #   - Read the row. If terminal, return.
    #   - Otherwise wait on the event (set by `complete_task` /
    #     `cancel_task` / `fail_task` after their commit) up to 1
    #     second OR the remaining deadline. The 1-s cap is the
    #     fallback poll cadence for multi-worker deployments where
    #     the terminal transition lands on a DIFFERENT worker — its
    #     event won't fire here, so we re-read the row periodically.
    #
    # Worst-case multi-worker request count: ~timeout_s polls (1/s)
    # vs. the prior 20·timeout_s. Same-worker case completes in ≤2
    # reads regardless of how long the agent takes.
    event = asyncio.Event()
    state.task_terminal_events[task_id] = event
    try:
        deadline = time.monotonic() + req.timeout_s
        while True:
            async with state.db_pool.acquire() as conn:
                row = await conn.fetchrow(
                    """
                    SELECT state, status_code, output, error
                    FROM tasks WHERE task_id = $1
                    """,
                    task_id,
                )
            if row is not None and row["state"] in (
                "SUCCEEDED",
                "FAILED",
                "CANCELLED",
                "TIMED_OUT",
            ):
                duration_s = time.monotonic() - started
                status_map = {
                    "SUCCEEDED": TaskStatus.SUCCEEDED,
                    "FAILED":    TaskStatus.FAILED,
                    "CANCELLED": TaskStatus.CANCELLED,
                    "TIMED_OUT": TaskStatus.TIMED_OUT,
                }
                output = (
                    AgentOutput.model_validate(row["output"]).model_dump()
                    if row["output"]
                    else None
                )
                return TestTaskResponse(
                    task_id=task_id,
                    session_id=session_id,
                    caller_user_id=acting_user_id,
                    caller_user_level=acting_user.level,
                    status=status_map[row["state"]].value,
                    status_code=row["status_code"],
                    output=output,
                    error=row["error"],
                    duration_s=round(duration_s, 3),
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise HTTPException(
                    status_code=504,
                    detail=f"test task {task_id} did not complete in {req.timeout_s}s",
                )
            try:
                await asyncio.wait_for(
                    event.wait(), timeout=min(remaining, 1.0)
                )
            except asyncio.TimeoutError:
                # Fallback poll cycle — either the wait window
                # elapsed without a notification (cross-worker
                # transition), or 1 s passed with no terminal yet.
                pass
            # Clear so a stale set from a prior iteration doesn't
            # short-circuit the next wait. Safe to clear an unset
            # event.
            event.clear()
    finally:
        # Defensive: `_notify_task_terminal` already pops, but if
        # the request was cancelled mid-wait or returned early the
        # entry could still be live. `pop(..., None)` is safe.
        state.task_terminal_events.pop(task_id, None)


# ---------------------------------------------------------------------------
# Invitation history
# ---------------------------------------------------------------------------


class InvitationView(BaseModel):
    """Public projection of an invitation row.

    `token_hash` is the SHA-256 of the original token; the original token
    itself is unrecoverable (see `bp_router/api/onboard.py`). Surfacing
    the hash is harmless and lets the admin UI key the row for revoke.
    """

    token_hash: str
    level: str
    expires_at: datetime
    used_at: Optional[datetime] = None
    used_by: Optional[str] = None
    created_by: str
    status: str  # "valid" | "used" | "expired"


def _invitation_to_view(row, *, now: datetime) -> InvitationView:  # type: ignore[no-untyped-def]
    if row.used_at is not None:
        status = "used"
    elif row.expires_at < now:
        status = "expired"
    else:
        status = "valid"
    return InvitationView(
        token_hash=row.token_hash,
        level=row.level,
        expires_at=row.expires_at,
        used_at=row.used_at,
        used_by=row.used_by,
        created_by=row.created_by,
        status=status,
    )


@router.get("/invitations", response_model=list[InvitationView])
async def list_invitations(
    request: Request,
    status_filter: Optional[str] = Query(
        default=None, alias="status", pattern="^(valid|used|expired)$"
    ),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    principal: SessionPrincipal = Depends(require_admin),
) -> list[InvitationView]:
    """List issued invitations. Filter by `status` (`valid`, `used`,
    `expired`) when set; otherwise return all rows newest-first
    (sorted by `created_at DESC` with `token_hash` tie-break).

    Filtering happens IN-SQL (review item Adm-M3) so pagination
    boundaries are consistent — the previous code paginated first
    and filtered afterwards, which made `?status=valid&limit=100`
    return 0 rows when the first 100 rows happened to be all
    expired/used. Status comparison uses a single `now` timestamp
    pinned at the start of the request (review item Adm-M4) to
    avoid clock skew between the SQL `now()` server clock and the
    Python `_now()` admin-process clock when classifying rows."""
    state = request.app.state.bp
    now = _now()
    async with state.db_pool.acquire() as conn:
        rows = await queries.list_invitations(
            conn,
            limit=limit,
            offset=offset,
            status_filter=status_filter,
            now=now,
        )
    return [_invitation_to_view(r, now=now) for r in rows]


@router.delete("/invitations/{token_hash}", status_code=204)
async def revoke_invitation(
    token_hash: str,
    request: Request,
    principal: SessionPrincipal = Depends(require_admin),
) -> None:
    """Revoke an unused invitation. Refuses if the invitation was
    already consumed — used invitations stay in the table for audit.
    """
    state = request.app.state.bp
    async with state.db_pool.acquire() as conn:
        existing = await queries.get_invitation(conn, token_hash)
        if existing is None:
            raise HTTPException(status_code=404, detail="invitation not found")
        if existing.used_at is not None:
            raise HTTPException(
                status_code=409,
                detail="invitation already consumed; cannot revoke",
            )
        # Atomic delete + audit (review item DB-H1). The race-detect
        # path below either raises 404/409 cleanly (transaction
        # rolls back the DELETE that returned 0 rows) or proceeds.
        async with conn.transaction():
            deleted = await queries.delete_invitation(conn, token_hash)
            if not deleted:
                # Raced with another revoke / consume between the
                # SELECT and the DELETE. Re-fetch to give a precise
                # error.
                after = await queries.get_invitation(conn, token_hash)
                if after is None:
                    raise HTTPException(
                        status_code=404, detail="invitation not found"
                    )
                raise HTTPException(
                    status_code=409,
                    detail="invitation already consumed; cannot revoke",
                )
            await queries.append_audit_event(
                conn,
                actor_kind="admin",
                actor_id=principal.user_id,
                event="invitation.revoked",
                target_kind="invitation",
                target_id=token_hash,
                payload={"level": existing.level},
            )


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------


class AuditQuery(BaseModel):
    since: Optional[datetime] = None
    until: Optional[datetime] = None
    event: Optional[str] = None
    actor_id: Optional[str] = None
    limit: int = Field(default=100, ge=1, le=1000)


@router.get("/audit")
async def get_audit_log(
    request: Request,
    since: Optional[datetime] = Query(default=None),
    until: Optional[datetime] = Query(default=None),
    event: Optional[str] = Query(default=None),
    actor_id: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    principal: SessionPrincipal = Depends(require_admin),
) -> list[dict[str, Any]]:
    state = request.app.state.bp
    # Coerce naive datetimes to UTC (review item Adm-H4). The
    # `audit_log.ts` column is `timestamptz`; comparing it against a
    # naive datetime makes asyncpg interpret the parameter in the
    # session's `TIMEZONE` setting, which silently shifts results
    # around DST boundaries. Anything without an explicit tzinfo is
    # treated as UTC — that's the convention every timestamp the
    # admin UI generates already follows.
    since = _ensure_utc(since)
    until = _ensure_utc(until)
    clauses: list[str] = []
    values: list[Any] = []

    def _add(clause: str, value: Any) -> None:
        values.append(value)
        clauses.append(clause.replace("?", f"${len(values)}"))

    if since is not None:
        _add("ts >= ?", since)
    if until is not None:
        _add("ts <= ?", until)
    if event is not None:
        _add("event = ?", event)
    if actor_id is not None:
        _add("actor_id = ?", actor_id)

    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    sql = f"""
        SELECT event_id, ts, actor_kind, actor_id, event,
               target_kind, target_id, payload, prev_hash, self_hash
        FROM audit_log
        {where}
        ORDER BY ts DESC, event_id DESC
        LIMIT ${len(values) + 1}
    """
    values.append(limit)

    async with state.db_pool.acquire() as conn:
        rows = await conn.fetch(sql, *values)
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# LLM presets
# ---------------------------------------------------------------------------


class LlmPresetView(BaseModel):
    """Public projection of an `llm_presets` row.

    `api_key` is NEVER surfaced. Instead we set `has_api_key=True`
    when an inline key is configured, so admins can see at a glance
    which presets ship their own key vs. resolve via `api_key_ref`.
    `base_url` IS surfaced — it's not a secret, just connection config.
    """

    name: str
    description: Optional[str] = None
    provider: str
    concrete_model: str
    api_key_ref: str
    has_api_key: bool = False
    base_url: Optional[str] = None
    min_user_level: str
    default_temperature: Optional[float] = None
    default_max_tokens: Optional[int] = None
    default_provider_options: dict[str, Any] = {}
    fallback_preset: Optional[str] = None
    max_retries: int = 0
    created_at: datetime
    updated_at: datetime
    created_by: Optional[str] = None


def _preset_to_view(row) -> LlmPresetView:  # type: ignore[no-untyped-def]
    return LlmPresetView(
        name=row.name,
        description=row.description,
        provider=row.provider,
        concrete_model=row.concrete_model,
        api_key_ref=row.api_key_ref,
        has_api_key=bool(row.api_key),
        base_url=row.base_url,
        min_user_level=row.min_user_level,
        default_temperature=row.default_temperature,
        default_max_tokens=row.default_max_tokens,
        default_provider_options=dict(row.default_provider_options or {}),
        fallback_preset=row.fallback_preset,
        max_retries=row.max_retries,
        created_at=row.created_at,
        updated_at=row.updated_at,
        created_by=row.created_by,
    )


def _check_provider_base_url_consistency(
    *,
    provider: str,
    base_url: Optional[str],
    request: Optional[Request] = None,
) -> None:
    """Cross-field invariant: base_url is REQUIRED for openai-compatible
    variants (no default endpoint to fall back to). It's OPTIONAL for
    hosted providers — when set, it overrides the SDK default endpoint
    (Azure OpenAI proxy, Bedrock-fronted Anthropic, Vertex / EU Gemini,
    LiteLLM / Portkey gateways, etc.); when blank the SDK default URL
    is used unchanged.

    Also runs SSRF checks via `validate_base_url`: blocks private /
    loopback / link-local / metadata hosts; requires https:// for
    hosted providers. Operators can carve exceptions via
    `ROUTER_BASE_URL_ALLOWED_HOSTS`.
    """
    from bp_router.llm.presets import (  # noqa: PLC0415
        provider_requires_base_url,
    )
    from bp_router.url_validation import (  # noqa: PLC0415
        BaseUrlValidationError,
        parse_allowed_hosts,
        validate_base_url,
    )

    if provider_requires_base_url(provider) and not base_url:
        raise HTTPException(
            status_code=400,
            detail=f"{provider} preset requires a base_url",
        )

    if not base_url:
        return

    allowed_hosts: frozenset[str] = frozenset()
    if request is not None:
        state = getattr(request.app.state, "bp", None)
        settings = getattr(state, "settings", None) if state else None
        raw = getattr(settings, "base_url_allowed_hosts", None) if settings else None
        allowed_hosts = parse_allowed_hosts(raw)

    try:
        validate_base_url(
            provider=provider,
            base_url=base_url,
            allowed_hosts=allowed_hosts,
        )
    except BaseUrlValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _validate_preset_payload(*, name: Optional[str] = None, **fields) -> None:
    """Per-field format / range checks. Cross-field invariants live in
    helpers like `_check_provider_base_url_consistency` so the patch
    path can compute effective values before checking.

    Range bounds (temperature, max_tokens, max_retries) come from
    `bp_router.llm.presets` so the admin webUI helper and this API
    can't drift on the boundary values.
    """
    from bp_router.llm.presets import (  # noqa: PLC0415
        MAX_RETRIES_MAX,
        MAX_RETRIES_MIN,
        TEMPERATURE_MAX,
        TEMPERATURE_MIN,
        is_valid_min_user_level,
        is_valid_preset_name,
        is_valid_provider,
        max_retries_in_range,
        max_tokens_in_range,
        temperature_in_range,
    )

    if name is not None and not is_valid_preset_name(name):
        raise HTTPException(
            status_code=400,
            detail="preset name must match ^[a-z][a-z0-9_-]{0,63}$",
        )
    provider = fields.get("provider")
    if provider is not None and not is_valid_provider(provider):
        raise HTTPException(
            status_code=400,
            detail=f"unsupported provider: {provider!r}",
        )
    min_level = fields.get("min_user_level")
    if min_level is not None and not is_valid_min_user_level(min_level):
        raise HTTPException(
            status_code=400,
            detail="min_user_level must be '*' | 'admin' | 'service' | 'tierN'",
        )
    temp = fields.get("default_temperature")
    if temp is not None and not temperature_in_range(temp):
        raise HTTPException(
            status_code=400,
            detail=f"default_temperature must be in [{TEMPERATURE_MIN}, {TEMPERATURE_MAX}]",
        )
    max_t = fields.get("default_max_tokens")
    if max_t is not None and not max_tokens_in_range(max_t):
        raise HTTPException(
            status_code=400,
            detail="default_max_tokens must be a positive integer",
        )
    retries = fields.get("max_retries")
    if retries is not None and not max_retries_in_range(retries):
        raise HTTPException(
            status_code=400,
            detail=f"max_retries must be in [{MAX_RETRIES_MIN}, {MAX_RETRIES_MAX}]",
        )
    fallback = fields.get("fallback_preset")
    if fallback is not None and fallback != "" and not is_valid_preset_name(fallback):
        raise HTTPException(
            status_code=400,
            detail="fallback_preset must match the preset-name grammar",
        )
    # NOTE: full URL validation (scheme + SSRF blocklist) lives in
    # `_check_provider_base_url_consistency`, which is called separately
    # by create + patch with the EFFECTIVE provider+base_url (post-merge).
    # We only do here whatever check would fail closed regardless of
    # provider — currently nothing, since openai-compatible vs hosted
    # have different scheme rules.


class CreateLlmPresetRequest(BaseModel):
    name: str
    description: Optional[str] = None
    provider: str
    concrete_model: str
    api_key_ref: str = ""
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    min_user_level: str = "*"
    default_temperature: Optional[float] = None
    default_max_tokens: Optional[int] = None
    default_provider_options: Optional[dict[str, Any]] = None
    fallback_preset: Optional[str] = None
    max_retries: int = 0


class UpdateLlmPresetRequest(BaseModel):
    description: Optional[str] = None
    provider: Optional[str] = None
    concrete_model: Optional[str] = None
    api_key_ref: Optional[str] = None
    # Inline secret. Set to a non-empty string to update; omit (None)
    # to leave unchanged. To unset, send `clear_api_key=true`.
    api_key: Optional[str] = None
    clear_api_key: bool = False
    base_url: Optional[str] = None
    min_user_level: Optional[str] = None
    default_temperature: Optional[float] = None
    default_max_tokens: Optional[int] = None
    default_provider_options: Optional[dict[str, Any]] = None
    fallback_preset: Optional[str] = None
    max_retries: Optional[int] = None


# Single source of truth for the patchable column set lives in
# `bp_router.db.queries` — the layer that actually issues the dynamic
# UPDATE. Keeping a duplicated frozenset here would let the two drift
# (admin API allows column X, queries refuses, → a confusing 500).
from bp_router.db.queries import _PRESET_PATCHABLE_COLUMNS as _PRESET_PATCHABLE  # noqa: E402


async def _reload_presets(state) -> None:  # type: ignore[no-untyped-def]
    """Re-read the table into the in-memory preset map. Called after
    every mutation so subsequent LLM calls see the new shape."""
    async with state.db_pool.acquire() as conn:
        await state.llm_service.load_presets_from_db(conn)


# Advisory lock key for preset writes. Held for the duration of a
# create / patch / delete transaction so two concurrent writers can't
# race the post-write cycle check (each individually passing while
# their combined effect produces a cycle in the persisted state).
_PRESET_WRITE_LOCK_KEY = 0x4C4C_4D5F_5052_5354  # ascii "LLM_PRST"


async def _lock_preset_writes(conn) -> None:  # type: ignore[no-untyped-def]
    """Take the preset-write advisory lock. Held for the rest of the
    transaction; releases on commit / rollback. Call at the top of any
    create/patch/delete transaction *before* mutating rows."""
    await conn.execute(
        "SELECT pg_advisory_xact_lock($1)", _PRESET_WRITE_LOCK_KEY
    )


async def _check_fallback_post_write(state, conn) -> None:  # type: ignore[no-untyped-def]
    """After a write, build the candidate preset map from the current
    DB state and verify the fallback graph is acyclic. Raises 400 if
    the just-saved row would introduce a cycle. Run inside the same
    transaction as the write so the cycle check is consistent."""
    from bp_router.llm.presets import (  # noqa: PLC0415
        Preset,
        PresetCycleError,
        detect_fallback_cycles,
    )

    rows = await queries.list_llm_presets(conn)
    candidate: dict[str, Preset] = {}
    for r in rows:
        candidate[r.name] = Preset(
            name=r.name,
            description=r.description,
            provider=r.provider,
            concrete_model=r.concrete_model,
            api_key_ref=r.api_key_ref,
            api_key=r.api_key,
            base_url=r.base_url,
            min_user_level=r.min_user_level,
            default_temperature=r.default_temperature,
            default_max_tokens=r.default_max_tokens,
            default_provider_options=dict(r.default_provider_options or {}),
            fallback_preset=r.fallback_preset,
            max_retries=r.max_retries,
        )
    try:
        detect_fallback_cycles(candidate)
    except PresetCycleError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/llm/presets", response_model=list[LlmPresetView])
async def list_llm_presets(
    request: Request,
    principal: SessionPrincipal = Depends(require_admin),
) -> list[LlmPresetView]:
    state = request.app.state.bp
    async with state.db_pool.acquire() as conn:
        rows = await queries.list_llm_presets(conn)
    return [_preset_to_view(r) for r in rows]


@router.post("/llm/presets", response_model=LlmPresetView, status_code=201)
async def create_llm_preset(
    req: CreateLlmPresetRequest,
    request: Request,
    principal: SessionPrincipal = Depends(require_admin),
) -> LlmPresetView:
    import asyncpg  # noqa: PLC0415

    _validate_preset_payload(
        name=req.name,
        provider=req.provider,
        min_user_level=req.min_user_level,
        default_temperature=req.default_temperature,
        default_max_tokens=req.default_max_tokens,
        max_retries=req.max_retries,
        fallback_preset=req.fallback_preset,
        base_url=req.base_url,
    )
    # Empty-string fallback_preset is a UI artefact (unselected). Treat
    # as None so the FK accepts it.
    fallback = req.fallback_preset or None
    base_url = req.base_url or None
    _check_provider_base_url_consistency(
        provider=req.provider, base_url=base_url, request=request
    )
    state = request.app.state.bp
    async with state.db_pool.acquire() as conn:
        # Serialise the write + cycle-check across concurrent admins
        # so two simultaneous writes can't each individually pass the
        # cycle check while their combined effect introduces one.
        async with conn.transaction():
            await _lock_preset_writes(conn)
            try:
                row = await queries.insert_llm_preset(
                    conn,
                    name=req.name,
                    description=req.description,
                    provider=req.provider,
                    concrete_model=req.concrete_model,
                    api_key_ref=req.api_key_ref,
                    api_key=req.api_key or None,
                    base_url=base_url,
                    min_user_level=req.min_user_level,
                    default_temperature=req.default_temperature,
                    default_max_tokens=req.default_max_tokens,
                    default_provider_options=req.default_provider_options,
                    fallback_preset=fallback,
                    max_retries=req.max_retries,
                    created_by=principal.user_id,
                )
            except asyncpg.UniqueViolationError as exc:
                raise HTTPException(
                    status_code=409,
                    detail=f"preset {req.name!r} already exists",
                ) from exc
            except asyncpg.ForeignKeyViolationError as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"unknown fallback_preset: {fallback!r}",
                ) from exc
            await _check_fallback_post_write(state, conn)
            # Audit payload masks the inline api_key.
            audit_payload = req.model_dump()
            if audit_payload.get("api_key"):
                audit_payload["api_key"] = "***"
            await queries.append_audit_event(
                conn,
                actor_kind="admin",
                actor_id=principal.user_id,
                event="llm_preset.created",
                target_kind="llm_preset",
                target_id=req.name,
                payload=audit_payload,
            )
    await _reload_presets(state)
    return _preset_to_view(row)


@router.get("/llm/presets/{name}", response_model=LlmPresetView)
async def get_llm_preset(
    name: str,
    request: Request,
    principal: SessionPrincipal = Depends(require_admin),
) -> LlmPresetView:
    state = request.app.state.bp
    async with state.db_pool.acquire() as conn:
        row = await queries.get_llm_preset(conn, name)
    if row is None:
        raise HTTPException(status_code=404, detail="preset not found")
    return _preset_to_view(row)


@router.patch("/llm/presets/{name}", response_model=LlmPresetView)
async def update_llm_preset(
    name: str,
    req: UpdateLlmPresetRequest,
    request: Request,
    principal: SessionPrincipal = Depends(require_admin),
) -> LlmPresetView:
    import asyncpg  # noqa: PLC0415

    state = request.app.state.bp
    # `exclude_unset=True` (NOT `exclude_none`) so a PATCH with an
    # explicit JSON null clears the column, while a PATCH that omits
    # the field leaves it unchanged. The previous `exclude_none=True`
    # collapsed both into "omitted" — admins couldn't clear
    # `description`, `fallback_preset`, `base_url`, or any other
    # nullable column via the API (review items Adm-H1, Adm-H2).
    raw = req.model_dump(exclude_unset=True)
    # `clear_api_key` is a flag on the payload, not a column. Translate
    # it into an explicit `api_key=None` write and drop the flag.
    clear_api_key = raw.pop("clear_api_key", False)
    # Defense against the empty-string back-channel: an admin sending
    # `api_key=""` would otherwise slip past the truthy mask check
    # below and silently null out the column without `clear_api_key`.
    # Either drop the empty value (treat as "leave unchanged") or
    # require the explicit flag. We pick the former — empty string is
    # an artefact of HTML form submission, not an explicit intent.
    if raw.get("api_key") == "":
        raw.pop("api_key")
    if clear_api_key:
        if "api_key" in raw and raw["api_key"] is not None:
            raise HTTPException(
                status_code=400,
                detail="api_key and clear_api_key are mutually exclusive",
            )
        raw["api_key"] = None

    # An explicit empty string for fallback_preset means "clear the FK"
    # (the UI submits "" when the dropdown is on the no-fallback option).
    # Explicit JSON null is also accepted thanks to `exclude_unset=True`.
    if raw.get("fallback_preset") == "":
        raw["fallback_preset"] = None

    # Same convention for base_url — an empty submit clears the column
    # (e.g. when switching from openai-compatible to a hosted provider).
    if raw.get("base_url") == "":
        raw["base_url"] = None

    fields: dict[str, Any] = raw
    # Defense-in-depth allowlist check. `assert` would be stripped under
    # `python -O` (review item Adm-H3) — use a real raise so the safety
    # net survives optimized deployments. The same allowlist is enforced
    # inside `queries.update_llm_preset` (single source of truth lives
    # there); this redundant check fires earlier so a future code path
    # that bypasses the queries layer still hits the gate. Surface as
    # a structured 500 rather than bare RuntimeError so the client
    # sees a clean envelope and operator metrics see a 500-coded
    # response (review item review4-M2 — completes the L-2 pattern
    # that was applied to update_user / update_rule but missed this
    # third PATCH endpoint).
    bad = [c for c in fields if c not in _PRESET_PATCHABLE]
    if bad:
        raise HTTPException(
            status_code=500,
            detail="internal: preset column allowlist drift",
        )

    _validate_preset_payload(
        **{k: v for k, v in fields.items() if k not in ("api_key", "name")}
    )
    # Cross-field check needs the EVENTUAL provider/base_url after the
    # patch lands. Fetch the row and merge with `fields` so we surface
    # a 400 when the combination is invalid (e.g. switching provider to
    # openai-compatible without supplying a base_url).
    if "provider" in fields or "base_url" in fields:
        async with state.db_pool.acquire() as conn:
            existing = await queries.get_llm_preset(conn, name)
        if existing is not None:
            effective_provider = fields.get("provider", existing.provider)
            effective_base_url = (
                fields["base_url"] if "base_url" in fields
                else existing.base_url
            )
            _check_provider_base_url_consistency(
                provider=effective_provider,
                base_url=effective_base_url,
                request=request,
            )
    if fields.get("fallback_preset") == name:
        raise HTTPException(
            status_code=400,
            detail="a preset's fallback_preset cannot reference itself",
        )
    async with state.db_pool.acquire() as conn:
        # See create_llm_preset for the locking rationale.
        async with conn.transaction():
            await _lock_preset_writes(conn)
            try:
                row = await queries.update_llm_preset(conn, name, fields=fields)
            except asyncpg.ForeignKeyViolationError as exc:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"unknown fallback_preset: {fields.get('fallback_preset')!r}"
                    ),
                ) from exc
            except asyncpg.NotNullViolationError as exc:
                # `exclude_unset=True` (review items Adm-H1, Adm-H2)
                # lets admins send explicit JSON null to clear nullable
                # columns. NOT NULL columns (`provider`, `concrete_model`,
                # `api_key_ref`, etc.) reject null at the DB level —
                # surface as 400 with the constraint name so the admin
                # sees which field can't be cleared.
                column = getattr(exc, "column_name", None) or "<unknown>"
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"column {column!r} cannot be set to null; "
                        "omit the field to leave it unchanged"
                    ),
                ) from exc
            if row is None:
                raise HTTPException(status_code=404, detail="preset not found")
            await _check_fallback_post_write(state, conn)
            # Audit payload masks the inline api_key.
            audit_payload = dict(fields)
            if audit_payload.get("api_key"):
                audit_payload["api_key"] = "***"
            if clear_api_key:
                audit_payload["api_key_cleared"] = True
                audit_payload.pop("api_key", None)
            await queries.append_audit_event(
                conn,
                actor_kind="admin",
                actor_id=principal.user_id,
                event="llm_preset.updated",
                target_kind="llm_preset",
                target_id=name,
                payload=audit_payload,
            )
    await _reload_presets(state)
    return _preset_to_view(row)


@router.delete("/llm/presets/{name}", status_code=204)
async def delete_llm_preset(
    name: str,
    request: Request,
    principal: SessionPrincipal = Depends(require_admin),
) -> None:
    state = request.app.state.bp
    async with state.db_pool.acquire() as conn:
        async with conn.transaction():
            await _lock_preset_writes(conn)
            existing = await queries.get_llm_preset(conn, name)
            if existing is None:
                raise HTTPException(status_code=404, detail="preset not found")
            await queries.delete_llm_preset(conn, name)
            await queries.append_audit_event(
                conn,
                actor_kind="admin",
                actor_id=principal.user_id,
                event="llm_preset.deleted",
                target_kind="llm_preset",
                target_id=name,
                payload={
                    "provider": existing.provider,
                    "concrete_model": existing.concrete_model,
                },
            )
    await _reload_presets(state)
