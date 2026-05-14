"""bp_router.api.auth — Login, refresh-token rotation, logout, password change."""

from __future__ import annotations

import hashlib
import logging
import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, EmailStr, Field

from bp_router.db import queries
from bp_router.security.jwt import (
    SessionPrincipal,
    issue_session_token,
    require_authenticated,
    revoke_jti,
)
from bp_router.security.passwords import (
    hash_password,
    needs_rehash,
    verify_password,
)

logger = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class LoginRequest(BaseModel):
    email: EmailStr
    password: str
    totp: Optional[str] = None


class TokenPair(BaseModel):
    access_token: str
    refresh_token: str
    expires_at: datetime
    level: str


class RefreshRequest(BaseModel):
    refresh_token: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _hash_refresh_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _now() -> datetime:
    return datetime.now(timezone.utc)


# Pre-computed argon2 hash used to equalise login timing on the
# user-not-found / wrong-auth-kind paths. Without this, an attacker
# can probe email-existence by measuring response time: ~5 ms when
# the user doesn't exist (no argon2 verify) vs. ~50-100 ms when it
# does (full argon2id at 64 MiB cost). With the dummy verify, both
# paths take the same time (review item Sec-M1).
#
# The plaintext is never sent over the wire and the hash isn't a
# secret — its only purpose is to give `verify_password` something
# to chew on. Computed once at import to avoid paying the hash cost
# on every "no user" request.
_DUMMY_HASH = hash_password("bp_router-timing-equalization-dummy-secret")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post("/login", response_model=TokenPair)
async def login(req: LoginRequest, request: Request) -> TokenPair:
    state = request.app.state.bp
    settings = state.settings
    pool = state.db_pool

    async with pool.acquire() as conn:
        user = await queries.get_user_by_email(conn, req.email)
        # Timing-equalization (review item Sec-M1): on every failure
        # path that returns "invalid credentials", run argon2 verify
        # against a precomputed dummy hash so the response time looks
        # the same regardless of whether the email exists. Without
        # this, an attacker can enumerate accounts by measuring
        # ~5 ms (no user) vs ~50-100 ms (argon2 verify ran).
        if user is None or user.suspended_at is not None:
            verify_password(req.password, _DUMMY_HASH)
            await queries.append_audit_event(
                conn,
                actor_kind="user",
                actor_id=None,
                event="auth.login_failed",
                payload={"email": req.email, "reason": "no_user"},
            )
            raise HTTPException(status_code=401, detail="invalid credentials")

        if user.auth_kind != "password" or not user.auth_secret_hash:
            verify_password(req.password, _DUMMY_HASH)
            raise HTTPException(status_code=401, detail="invalid credentials")

        if not verify_password(req.password, user.auth_secret_hash):
            await queries.append_audit_event(
                conn,
                actor_kind="user",
                actor_id=user.user_id,
                event="auth.login_failed",
                payload={"reason": "bad_password"},
            )
            raise HTTPException(status_code=401, detail="invalid credentials")

        # TOTP would be enforced here; out of scope for the skeleton happy path.

        if needs_rehash(user.auth_secret_hash):
            from bp_router.security.passwords import hash_password  # noqa: PLC0415

            new_hash = hash_password(req.password)
            await conn.execute(
                "UPDATE users SET auth_secret_hash = $2 WHERE user_id = $1",
                user.user_id,
                new_hash,
            )

    access, expires_at, _jti = issue_session_token(
        user_id=user.user_id,
        level=user.level,
        secret=settings.jwt_secret.get_secret_value(),
        ttl_s=settings.session_jwt_ttl_s,
        key_version=settings.jwt_key_version,
        algorithm=settings.jwt_algorithm,
    )

    refresh = secrets.token_urlsafe(32)
    refresh_expires = _now() + timedelta(seconds=settings.refresh_token_ttl_s)

    async with pool.acquire() as conn:
        # Atomic refresh-token-insert + audit (review item DB-H1).
        # If the audit append fails, the refresh token MUST roll back
        # — otherwise we'd return a `TokenPair` whose refresh half was
        # issued without a matching audit row.
        async with conn.transaction():
            await queries.insert_refresh_token(
                conn,
                token_hash=_hash_refresh_token(refresh),
                user_id=user.user_id,
                expires_at=refresh_expires,
            )
            await queries.append_audit_event(
                conn,
                actor_kind="user",
                actor_id=user.user_id,
                event="auth.login_succeeded",
            )

    return TokenPair(
        access_token=access,
        refresh_token=refresh,
        expires_at=expires_at,
        level=user.level,
    )


@router.post("/refresh", response_model=TokenPair)
async def refresh(req: RefreshRequest, request: Request) -> TokenPair:
    state = request.app.state.bp
    settings = state.settings
    pool = state.db_pool

    new_refresh = secrets.token_urlsafe(32)

    async with pool.acquire() as conn:
        async with conn.transaction():
            user_id = await queries.consume_refresh_token(
                conn,
                token_hash=_hash_refresh_token(req.refresh_token),
                replaced_by=_hash_refresh_token(new_refresh),
            )
            if user_id is None:
                await queries.append_audit_event(
                    conn,
                    actor_kind="user",
                    actor_id=None,
                    event="auth.refresh_replayed",
                )
                raise HTTPException(status_code=401, detail="invalid refresh token")

            user = await queries.get_user_by_id(conn, user_id)
            if user is None or user.suspended_at is not None:
                raise HTTPException(status_code=401, detail="user inactive")

            new_expires = _now() + timedelta(seconds=settings.refresh_token_ttl_s)
            await queries.insert_refresh_token(
                conn,
                token_hash=_hash_refresh_token(new_refresh),
                user_id=user.user_id,
                expires_at=new_expires,
            )

    access, expires_at, _jti = issue_session_token(
        user_id=user.user_id,
        level=user.level,
        secret=settings.jwt_secret.get_secret_value(),
        ttl_s=settings.session_jwt_ttl_s,
        key_version=settings.jwt_key_version,
        algorithm=settings.jwt_algorithm,
    )

    return TokenPair(
        access_token=access,
        refresh_token=new_refresh,
        expires_at=expires_at,
        level=user.level,
    )


# ---------------------------------------------------------------------------
# Logout
# ---------------------------------------------------------------------------


class LogoutRequest(BaseModel):
    refresh_token: Optional[str] = None
    """Optional. When supplied, the corresponding refresh-token row is
    revoked so it cannot mint new access tokens. Without it, only the
    presented access token's `jti` is added to the Redis revocation
    set; refresh tokens for the user remain valid."""


@router.post("/logout", status_code=204)
async def logout(
    req: LogoutRequest,
    request: Request,
    principal: SessionPrincipal = Depends(require_authenticated),
) -> None:
    """Revoke the active session token. Optionally revoke a matching
    refresh token in the same call (the BFF / admin UI should pass it).

    Idempotent: a second logout with the same tokens is a no-op."""
    state = request.app.state.bp
    settings = state.settings

    # Revoke the access token via the Redis JTI set (no-op if Redis
    # isn't configured — single-worker deployments accept that the
    # access token stays valid until natural expiry).
    #
    # TTL = `max(remaining, session_jwt_ttl_s)` — defence-in-depth
    # (review item review4-L4). Keeps the entry revoked at LEAST
    # for the default TTL even when the token only had seconds
    # left. A future maintainer should NOT "fix" this to `min(...)`,
    # which would shrink the revocation window for almost-expired
    # tokens.
    if state.redis is not None:
        ttl_s = max(
            int((principal.expires_at - _now()).total_seconds()),
            settings.session_jwt_ttl_s,
        )
        await revoke_jti(state.redis, principal.jti, ttl_s=ttl_s)

    # Revoke the refresh token if supplied. Wrong-user / invalid /
    # already-used tokens silently no-op so logout is always 204.
    if req.refresh_token:
        async with state.db_pool.acquire() as conn:
            await queries.revoke_refresh_token(
                conn, _hash_refresh_token(req.refresh_token)
            )
            await queries.append_audit_event(
                conn,
                actor_kind="user",
                actor_id=principal.user_id,
                event="auth.logout",
                payload={"refresh_token_revoked": True},
            )
    else:
        async with state.db_pool.acquire() as conn:
            await queries.append_audit_event(
                conn,
                actor_kind="user",
                actor_id=principal.user_id,
                event="auth.logout",
                payload={"refresh_token_revoked": False},
            )


# ---------------------------------------------------------------------------
# Change password
# ---------------------------------------------------------------------------


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str = Field(min_length=8)


@router.post("/change-password", status_code=204)
async def change_password(
    req: ChangePasswordRequest,
    request: Request,
    principal: SessionPrincipal = Depends(require_authenticated),
) -> None:
    """Change the caller's own password.

    Requires the current password as a confirmation. On success:

      - All of the user's refresh tokens are deleted (every device
        is forced to re-login on next refresh).
      - The CURRENT access token's `jti` is added to the revocation
        set so it can't be reused after this call returns (review
        item Sec-M2). Tokens issued earlier on OTHER devices remain
        valid until natural expiry; a per-user epoch flag for
        global-logout-on-password-change is future work.
    """
    state = request.app.state.bp
    settings = state.settings
    pool = state.db_pool

    async with pool.acquire() as conn:
        user = await queries.get_user_by_id(conn, principal.user_id)
        if user is None:
            raise HTTPException(status_code=404, detail="user not found")
        if user.auth_kind != "password" or not user.auth_secret_hash:
            raise HTTPException(
                status_code=409,
                detail=f"cannot change password for auth_kind={user.auth_kind!r}",
            )
        if not verify_password(req.current_password, user.auth_secret_hash):
            await queries.append_audit_event(
                conn,
                actor_kind="user",
                actor_id=principal.user_id,
                event="auth.password_change_failed",
                payload={"reason": "bad_current_password"},
            )
            raise HTTPException(status_code=401, detail="invalid credentials")
        if req.current_password == req.new_password:
            raise HTTPException(
                status_code=400,
                detail="new password must differ from current password",
            )

        new_hash = hash_password(req.new_password)
        # Atomic password update + refresh-token wipe + audit (review
        # item DB-H1). All three changes commit together or none of
        # them does. The post-commit `revoke_jti` outside the
        # `pool.acquire()` block stays unchanged — it's deliberately
        # after-commit so a transaction abort doesn't strand the
        # caller's only token in the revocation set.
        async with conn.transaction():
            await conn.execute(
                "UPDATE users SET auth_secret_hash = $2 WHERE user_id = $1",
                principal.user_id,
                new_hash,
            )
            deleted = await queries.delete_user_refresh_tokens(
                conn, principal.user_id
            )
            await queries.append_audit_event(
                conn,
                actor_kind="user",
                actor_id=principal.user_id,
                event="auth.password_changed",
                payload={
                    "refresh_tokens_revoked": deleted,
                    # Intent only — the actual revoke happens
                    # post-commit (see below) and may fail. A
                    # follow-up `auth.password_change_revoke_jti`
                    # audit event records the real outcome so
                    # operators can tell "claimed" from "did"
                    # (review item M4).
                    "active_jti_revoke_attempted": state.redis is not None,
                },
            )

    # Revoke the active access token's jti AFTER the DB transaction
    # commits — if the password update fails partway through, we
    # don't want to have already invalidated the token. Best-effort
    # against Redis: single-worker deployments without Redis accept
    # that the current access token stays valid until natural expiry
    # (matches the same trade-off the `/logout` endpoint documents).
    #
    # TTL = `max(remaining, session_jwt_ttl_s)` — defence-in-depth
    # (review item review4-L4). Keeps the entry revoked at LEAST
    # for the default TTL even when the token only had seconds
    # left. A future maintainer should NOT "fix" this to `min(...)`.
    if state.redis is not None:
        ttl_s = max(
            int((principal.expires_at - _now()).total_seconds()),
            settings.session_jwt_ttl_s,
        )
        try:
            await revoke_jti(state.redis, principal.jti, ttl_s=ttl_s)
            revoke_outcome = "ok"
        except Exception as exc:
            # Best-effort: password change has already committed and
            # refresh tokens are wiped, so the worst case is that
            # the current access token stays valid until natural
            # expiry. Log so operators can investigate Redis health
            # (review item M4).
            logger.warning(
                "auth.password_changed.revoke_jti_failed",
                extra={
                    "event": "auth.password_changed.revoke_jti_failed",
                    "bp.user_id": principal.user_id,
                    "error": str(exc),
                },
            )
            revoke_outcome = f"failed:{type(exc).__name__}"

        # Follow-up audit so the trail records what actually
        # happened, not only the in-transaction intent. Wrapped in
        # its own try/except — failure to write this audit row must
        # not break the password-change response since the password
        # is already changed.
        try:
            async with pool.acquire() as conn2:
                await queries.append_audit_event(
                    conn2,
                    actor_kind="user",
                    actor_id=principal.user_id,
                    event="auth.password_change_revoke_jti",
                    payload={"outcome": revoke_outcome},
                )
        except Exception:
            logger.warning(
                "auth.password_change_revoke_jti.audit_failed",
                extra={
                    "event": "auth.password_change_revoke_jti.audit_failed",
                    "bp.user_id": principal.user_id,
                },
            )
