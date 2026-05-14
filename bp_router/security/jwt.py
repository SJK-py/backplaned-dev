"""bp_router.security.jwt — JWT issuance, verification, and FastAPI deps.

See `docs/security.md` §3-5.
"""

from __future__ import annotations

import secrets as _secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Literal, Optional

import jwt as pyjwt
from fastapi import Depends, HTTPException, Request

from bp_router.principals import is_valid_level, level_satisfies_tier

ISSUER = "bp_router"


# ---------------------------------------------------------------------------
# Principal types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SessionPrincipal:
    """Decoded session JWT — what require_admin / require_tier yield."""

    user_id: str
    level: str  # admin | service | tierN  (see bp_router.principals)
    expires_at: datetime
    jti: str


@dataclass(frozen=True)
class AgentPrincipal:
    """Decoded agent JWT — used by the WebSocket Hello validator."""

    agent_id: str
    expires_at: datetime
    jti: str
    sdk_protocol_version: str


# ---------------------------------------------------------------------------
# Issuance
# ---------------------------------------------------------------------------


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _new_jti() -> str:
    return _secrets.token_urlsafe(16)


def issue_session_token(
    *,
    user_id: str,
    level: str,
    secret: str,
    ttl_s: int,
    key_version: int,
    algorithm: str = "HS256",
) -> tuple[str, datetime, str]:
    """Returns (token, expires_at, jti)."""
    if not is_valid_level(level):
        raise ValueError(f"invalid principal level: {level!r}")
    iat = _now()
    exp = iat + timedelta(seconds=ttl_s)
    jti = _new_jti()
    claims = {
        "iss": ISSUER,
        "sub": user_id,
        "iat": int(iat.timestamp()),
        "exp": int(exp.timestamp()),
        "kind": "session",
        "level": level,
        "kver": key_version,
        "jti": jti,
    }
    token = pyjwt.encode(claims, secret, algorithm=algorithm)
    return token, exp, jti


def issue_agent_token(
    *,
    agent_id: str,
    secret: str,
    ttl_s: int,
    key_version: int,
    protocol_version: str,
    algorithm: str = "HS256",
) -> tuple[str, datetime, str]:
    """Returns (token, expires_at, jti)."""
    iat = _now()
    exp = iat + timedelta(seconds=ttl_s)
    jti = _new_jti()
    claims = {
        "iss": ISSUER,
        "sub": agent_id,
        "iat": int(iat.timestamp()),
        "exp": int(exp.timestamp()),
        "kind": "agent",
        "ver": protocol_version,
        "kver": key_version,
        "jti": jti,
    }
    token = pyjwt.encode(claims, secret, algorithm=algorithm)
    return token, exp, jti


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


class TokenError(Exception):
    """Generic verification failure — message is safe to surface to callers."""


def verify_token(
    token: str,
    *,
    secret: str,
    expected_kind: Literal["session", "agent"],
    revoked_jti: Optional[set[str]] = None,
    key_version: int,
    algorithm: str = "HS256",
) -> dict[str, Any]:
    """Verify signature, expiry, kind claim, and (optionally) revocation.
    Returns claims.

    Raises TokenError on any verification failure. Callers should treat
    all such failures uniformly (e.g. "invalid token") to avoid
    information leaks.

    `revoked_jti` is supported for backward compatibility — callers
    that have a snapshot of revoked jti's pre-loaded can pass it here.
    Modern call sites use `await is_jti_revoked(redis, claims["jti"])`
    AFTER calling this function (review item Sec-M5) — that path does
    a single Redis EXISTS lookup against a per-jti key, instead of
    pre-loading the entire revocation set on every request and then
    discarding it.
    """
    try:
        claims = pyjwt.decode(
            token,
            secret,
            algorithms=[algorithm],
            issuer=ISSUER,
            options={"require": ["exp", "iat", "iss", "sub", "kind", "jti", "kver"]},
        )
    except pyjwt.ExpiredSignatureError as exc:
        raise TokenError("expired") from exc
    except pyjwt.InvalidTokenError as exc:
        raise TokenError(f"invalid: {exc}") from exc

    if claims.get("kind") != expected_kind:
        raise TokenError("wrong_kind")
    # `kver` shape isn't validated by pyjwt — only its presence is
    # ensured by `options={"require": [..., "kver"]}` above. A
    # malformed `kver` (string, dict, or anything non-numeric) would
    # crash `int(...)` with `ValueError`/`TypeError` and surface as
    # an opaque 500 with a stack trace exposing the JWT decode path.
    # Fail closed instead — same `TokenError("invalid")` surface as
    # any other malformed claim (review item review4-L2).
    try:
        kver = int(claims.get("kver", 0))
    except (ValueError, TypeError) as exc:
        raise TokenError("invalid") from exc
    if kver != key_version:
        raise TokenError("stale_key_version")
    if revoked_jti is not None and claims.get("jti") in revoked_jti:
        raise TokenError("revoked")
    return claims


def verify_agent_token(
    token: str,
    *,
    secret: str,
    revoked_jti: Optional[set[str]] = None,
    key_version: int,
    algorithm: str = "HS256",
) -> AgentPrincipal:
    """Specialised wrapper that returns an AgentPrincipal."""
    claims = verify_token(
        token,
        secret=secret,
        expected_kind="agent",
        revoked_jti=revoked_jti,
        key_version=key_version,
        algorithm=algorithm,
    )
    return AgentPrincipal(
        agent_id=claims["sub"],
        expires_at=datetime.fromtimestamp(claims["exp"], tz=timezone.utc),
        jti=claims["jti"],
        sdk_protocol_version=str(claims.get("ver", "1")),
    )


# ---------------------------------------------------------------------------
# FastAPI dependencies
# ---------------------------------------------------------------------------


async def _principal_from_request(request: Request) -> SessionPrincipal:
    auth = request.headers.get("authorization", "")
    if not auth.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    token = auth[len("bearer "):].strip()
    state = request.app.state.bp
    settings = state.settings
    try:
        claims = verify_token(
            token,
            secret=settings.jwt_secret.get_secret_value(),
            expected_kind="session",
            key_version=settings.jwt_key_version,
            algorithm=settings.jwt_algorithm,
        )
    except TokenError:
        raise HTTPException(status_code=401, detail="invalid token")
    # Revocation check uses per-jti EXISTS (review item Sec-M5).
    # Done AFTER verify_token so we don't pay the Redis lookup for
    # tokens that fail signature/expiry first — a malformed Bearer
    # header doesn't even hit Redis.
    if await is_jti_revoked(state.redis, claims["jti"]):
        raise HTTPException(status_code=401, detail="invalid token")
    level = claims.get("level")
    if not isinstance(level, str) or not is_valid_level(level):
        raise HTTPException(status_code=401, detail="invalid token")
    return SessionPrincipal(
        user_id=claims["sub"],
        level=level,
        expires_at=datetime.fromtimestamp(claims["exp"], tz=timezone.utc),
        jti=claims["jti"],
    )


async def require_authenticated(
    principal: SessionPrincipal = Depends(_principal_from_request),
) -> SessionPrincipal:
    """Any valid principal level. Use when the endpoint has no tier gate."""
    return principal


async def require_admin(
    principal: SessionPrincipal = Depends(_principal_from_request),
) -> SessionPrincipal:
    """Only `admin`. Service principals do NOT pass."""
    if principal.level != "admin":
        raise HTTPException(status_code=403, detail="admin only")
    return principal


async def require_service(
    principal: SessionPrincipal = Depends(_principal_from_request),
) -> SessionPrincipal:
    """Only `service`. Use for endpoints meant for automated principals."""
    if principal.level != "service":
        raise HTTPException(status_code=403, detail="service only")
    return principal


def require_tier(max_tier: int) -> Callable[..., Any]:
    """Dependency factory: admit admin, service, and tier0..tierN.

    Use as:

        @router.post(...)
        async def endpoint(
            principal: SessionPrincipal = Depends(require_tier(2)),
        ): ...

    `require_tier(N)` admits any principal whose tier index is ≤ N
    (tier0 most privileged, tierN least). Admin and service satisfy
    every ceiling.
    """
    if max_tier < 0:
        raise ValueError("max_tier must be non-negative")

    async def _dep(
        principal: SessionPrincipal = Depends(_principal_from_request),
    ) -> SessionPrincipal:
        if not level_satisfies_tier(principal.level, max_tier):
            raise HTTPException(
                status_code=403,
                detail=f"tier{max_tier} or stricter required",
            )
        return principal

    return _dep


# ---------------------------------------------------------------------------
# Revocation helpers
# ---------------------------------------------------------------------------


# Redis key prefix for revoked JTIs. Each jti gets its own key with
# TTL = the remaining JWT lifetime (review item Sec-M5). The previous
# implementation kept all jtis in a single SET with a sliding TTL on
# the WHOLE set — every new revocation bumped the TTL forward, so
# expired jtis (whose underlying JWT was past `exp` already) lingered
# in the set indefinitely under continuous traffic. Per-key with EX
# means each jti expires exactly when its JWT does.
_REVOKED_JTI_KEY_PREFIX = "router:revoked_jti:"


def _revoked_jti_key(jti: str) -> str:
    return f"{_REVOKED_JTI_KEY_PREFIX}{jti}"


async def revoke_jti(redis: Any, jti: str, *, ttl_s: int) -> None:
    """Mark a jti as revoked for the next `ttl_s` seconds. After that
    the underlying JWT's `exp` claim makes the token invalid anyway,
    so the revocation entry would be redundant — Redis evicts it
    automatically.

    Callers (logout, change-password) pass `ttl_s` = remaining JWT
    lifetime so the revocation only stays alive as long as the JWT
    itself could be replayed. No-op when Redis isn't configured;
    single-worker deployments accept that revocation is best-effort.
    """
    if redis is None:
        return
    # Per-key SET with EX. Atomic, no race with pipeline ordering,
    # automatically expires on time (review item Sec-M5).
    await redis.set(_revoked_jti_key(jti), "1", ex=ttl_s)


async def is_jti_revoked(redis: Any, jti: str) -> bool:
    """Single-jti revocation check. Returns False when Redis isn't
    configured (revocation unsupported in single-worker deploys).

    Replaces the previous "load every revoked jti into a set then
    check membership" pattern, which made every authenticated
    request pay an `SMEMBERS` round-trip whose result we
    immediately discarded. `EXISTS` on a per-key marker is one
    round-trip and one byte over the wire (review item Sec-M5).
    """
    if redis is None:
        return False
    out = await redis.exists(_revoked_jti_key(jti))
    return bool(out)
