"""bp_router.settings — Pydantic Settings, validated at startup.

See `docs/router/storage.md` §5 for the configuration spec.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import EmailStr, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Single source of router configuration.

    Loaded from environment variables prefixed `ROUTER_`. Values may
    reference secrets stored in a backend via the `secret_ref` resolver
    (`bp_router.security.secrets`). Fail-fast on missing/invalid values.
    """

    model_config = SettingsConfigDict(
        env_prefix="ROUTER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ------------------------------------------------------------------
    # Database / cache
    # ------------------------------------------------------------------

    # Numeric fields below carry per-field range bounds via
    # `Field(ge=..., le=...)` so misconfigurations fail fast at
    # startup rather than as runtime weirdness — `bind_port=70000`,
    # `db_pool_max_size=0`, `spawn_max_depth=-1` are all silently
    # accepted on a vanilla `Settings()`. Caught loudly here
    # (review item review4-L5).

    db_url: str
    """Postgres DSN, e.g. `postgresql://user:pass@host:5432/db`."""

    db_pool_min_size: int = Field(default=1, ge=1)
    db_pool_max_size: int = Field(default=10, ge=1, le=1000)
    db_statement_timeout_ms: int = Field(default=30_000, ge=1)

    redis_url: Optional[str] = None
    """Required for multi-worker deployments and any non-dev
    `deployment_env`. Single-worker dev may omit. Without Redis,
    JWT revocation (`bp_router.security.jwt.revoke_jti`) and the
    per-user admit-rate quota (`quota_admit_*`) silently fall
    back to per-process state — correct for single worker, a
    silent security/throughput foot-gun across replicas. The
    `_redis_required_in_non_dev` validator below rejects the
    misconfigured case at startup."""

    # ------------------------------------------------------------------
    # File storage backend
    # ------------------------------------------------------------------

    file_store: Literal["local", "s3", "gcs", "r2"] = "local"
    file_store_options: dict[str, Any] = Field(default_factory=dict)
    """Backend-specific options (bucket, region, endpoint, etc.)."""

    file_default_ttl_s: int = Field(default=604_800, ge=1)  # 7 days

    max_upload_bytes: int = Field(default=25 * 1024 * 1024, ge=1024)  # 25 MiB
    """Hard cap on a single upload to `/v1/files`. Enforced mid-stream
    so an attacker can't trickle gigabytes into RAM. Operators raise
    this for video / model-weight workloads; presigned-URL uploads are
    out of scope and have no router-side limit."""

    # ------------------------------------------------------------------
    # Network
    # ------------------------------------------------------------------

    bind_host: str = "0.0.0.0"
    bind_port: int = Field(default=8000, ge=1, le=65535)
    public_url: str
    """External base URL, e.g. `https://router.example.com`."""

    # ------------------------------------------------------------------
    # Auth / tokens
    # ------------------------------------------------------------------

    jwt_secret: SecretStr
    """Symmetric secret used for HS256 token signing. MUST be at least
    32 bytes (matches SHA-256 output / OWASP guidance for HMAC keys).
    Generate via `openssl rand -base64 32`. The `_jwt_secret_min_length`
    validator below rejects anything shorter at startup so a deploy
    with a placeholder value (`x`, `change-me`) fails loudly rather
    than running with a brute-forceable token signer."""

    jwt_algorithm: Literal["HS256"] = "HS256"
    """Token signing algorithm. EdDSA was previously listed but
    `jwt_secret: SecretStr` only carries a symmetric secret string —
    selecting EdDSA would either crash at startup (PyJWT rejecting
    the non-PEM secret) or sign with a non-key value (review item
    Sec-H2). Restore EdDSA only after wiring proper Ed25519 keypair
    parsing through a separate setting."""
    jwt_key_version: int = Field(default=1, ge=1)
    session_jwt_ttl_s: int = Field(default=900, ge=60)       # 15 min, ≥1m
    refresh_token_ttl_s: int = Field(default=86_400, ge=60)  # 24 h
    agent_token_ttl_s: int = Field(default=86_400, ge=60)    # 24 h

    # ------------------------------------------------------------------
    # First-admin bootstrap (upstream-bug #7)
    # ------------------------------------------------------------------
    #
    # `POST /v1/admin/users` requires `Depends(require_admin)` —
    # chicken-and-egg if no admin exists yet. These env vars let
    # operators seed the first admin on initial boot without
    # needing to write Python or hit the DB directly.
    #
    # Idempotent: only creates a new row when no user with this
    # email already exists. Safe to leave set across restarts —
    # a re-boot of an already-seeded deployment is a no-op (logs
    # `bootstrap_admin_exists`).
    #
    # Both must be set together; setting one without the other is
    # rejected at startup so a half-configured deployment fails
    # fast rather than silently skipping the seed.

    bootstrap_admin_email: Optional[EmailStr] = None
    """Email for the first admin user. Paired with
    `bootstrap_admin_password`. Both unset = no bootstrap (the
    operator is using a different mechanism).

    Validated as `EmailStr` (NOT plain `str`) — matches the
    `LoginRequest.email: EmailStr` validator on
    `POST /v1/auth/login`. Without this match, a deployment
    could bootstrap a row with an email that the auth endpoint
    later rejects (e.g. `.test` / `.example` TLDs flagged as
    "special-use" by `email-validator`), leaving an admin user
    in the DB who can never sign in. Test-drive finding."""

    bootstrap_admin_password: Optional[SecretStr] = None
    """Password for the first admin user. Hashed via
    `bp_router.security.passwords.hash_password` before being
    written to `users.auth_secret_hash`."""

    # ------------------------------------------------------------------
    # Protocol limits / runtime parameters
    # ------------------------------------------------------------------

    heartbeat_interval_ms: int = Field(default=20_000, ge=1000)
    max_payload_bytes: int = Field(default=1_048_576, ge=1024)
    per_socket_outbox_max: int = Field(default=256, ge=1)
    pending_ack_timeout_s: float = Field(default=30.0, gt=0.0)
    default_task_deadline_s: int = Field(default=300, ge=1)
    resume_window_s: int = Field(default=30, ge=0)
    """0 disables the resume window — every disconnect goes straight to
    `fail_inflight_for_agent`. Negative values would underflow the
    parked-entry expiry math, hence `ge=0`."""

    # `spawn_max_depth` has both a logical lower bound (must allow at
    # least one spawn) and an upper bound matching the
    # `_MAX_TASK_TREE_DEPTH = 64` ceiling in `bp_router.db.queries`
    # — anything above that would be silently capped by the recursive
    # CTE.
    spawn_max_depth: int = Field(default=16, ge=1, le=64)
    """Maximum ancestor-chain depth a single `peers.spawn(...)` may
    create. Without a cap, agent A spawning B spawning A → ... is
    unbounded and exhausts the connection pool, the WS outbox, and
    `tasks` rows under a runaway recursion bug or an adversarial
    agent topology (review item WS-H2). 16 covers every legitimate
    multi-step orchestration we've seen; bump per-deployment if a
    workflow genuinely needs deeper trees. Defense-in-depth bound:
    `_MAX_TASK_TREE_DEPTH = 64` in `bp_router.db.queries` is the
    hard ceiling on the recursive CTE itself, set well above this
    user-facing limit so a legitimate deep chain trips the typed
    `spawn_depth_exceeded` AdmitError before ever exercising the
    CTE bound."""

    # ------------------------------------------------------------------
    # Observability
    # ------------------------------------------------------------------

    otel_endpoint: Optional[str] = None
    otel_service_name: str = "bp_router"
    log_level: str = "INFO"

    deployment_env: Literal["dev", "staging", "prod"] = "dev"

    # ------------------------------------------------------------------
    # Admin web UI (bp_admin)
    # ------------------------------------------------------------------

    serve_admin_ui: bool = True
    """Mount bp_admin at /admin in this router process. Disable to run
    the admin UI as a separate process (set ROUTER_SERVE_ADMIN_UI=false
    and run `bp-admin` with ADMIN_ROUTER_URL pointing here)."""

    admin_session_secret: Optional[SecretStr] = None
    """Signs the admin UI's session cookie. Required when
    serve_admin_ui=True. Generate via `openssl rand -base64 32`."""

    # ------------------------------------------------------------------
    # ACL
    # ------------------------------------------------------------------

    acl_max_tier: int = Field(default=3, ge=0)
    """Highest tier index probed at catalog construction.
    `deployment_levels(max_tier)` = ["admin", "service", "tier0", …, f"tier{max_tier}"].
    Rules referencing tiers above this still validate, they just don't
    surface in the per-entry `callable_user_levels` projection."""

    admin_test_allow_act_as: bool = False
    """When True, `POST /v1/admin/tasks/test` accepts an
    `act_as_user_id` field that lets the admin send a test task on
    behalf of a different user (admit-time `user_level` reflects the
    impersonated user). Off by default — enable per deployment when
    you've thought through audit semantics for impersonated calls."""

    base_url_allowed_hosts: str = ""
    """Comma-separated allowlist of hostnames permitted in preset
    `base_url` fields, regardless of address class. Used to bypass the
    SSRF host blocklist for known private-VPC gateways (LiteLLM,
    Portkey, etc.). Hostnames are matched case-insensitively against
    the URL's hostname; IP literals must be repeated literally.
    Example: `gateway.internal,llm-proxy.svc.cluster.local`."""

    # ------------------------------------------------------------------
    # Quota enforcement (WS-H3)
    # ------------------------------------------------------------------
    #
    # Per-user admit-rate token bucket. Per-tier rate + burst dicts
    # follow the ACL user-level grammar (admin | service | tierN).
    # `None` = no cap; a deployment that wants no quota at all sets
    # every level to None (or leaves the dicts as defaults for admin /
    # service and overrides the tier rows).
    #
    # See `docs/design/quota-enforcement.md` §5. The dict-shaped fields
    # take overrides via env as JSON: e.g.
    # `ROUTER_QUOTA_ADMIT_RATE_PER_S='{"tier1": 5.0}'`.
    #
    # Default tier values are conservative starting points. Adjust per
    # deployment by measuring legitimate traffic and tuning above the
    # P99.

    quota_admit_rate_per_s: dict[str, Optional[float]] = Field(
        default_factory=lambda: {
            "admin": None,
            "service": None,
            "tier0": 100.0,
            "tier1": 20.0,
            "tier2": 5.0,
            "tier3": 1.0,
        }
    )
    """Per-tier per-second refill rate for the admit-time token bucket.
    `None` disables the cap for that tier. Bucket key is
    `quota:admit:{user_id}:{level}` so two users at the same tier
    don't share a bucket."""

    quota_admit_burst: dict[str, Optional[int]] = Field(
        default_factory=lambda: {
            "admin": None,
            "service": None,
            "tier0": 200,
            "tier1": 40,
            "tier2": 10,
            "tier3": 2,
        }
    )
    """Per-tier bucket capacity (and starting fill). Defaults to 2× the
    rate for ~2 s of burst capacity. `None` MUST be paired with
    `quota_admit_rate_per_s[level] = None` — a cap-without-rate or
    rate-without-cap is rejected at startup."""

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @field_validator("public_url")
    @classmethod
    def _public_url_must_be_absolute(cls, v: str) -> str:
        if not v.startswith(("http://", "https://")):
            raise ValueError("public_url must be an absolute URL")
        return v.rstrip("/")

    @field_validator("jwt_secret")
    @classmethod
    def _jwt_secret_min_length(cls, v: SecretStr) -> SecretStr:
        # OWASP recommends HMAC keys at least as long as the hash
        # output: HS256 = SHA-256 = 32 bytes. Reject placeholder /
        # truncated values at startup so a misconfigured deploy
        # fails loudly rather than running with a brute-forceable
        # signer (review item Sec-H3). Operators can generate a
        # compliant secret with `openssl rand -base64 32` (44 chars)
        # or a longer hex string.
        raw = v.get_secret_value() if v is not None else ""
        if len(raw.encode("utf-8")) < 32:
            raise ValueError(
                "jwt_secret must be at least 32 bytes "
                "(generate via `openssl rand -base64 32`)"
            )
        return v

    # Cross-field validator runs as `model_validator(mode="after")`
    # so the WHOLE model is populated before it executes. The previous
    # `field_validator` form depended on Pydantic's field-by-field
    # ordering: a field validated BEFORE the cross-referenced field
    # would see `info.data.get(...)` return None and silently pass —
    # exactly what should fail. See review item M-8.
    @model_validator(mode="after")
    def _admin_secret_required_when_mounted(self) -> "Settings":
        if self.serve_admin_ui and self.admin_session_secret is None:
            raise ValueError(
                "ROUTER_ADMIN_SESSION_SECRET must be set when serve_admin_ui=true"
            )
        return self

    @model_validator(mode="after")
    def _bootstrap_admin_pair_consistent(self) -> "Settings":
        # Both must be set together (upstream-bug #7). Setting one
        # without the other is almost always a misconfigured
        # deployment — fail fast rather than silently skipping
        # the seed at lifespan time.
        email_set = self.bootstrap_admin_email is not None
        pw_set = self.bootstrap_admin_password is not None
        if email_set != pw_set:
            raise ValueError(
                "ROUTER_BOOTSTRAP_ADMIN_EMAIL and "
                "ROUTER_BOOTSTRAP_ADMIN_PASSWORD must be set together "
                "(or both unset to skip the bootstrap step)"
            )
        return self

    @model_validator(mode="after")
    def _redis_required_in_non_dev(self) -> "Settings":
        # Multi-worker correctness: `revoke_jti` and the admit-quota
        # bucket silently no-op without Redis. In `dev` the operator
        # is presumably running a single worker and accepts that;
        # in `staging` / `prod` the silent fallback is a security and
        # throughput foot-gun (a logout on worker-1 doesn't propagate
        # to worker-2 until JWT expiry; the per-user rate cap is
        # per-process so the effective ceiling is N×worker-count).
        # Surfaced by the Redis-completeness audit.
        if self.deployment_env in ("staging", "prod") and self.redis_url is None:
            raise ValueError(
                "ROUTER_REDIS_URL is required when deployment_env="
                f"{self.deployment_env!r}. JWT revocation and the "
                "per-user admit-rate quota fall back to per-process "
                "state without Redis, which is incorrect across "
                "multiple workers (silent revocation bypass, "
                "fan-out of quota caps). Set ROUTER_REDIS_URL or "
                "switch ROUTER_DEPLOYMENT_ENV to 'dev'."
            )
        return self

    @model_validator(mode="after")
    def _quota_admit_rate_burst_paired(self) -> "Settings":
        # `None` means "no cap" — but only if BOTH the rate and burst
        # are None for that level. A `rate=20.0, burst=None` would
        # produce a divide-by-zero or a runaway bucket; a
        # `rate=None, burst=40` configures a bucket nothing refills.
        # Reject the inconsistent shapes at startup.
        rates = self.quota_admit_rate_per_s
        bursts = self.quota_admit_burst
        for level in set(rates) | set(bursts):
            r = rates.get(level)
            b = bursts.get(level)
            if (r is None) != (b is None):
                raise ValueError(
                    f"quota_admit_rate_per_s[{level!r}] and "
                    f"quota_admit_burst[{level!r}] must both be set "
                    "or both be None (got rate="
                    f"{r!r}, burst={b!r})"
                )
            if r is not None and r <= 0:
                raise ValueError(
                    f"quota_admit_rate_per_s[{level!r}] must be > 0, got {r}"
                )
            if b is not None and b <= 0:
                raise ValueError(
                    f"quota_admit_burst[{level!r}] must be > 0, got {b}"
                )
        return self

    @model_validator(mode="after")
    def _db_pool_bounds_consistent(self) -> "Settings":
        # Per-field `ge=1` already prevents either bound from being
        # below 1; this catches the cross-field case where min > max
        # (review item review4-L5). asyncpg would otherwise raise an
        # opaque error on the first `pool.acquire()` rather than at
        # startup.
        if self.db_pool_min_size > self.db_pool_max_size:
            raise ValueError(
                f"db_pool_min_size ({self.db_pool_min_size}) cannot exceed "
                f"db_pool_max_size ({self.db_pool_max_size})"
            )
        return self


def load_settings() -> Settings:
    """Resolve `Settings` from env. Call once at process startup."""
    return Settings()  # type: ignore[call-arg]
