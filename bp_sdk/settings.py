"""bp_sdk.settings — AgentConfig (env-driven)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AgentConfig(BaseSettings):
    """Per-process configuration for an external agent.

    Loaded from environment variables prefixed `AGENT_`. Embedded
    agents typically pass an `AgentConfig` constructed in Python
    instead of relying on env vars.
    """

    model_config = SettingsConfigDict(
        env_prefix="AGENT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    embedded: bool = False
    """When True, the agent runs in-process via InProcessTransport."""

    router_url: str = "ws://localhost:8000/v1/agent"
    """WebSocket URL for external agents."""

    state_dir: Path = Field(default_factory=lambda: Path("./agent_state"))
    """Directory for persisted credentials, inbox files, etc."""

    auth_token: Optional[str] = None
    """Bearer token. If absent at startup the SDK runs onboarding
    using `invitation_token`."""

    invitation_token: Optional[str] = None

    onboard_url: Optional[str] = None
    """HTTP base URL for onboarding (defaults derived from router_url)."""

    pending_results_timeout_s: float = 60.0
    pending_acks_timeout_s: float = 30.0
    progress_buffer_size: int = 256
    reconnect_initial_backoff_s: float = 0.5
    reconnect_max_backoff_s: float = 30.0

    # ------------------------------------------------------------------
    # Tunables previously hard-coded in the SDK (review item
    # gemini-readiness #8). Slow-network or high-churn deployments
    # can override these without forking the SDK.
    # ------------------------------------------------------------------

    recv_consecutive_failures_max: int = Field(default=16, ge=1)
    """Bail threshold for the dispatcher's recv-loop. After N
    consecutive parse / dispatch failures the SDK closes the socket
    and forces a reconnect via the supervisor (review item SDK-H1).
    Default 16 catches a stuck loop within ~1-2s of churn while
    being well above any legitimate transient. Raise for noisy
    networks; lower in tests to surface bugs faster."""

    pending_buffer_window_s: float = Field(default=5.0, gt=0.0)
    """Window for buffering early `resolve()` calls before the
    awaiting `register()` lands. The unavoidable race between the
    receive loop and the spawning coroutine; 5s comfortably covers
    a single round-trip even on slow networks. Lower for
    latency-sensitive tests; raise for very slow links."""

    pending_buffer_max_size: int = Field(default=1024, ge=1)
    """Hard cap on the early-resolve buffer. Safety net for the
    window before `start_reaper` runs and for churn that exceeds
    the reaper's 1-second tick rate. Oldest entry is evicted on
    overflow."""

    log_level: str = "INFO"


def load_agent_config() -> AgentConfig:
    return AgentConfig()  # type: ignore[call-arg]
