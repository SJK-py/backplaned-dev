"""bp_protocol.types — Common Pydantic models shared by router and SDK.

These models are protocol-stable: changes here are wire-breaking.
See `docs/sdk/core.md` and `docs/sdk/services.md` for the
agent-side API surface that consumes them.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator

AGENT_ID_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]{0,63}$")
"""Identifier grammar — see `docs/acl.md` §10."""

GROUP_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_:.\-]{0,63}$")
CAPABILITY_PATTERN = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z0-9_]+)+$")

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class TaskState(str, Enum):
    """Task state machine states. See `docs/router/state.md` §1."""

    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    WAITING_CHILDREN = "WAITING_CHILDREN"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMED_OUT = "TIMED_OUT"

    @property
    def is_terminal(self) -> bool:
        return self in {
            TaskState.SUCCEEDED,
            TaskState.FAILED,
            TaskState.CANCELLED,
            TaskState.TIMED_OUT,
        }


class TaskStatus(str, Enum):
    """Terminal task outcome reported on Result frames."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"


class TaskPriority(str, Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"


ProxyFileProtocol = Literal["router-proxy", "presigned", "localfile", "http"]


# ---------------------------------------------------------------------------
# ProxyFile
# ---------------------------------------------------------------------------


class ProxyFile(BaseModel):
    """Reference to a file managed by the router's pluggable storage backend.

    Agents pass `ProxyFile` objects to share files; the router may rewrite
    `protocol` and `path` between agents (e.g. converting a `localfile`
    produced by an embedded agent into a `presigned` URL for an external
    consumer).

    See `docs/router/storage.md` §2 for storage semantics.
    """

    path: str
    """Backend-resolvable path or URL."""

    protocol: ProxyFileProtocol
    """Transport protocol for this file reference."""

    key: Optional[str] = None
    """Optional access key issued by the router for one-shot fetch URLs."""

    sha256: Optional[str] = None
    """Content hash; required for content-addressed dedup on upload."""

    byte_size: Optional[int] = None
    """File size in bytes, when known."""

    mime_type: Optional[str] = None

    original_filename: Optional[str] = None
    """Preserved filename hint when path is opaque."""


# ---------------------------------------------------------------------------
# Agent metadata
# ---------------------------------------------------------------------------


class AgentInfo(BaseModel):
    """Identity an agent publishes to the router on registration.

    `groups` and `capabilities` are the only fields the ACL evaluator
    matches against (`docs/acl.md`). `accepts_schema` /
    `produces_schema` are JSON Schema fragments validated at the
    boundary before any handler runs.

    AgentInfo is frozen for the agent's WS lifespan; admins manage
    policy via the firewall rule list, not via per-agent edits.
    """

    agent_id: str
    """Stable globally-unique identifier. Constrained alphabet so it
    cannot collide with `/`, `*`, `@` in pattern syntax."""

    description: str
    """Human-readable, used in catalog entries."""

    groups: list[str] = Field(default_factory=list)
    """Group memberships. See `docs/acl.md` §10 for the grammar."""

    capabilities: list[str] = Field(default_factory=list)
    """Capabilities this agent provides. Dotted lowercase names."""

    accepts_schema: Optional[dict[str, Any]] = None
    """JSON Schema for `NewTask.payload`. Validated at admit time."""

    produces_schema: Optional[dict[str, Any]] = None
    """JSON Schema for `Result.output`."""

    documentation_url: Optional[str] = None
    """Optional URL to fetch the agent's full markdown docs.

    Validated to require an `http://` or `https://` scheme — the
    admin UI renders this verbatim into an `<a href>`, so a
    `javascript:` payload would be a stored XSS executed in
    admin-session context (review item H3 from the second-pass
    review). Refuse the bad shape at the protocol boundary so
    onboarded agents can't ship a malicious URL through to admin
    consumers."""

    hidden: bool = False
    """SDK convenience flag: suppress this agent from auto-generated
    LLM tool schemas. Does NOT affect ACL — a hidden agent is still
    callable if rules allow it."""

    @field_validator("agent_id")
    @classmethod
    def _agent_id_grammar(cls, v: str) -> str:
        if not AGENT_ID_PATTERN.match(v):
            raise ValueError(
                "agent_id must match [A-Za-z_][A-Za-z0-9_-]{0,63} — see docs/acl.md §10"
            )
        return v

    @field_validator("documentation_url")
    @classmethod
    def _documentation_url_scheme(cls, v: Optional[str]) -> Optional[str]:
        # Stored-XSS guard: the admin UI renders this into
        # `<a href="...">` without scheme inspection. Anything
        # other than `http(s)://` could be a `javascript:` /
        # `data:` / `vbscript:` payload that runs in admin context
        # when the docs link is clicked. Refuse upfront (review
        # item H3 from the second-pass review).
        if v is None or v == "":
            return v
        # Case-insensitive check on the scheme. We DON'T accept
        # protocol-relative `//host/...` URLs — those inherit the
        # current page's scheme but would be safe in `<a href>`
        # contexts; nonetheless the convention here is "explicit
        # absolute URL or nothing".
        lower = v.lower()
        if not (lower.startswith("http://") or lower.startswith("https://")):
            raise ValueError(
                "documentation_url must start with http:// or https:// "
                "(other schemes are XSS vectors when rendered in "
                "<a href>)"
            )
        return v

    @field_validator("groups")
    @classmethod
    def _group_grammar(cls, v: list[str]) -> list[str]:
        for g in v:
            if not GROUP_NAME_PATTERN.match(g):
                raise ValueError(
                    f"group {g!r} must match [a-z][a-z0-9_:.-]{{0,63}} — see docs/acl.md §10"
                )
        return v

    @field_validator("capabilities")
    @classmethod
    def _cap_grammar(cls, v: list[str]) -> list[str]:
        for c in v:
            if not CAPABILITY_PATTERN.match(c):
                raise ValueError(
                    f"capability {c!r} must match [a-z][a-z0-9_]*(.[a-z0-9_]+)+ — see docs/acl.md §10"
                )
        return v


# ---------------------------------------------------------------------------
# LLM payloads
# ---------------------------------------------------------------------------


class LLMData(BaseModel):
    """High-level LLM prompt container forwarded to LLM-backed agents."""

    prompt: str
    agent_instruction: Optional[str] = None
    context: Optional[str] = None


class LLMCall(BaseModel):
    """Low-level LLM inference request — full messages array.

    Used when an agent needs complete control over the conversation fed to
    the model (multi-turn tool calls, retrieval-augmented generation, etc.).
    """

    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] = Field(default_factory=list)
    tool_choice: Optional[Any] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    model_id: Optional[str] = None
    """Deployment-config alias (`default`, `fast`, `gemini-2.5`, ...)."""
    provider_options: Optional[dict[str, Any]] = None
    """Opaque blob forwarded to the provider client; used for native features."""


# ---------------------------------------------------------------------------
# Standard agent output
# ---------------------------------------------------------------------------


class AgentOutput(BaseModel):
    """Standardised return value produced by handlers.

    Either `content` or `files` (or both) should be populated.
    """

    content: Optional[str] = None
    files: list[ProxyFile] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    """Free-form additional output (token usage, citations, etc.)."""
