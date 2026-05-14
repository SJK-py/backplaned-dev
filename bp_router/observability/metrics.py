"""bp_router.observability.metrics — Prometheus metric registry.

See `docs/observability.md` §4 for the canonical metric set.
The registry is a module-level singleton so any subsystem can import
and increment without dependency injection.
"""

from __future__ import annotations

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)


# Module-level registry. Tests reset by replacing with a fresh
# CollectorRegistry and re-creating the metric handles.
REGISTRY = CollectorRegistry()


# ---------------------------------------------------------------------------
# Frame / WS
# ---------------------------------------------------------------------------

frames_total = Counter(
    "router_frames_total",
    "WebSocket frames sent or received, by direction/type.",
    # Deliberately NOT labelled by `agent_id` (review item H-5).
    # Agent IDs are caller-supplied and can be ephemeral (test
    # fleets, evicted-then-rejoined agents under new ids), so
    # adding the label creates an unbounded series count that the
    # Prometheus client never expires — RSS bloat, scrape size
    # bloat, query latency on /metrics. Per-agent rates aren't
    # actionable from /metrics anyway; observe via tracing/logs.
    # Mirrors the careful exclusion in `acl_decisions_total`,
    # `task_state_transitions_total`, `llm_calls_total` etc.
    ["direction", "type"],
    registry=REGISTRY,
)
frame_size_bytes = Histogram(
    "router_frame_size_bytes",
    "WebSocket frame size in bytes.",
    ["direction", "type"],
    buckets=(1024, 4096, 16384, 65536, 262144, 1_048_576),
    registry=REGISTRY,
)
ws_connected_agents = Gauge(
    "router_ws_connected_agents_count",
    "Currently connected agent sockets.",
    registry=REGISTRY,
)
ws_disconnects_total = Counter(
    "router_ws_disconnects_total",
    "Agent socket disconnects, by reason.",
    ["reason"],
    registry=REGISTRY,
)
ws_unknown_correlation_total = Counter(
    "router_ws_unknown_correlation_total",
    "Inbound frames whose ref_correlation_id is NOT in the socket's "
    "inflight_correlations set. Bounded cardinality (`frame_type` is "
    "an enum, deliberately no `agent_id` label). Sustained non-zero "
    "rate is operator-actionable: either a peer is sending bogus "
    "ref_correlation_ids (potential abuse), or our bookkeeping has "
    "desynced (potential bug). The drop itself is intentional "
    "(review item H2) — this metric just makes the rate visible. "
    "Review item L-1.",
    ["frame_type"],
    registry=REGISTRY,
)


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------

task_state_transitions_total = Counter(
    "router_task_state_transitions_total",
    "Task state transitions.",
    ["from", "to"],
    registry=REGISTRY,
)
task_duration_seconds = Histogram(
    "router_task_duration_seconds",
    "Task duration from creation to terminal state.",
    ["terminal_state"],
    registry=REGISTRY,
)
task_active_count = Gauge(
    "router_task_active_count",
    "Tasks currently in a non-terminal state.",
    ["state"],
    registry=REGISTRY,
)


# ---------------------------------------------------------------------------
# ACL / quotas
# ---------------------------------------------------------------------------

acl_decisions_total = Counter(
    "router_acl_decisions_total",
    "ACL evaluation outcomes.",
    ["decision", "effect", "rule_name"],
    registry=REGISTRY,
)
quota_exceeded_total = Counter(
    "router_quota_exceeded_total",
    "Quota check denials.",
    ["counter", "level"],
    registry=REGISTRY,
)


# ---------------------------------------------------------------------------
# DB / storage
# ---------------------------------------------------------------------------

db_query_duration_seconds = Histogram(
    "router_db_query_duration_seconds",
    "Time spent on a single DB query.",
    ["query"],
    registry=REGISTRY,
)
storage_bytes_total = Counter(
    "router_storage_bytes_total",
    "Bytes uploaded or downloaded by backend and operation.",
    ["backend", "op"],
    registry=REGISTRY,
)
storage_op_duration_seconds = Histogram(
    "router_storage_op_duration_seconds",
    "Time spent on a single storage operation.",
    ["backend", "op"],
    registry=REGISTRY,
)


# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------

llm_calls_total = Counter(
    "router_llm_calls_total",
    "LLM calls by model alias, provider, and status.",
    ["model", "provider", "status"],
    registry=REGISTRY,
)
llm_tokens_total = Counter(
    "router_llm_tokens_total",
    "LLM tokens consumed.",
    ["model", "direction"],
    registry=REGISTRY,
)
llm_cost_microusd_total = Counter(
    "router_llm_cost_microusd_total",
    "LLM cost in micro-USD.",
    ["model"],
    registry=REGISTRY,
)


# Fallback chain — observability for the retry/fallback machinery.
#
# `outcome` labels for `llm_fallback_attempts_total`:
#   `success`  — adapter call returned a result
#   `retry`    — adapter raised; another attempt at the same preset followed
#   `failed`   — adapter raised on the LAST attempt for this preset; chain
#                walks to fallback_preset (or exhausts if there's none)
#
# Together the three give per-preset health: success rate, retry pressure,
# fallback-trigger rate. Sum across `outcome` to get total attempts.
llm_fallback_attempts_total = Counter(
    "router_llm_fallback_attempts_total",
    "LLM call attempts within the retry/fallback wrapper.",
    ["preset", "outcome"],
    registry=REGISTRY,
)
# Increments once per request when the entire chain (root + every
# fallback target reached) failed. `root_preset` is what the caller
# asked for; the rest of the chain is implied by the in-memory map.
llm_fallback_chain_exhausted_total = Counter(
    "router_llm_fallback_chain_exhausted_total",
    "LLM calls where the full fallback chain failed.",
    ["root_preset"],
    registry=REGISTRY,
)
# Increments once per request when the call succeeds via a NON-root
# preset — i.e. the fallback chain saved the request. Useful for
# alerting on degraded primary providers.
llm_fallback_used_total = Counter(
    "router_llm_fallback_used_total",
    "LLM calls that succeeded via a fallback (not the requested preset).",
    ["root_preset", "winning_preset"],
    registry=REGISTRY,
)
# Increments when a mid-chain fallback target is silently skipped
# because the user's tier doesn't satisfy `min_user_level`. Only
# triggered for fallback targets — first-preset denials are surfaced
# to the caller as `preset_not_allowed` and don't increment this.
llm_fallback_skipped_tier_total = Counter(
    "router_llm_fallback_skipped_tier_total",
    "Fallback targets skipped because the caller's tier didn't satisfy min_user_level.",
    ["preset"],
    registry=REGISTRY,
)
# Increments on any preset_not_allowed denial — the caller's first
# requested preset failed the tier gate. Useful for capacity planning
# (admins can see which restricted presets are getting hit).
llm_tier_gate_denied_total = Counter(
    "router_llm_tier_gate_denied_total",
    "First-preset tier-gate denials surfaced as preset_not_allowed.",
    ["preset"],
    registry=REGISTRY,
)


# ---------------------------------------------------------------------------
# Setup / exposition
# ---------------------------------------------------------------------------


def configure_metrics() -> None:
    """No-op for now; the registry is populated at import time. Reserved
    for future setup (default labels, label allowlist enforcement)."""
    return None


def render_exposition() -> bytes:
    """Render the Prometheus text exposition for the /metrics endpoint."""
    return generate_latest(REGISTRY)
