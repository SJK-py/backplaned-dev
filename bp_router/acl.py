"""bp_router.acl — Firewall-style ACL evaluator.

Single ordered rule list. Each rule is a 4-tuple:

    <effect>  <user_level>  <caller_pattern>  ->  <callee_pattern>

First-match-wins, default deny, self-call always denied.

See `docs/acl.md` for the full specification.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Iterable, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from bp_router.principals import (
    LEVEL_PATTERN,
    is_valid_level,
    level_satisfies_tier,
    tier_index,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Identifier grammars (mirror docs/acl.md §10)
# ---------------------------------------------------------------------------

AGENT_ID_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]{0,63}$")
GROUP_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_:.\-]{0,63}$")
CAPABILITY_PATTERN = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z0-9_]+)+$")
USER_LEVEL_RULE_PATTERN = re.compile(r"^(\*|admin|service|tier[0-9]+)$")


def is_valid_pattern(pattern: str) -> bool:
    """True iff `pattern` is one of `<group>/<cap>` or `@<agent_id>`,
    with `*` allowed in either half of the slash form."""
    if pattern.startswith("@"):
        return bool(AGENT_ID_PATTERN.match(pattern[1:]))
    if "/" not in pattern:
        return False
    group_part, _, cap_part = pattern.partition("/")
    if "/" in cap_part:
        return False  # only one slash allowed
    group_ok = group_part == "*" or bool(GROUP_NAME_PATTERN.match(group_part))
    cap_ok = cap_part == "*" or bool(CAPABILITY_PATTERN.match(cap_part))
    return group_ok and cap_ok


def is_valid_rule_user_level(s: str) -> bool:
    return bool(USER_LEVEL_RULE_PATTERN.match(s))


# ---------------------------------------------------------------------------
# Rule model
# ---------------------------------------------------------------------------


RuleEffect = Literal["allow", "deny"]


class Rule(BaseModel):
    """One firewall line. Validated end-to-end via the field validators
    below; any rule that survives parsing has legal grammar."""

    rule_id: Optional[str] = None
    """Server-assigned `rule_<token>`. Optional on insert."""

    ord: int = Field(ge=0)
    """Evaluation order. Lower wins."""

    name: Optional[str] = None
    description: Optional[str] = None
    effect: RuleEffect
    user_level: str
    caller_pattern: str
    callee_pattern: str

    @field_validator("user_level")
    @classmethod
    def _check_level(cls, v: str) -> str:
        if not is_valid_rule_user_level(v):
            raise ValueError(
                "user_level must be '*' or admin | service | tierN"
            )
        return v

    @field_validator("caller_pattern", "callee_pattern")
    @classmethod
    def _check_pattern(cls, v: str) -> str:
        if not is_valid_pattern(v):
            raise ValueError(
                "pattern must be '<group>/<cap>' or '@<agent_id>'; "
                "wildcards '*' allowed in either half of the slash form"
            )
        return v


# ---------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Decision:
    allow: bool
    rule_name: Optional[str]
    """Matched rule's `name`, or `<self>` / `<default>` for synthetic outcomes."""

    @classmethod
    def deny(cls, *, reason: str) -> "Decision":
        return cls(allow=False, rule_name=f"<{reason}>")

    @classmethod
    def allow_via(cls, rule: Rule) -> "Decision":
        return cls(allow=True, rule_name=rule.name or rule.rule_id or "<unnamed>")

    @classmethod
    def deny_via(cls, rule: Rule) -> "Decision":
        return cls(allow=False, rule_name=rule.name or rule.rule_id or "<unnamed>")


# ---------------------------------------------------------------------------
# Pattern matching
# ---------------------------------------------------------------------------


def _matches(pattern: str, agent_id: str, groups: Iterable[str], capabilities: Iterable[str]) -> bool:
    """Whether `pattern` matches the (agent_id, groups, capabilities) view."""
    if pattern.startswith("@"):
        return pattern[1:] == agent_id
    group_part, _, cap_part = pattern.partition("/")
    group_ok = group_part == "*" or group_part in groups
    cap_ok = cap_part == "*" or cap_part in capabilities
    return group_ok and cap_ok


def _user_level_satisfies(actual: str, rule_level: str) -> bool:
    """Rule says `tier1` ⇒ admit any session whose level ≤ tier1.
    `*` admits any. `admin` only admits `admin`."""
    if rule_level == "*":
        return True
    if rule_level in ("admin", "service"):
        return actual == rule_level
    # rule_level is tierN
    idx = tier_index(rule_level)
    if idx is None:
        return False
    return level_satisfies_tier(actual, idx)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _AgentView:
    """Minimal projection used by the matcher; either side of an evaluation."""

    agent_id: str
    groups: frozenset[str]
    capabilities: frozenset[str]


def _view(agent_id: str, groups: Iterable[str], capabilities: Iterable[str]) -> _AgentView:
    return _AgentView(
        agent_id=agent_id,
        groups=frozenset(groups),
        capabilities=frozenset(capabilities),
    )


@dataclass
class TraceStep:
    """One evaluation step recorded for the simulate endpoint."""

    rule_id: Optional[str]
    rule_name: Optional[str]
    matched: bool
    skipped_reason: Optional[str] = None  # "user_level" | "caller" | "callee" | None


def is_allowed(
    rules: list[Rule],
    *,
    caller: _AgentView,
    callee: _AgentView,
    user_level: str,
    trace: Optional[list[TraceStep]] = None,
) -> Decision:
    """Walk `rules` in order; return on first match, default deny.

    `trace`, if supplied, is appended-to for each rule considered —
    used by `/v1/admin/acl/rules/simulate`.
    """
    if caller.agent_id == callee.agent_id:
        if trace is not None:
            trace.append(TraceStep(None, "<self>", matched=True))
        return Decision.deny(reason="self_call")

    for rule in rules:
        if not _user_level_satisfies(user_level, rule.user_level):
            if trace is not None:
                trace.append(TraceStep(rule.rule_id, rule.name, False, "user_level"))
            continue
        if not _matches(rule.caller_pattern, caller.agent_id, caller.groups, caller.capabilities):
            if trace is not None:
                trace.append(TraceStep(rule.rule_id, rule.name, False, "caller"))
            continue
        if not _matches(rule.callee_pattern, callee.agent_id, callee.groups, callee.capabilities):
            if trace is not None:
                trace.append(TraceStep(rule.rule_id, rule.name, False, "callee"))
            continue
        if trace is not None:
            trace.append(TraceStep(rule.rule_id, rule.name, True))
        return Decision.allow_via(rule) if rule.effect == "allow" else Decision.deny_via(rule)

    return Decision.deny(reason="default")


# Convenience wrappers — the rest of the router code calls these rather than
# `is_allowed` directly so the _AgentView construction lives in one place.


def is_allowed_for(
    rules: list[Rule],
    *,
    caller_id: str,
    caller_groups: Iterable[str],
    caller_capabilities: Iterable[str],
    callee_id: str,
    callee_groups: Iterable[str],
    callee_capabilities: Iterable[str],
    user_level: str,
    trace: Optional[list[TraceStep]] = None,
) -> Decision:
    decision = is_allowed(
        rules,
        caller=_view(caller_id, caller_groups, caller_capabilities),
        callee=_view(callee_id, callee_groups, callee_capabilities),
        user_level=user_level,
        trace=trace,
    )
    _record_metric(decision)
    return decision


def compute_callable_user_levels(
    rules: list[Rule],
    *,
    caller_id: str,
    caller_groups: Iterable[str],
    caller_capabilities: Iterable[str],
    callee_id: str,
    callee_groups: Iterable[str],
    callee_capabilities: Iterable[str],
    deployment_levels: Iterable[str],
) -> list[str]:
    """Subset of `deployment_levels` for which calling callee is allowed.

    Used by Welcome-frame catalog construction so SDK callers can
    filter outbound tools by `ctx.user_level ∈ callable_user_levels`
    without re-evaluating rules.
    """
    caller_view = _view(caller_id, caller_groups, caller_capabilities)
    callee_view = _view(callee_id, callee_groups, callee_capabilities)
    return [
        lvl
        for lvl in deployment_levels
        if is_allowed(rules, caller=caller_view, callee=callee_view, user_level=lvl).allow
    ]


def is_visible(
    rules: list[Rule],
    *,
    caller_id: str,
    caller_groups: Iterable[str],
    caller_capabilities: Iterable[str],
    callee_id: str,
    callee_groups: Iterable[str],
    callee_capabilities: Iterable[str],
    deployment_levels: Iterable[str],
) -> bool:
    """Generous visibility — true if any deployment level admits the call."""
    return bool(
        compute_callable_user_levels(
            rules,
            caller_id=caller_id,
            caller_groups=caller_groups,
            caller_capabilities=caller_capabilities,
            callee_id=callee_id,
            callee_groups=callee_groups,
            callee_capabilities=callee_capabilities,
            deployment_levels=deployment_levels,
        )
    )


def deployment_levels(max_tier: int) -> list[str]:
    """`["admin", "service", "tier0", "tier1", ..., f"tier{max_tier}"]`."""
    if max_tier < 0:
        raise ValueError("max_tier must be non-negative")
    return ["admin", "service", *(f"tier{i}" for i in range(max_tier + 1))]


# ---------------------------------------------------------------------------
# Metric recording
# ---------------------------------------------------------------------------


def _record_metric(decision: Decision) -> None:
    """Record one ACL decision in the Prometheus counter.

    The `decision` label is hard-coded to "permission" because
    `is_allowed_for` (the only function that calls us) is invoked
    exclusively from `admit_task`. Catalog-construction probes use
    `is_allowed` directly to avoid flooding the counter with synthetic
    per-level decisions. If a future caller needs a "visibility"
    counter, lift this to a parameter.
    """
    try:
        from bp_router.observability.metrics import acl_decisions_total  # noqa: PLC0415

        if decision.rule_name == "<default>":
            effect = "default_deny"
        elif decision.rule_name == "<self_call>":
            effect = "self_deny"
        else:
            effect = "allow" if decision.allow else "deny"
        acl_decisions_total.labels(
            decision="permission",
            effect=effect,
            rule_name=decision.rule_name or "<unnamed>",
        ).inc()
    except Exception:  # noqa: BLE001
        logger.debug("acl metric record failed", exc_info=True)


# ---------------------------------------------------------------------------
# In-memory rule store
# ---------------------------------------------------------------------------


class RuleSet:
    """Hot-swappable list of rules sorted by `ord`."""

    def __init__(self, rules: list[Rule]) -> None:
        self._rules = sorted(rules, key=lambda r: r.ord)

    @property
    def rules(self) -> list[Rule]:
        return self._rules

    def replace(self, rules: list[Rule]) -> None:
        self._rules = sorted(rules, key=lambda r: r.ord)

    def __len__(self) -> int:
        return len(self._rules)


# Re-exports for callers that import from `bp_router.acl`.
__all__ = [
    "AGENT_ID_PATTERN",
    "CAPABILITY_PATTERN",
    "Decision",
    "GROUP_NAME_PATTERN",
    "LEVEL_PATTERN",
    "Rule",
    "RuleEffect",
    "RuleSet",
    "TraceStep",
    "compute_callable_user_levels",
    "deployment_levels",
    "is_allowed",
    "is_allowed_for",
    "is_valid_level",
    "is_valid_pattern",
    "is_valid_rule_user_level",
    "is_visible",
]
