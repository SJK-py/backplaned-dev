"""bp_router.principals — Single source of truth for the user-level grammar.

Every user is classified by exactly one `level`:

    admin         the only level that satisfies require_admin
    service       automated principal; equivalent to tier0 for require_tier
    tierN         human user at tier N (0 = most privileged, N = least)

Tier ordering matches the agent-tier convention used elsewhere in the
codebase (see `docs/acl.md` §3.4): lower number = more privileged.
`require_tier(N)` admits any level whose tier index is ≤ N, so e.g.
`require_tier(2)` accepts admin, service, tier0, tier1, tier2 and
rejects tier3+.
"""

from __future__ import annotations

import re
from typing import Optional

LEVEL_PATTERN = re.compile(r"^(admin|service|tier[0-9]+)$")
"""Regex enforced by the DB CHECK constraint and validators."""

_TIER_PATTERN = re.compile(r"^tier([0-9]+)$")


def is_valid_level(level: str) -> bool:
    return bool(LEVEL_PATTERN.match(level))


def tier_index(level: Optional[str]) -> Optional[int]:
    """Return the numeric tier used by `require_tier` and `tier_at_most`.

    Returns:
      -1 for `admin` / `service` (always satisfy any tier ceiling).
       N for `tierN`.
       None for unknown / invalid input.
    """
    if level in ("admin", "service"):
        return -1
    if not level:
        return None
    m = _TIER_PATTERN.match(level)
    if not m:
        return None
    return int(m.group(1))


def level_satisfies_tier(level: Optional[str], max_tier: int) -> bool:
    """Whether `level` passes `require_tier(max_tier)`."""
    idx = tier_index(level)
    return idx is not None and idx <= max_tier
