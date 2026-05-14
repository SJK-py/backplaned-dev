# Router — Task State, Users, ACL

> Part 2 of the router design. Covers the task state machine, the
> multi-user model (users, sessions, quotas, RBAC), and the
> firewall-style ACL that replaces today's group allowlist. The full
> ACL grammar lives in [`../acl.md`](../acl.md); this document only
> covers the multi-user pieces. See [`protocol.md`](./protocol.md)
> for wire framing and [`storage.md`](./storage.md) for persistence
> and HTTP API.

## 1. Task state machine

Today's router tracks task state implicitly across columns and timeouts.
The rewrite makes it explicit: a small enum, enforced transitions, one
function that performs every transition.

### 1.1 States

```
                ┌──────────┐
                │  QUEUED  │  task row created, not yet sent to agent
                └────┬─────┘
                     │ dispatch
                     ▼
                ┌──────────┐
                │ RUNNING  │  agent acked the NewTask frame
                └────┬─────┘
                     │ spawn / delegate
                     ▼
            ┌────────────────────┐
            │ WAITING_CHILDREN   │  awaiting subtask Result(s)
            └────┬───────────────┘
                 │ all children resolved
                 ▼
                ┌──────────┐
                │ RUNNING  │  (re-entry; one task may flip
                └────┬─────┘    several times)
                     │
        ┌────────────┴────────────┬─────────────┬───────────────┐
        ▼                         ▼             ▼               ▼
   ┌──────────┐             ┌──────────┐  ┌───────────┐  ┌──────────────┐
   │SUCCEEDED │             │ FAILED   │  │ CANCELLED │  │ TIMED_OUT    │
   └──────────┘             └──────────┘  └───────────┘  └──────────────┘
        (terminal — no transitions out of any of these)
```

`SUCCEEDED`, `FAILED`, `CANCELLED`, `TIMED_OUT` are terminal. Once a
row enters a terminal state, only `updated_at` may change.

### 1.2 Allowed transitions

Encoded as a static table on the router, validated on every transition:

| From               | To                                              |
| ------------------ | ----------------------------------------------- |
| `QUEUED`           | `RUNNING`, `FAILED`, `CANCELLED`, `TIMED_OUT`   |
| `RUNNING`          | `WAITING_CHILDREN`, `SUCCEEDED`, `FAILED`, `CANCELLED`, `TIMED_OUT` |
| `WAITING_CHILDREN` | `RUNNING`, `FAILED`, `CANCELLED`, `TIMED_OUT`   |
| terminal           | _(none)_                                        |

Any other transition is a programming error and raises a typed exception
that fails the task with `internal_error`.

### 1.3 Transition function

A single coroutine `task_transition(task_id, new_state, *, reason, conn)`
is the only code path that mutates `tasks.state`. It:

1. Begins a transaction.
2. Reads the current state with `SELECT ... FOR UPDATE` (Postgres) or
   `BEGIN IMMEDIATE` (aiosqlite).
3. Validates the transition against the allowed table.
4. Updates `state`, `updated_at`, and writes a row to `task_events`
   (audit log, see [`storage.md`](./storage.md)).
5. Commits.
6. Emits an OpenTelemetry span event and a Prometheus counter increment.

No other code may write to `tasks.state` directly. Linted at CI via a
grep rule.

### 1.4 Cancellation propagation

`Cancel` on task `T` causes:

1. `T` transitions to `CANCELLED` (if not already terminal).
2. All descendants of `T` (resolved via `parent_task_id` traversal) are
   transitioned to `CANCELLED` and a `Cancel` frame is forwarded to
   their assigned agents.
3. The agent SDK's handler for the cancelled task receives a
   `CancellationError` from its `await` points (see `sdk.md`).

Cancellation is best-effort: a tight CPU loop in an agent will not be
preempted. Agents that run long-running work must check
`ctx.cancel_token` periodically; the SDK enforces this in
streaming/iterating helpers.

### 1.5 Timeouts

Two layers:

- **Per-frame ack timeout** (default 30s, see `protocol.md` §4.1) —
  in-memory Future, fires `failed/ack_timeout`.
- **Per-task deadline** — optional `deadline` field on `NewTask`. The
  `timeout_sweep` background loop scans for tasks whose deadline has
  passed and transitions them to `TIMED_OUT`, emitting a `Cancel`
  frame to the assigned agent.

Default per-task deadline is provided by deployment config (e.g. 5
minutes for normal priority, 30 minutes for low priority).

## 2. Multi-user model

The current stack treats `user_id` as a string buried in the task
payload. The rewrite promotes it to a first-class top-level field on
every frame and every database row.

### 2.1 Entities

**`User`** — a registered human (or service principal). Identified by a
stable `user_id`. Owns sessions, tasks, files, quotas. Carries a
`level` (see §2.4) and an `auth` record (password hash for human
users, API key for service principals).

**`Session`** — a coherent unit of conversational/task continuity for a
single user. One user may have many concurrent sessions (different
chats, different projects). All tasks spawned within a session share a
`session_id`; agents may use this to scope memory.

**`Task`** — as before, but now `tasks` carries `(user_id, session_id)`
as indexed columns. Cross-user task access is blocked at the query
layer; cross-session is permitted but never default.

**`File`** — ProxyFile records carry `(user_id, session_id, task_id)`.
Default visibility is "owner only," with explicit sharing primitives
(see [`storage.md`](./storage.md)).

### 2.2 Session lifecycle

Sessions are explicitly opened and closed via the router HTTP API
(`POST /v1/sessions`, `DELETE /v1/sessions/{id}`). A session is a
container — closing one terminates any in-flight tasks tagged to it
(transition to `CANCELLED` with reason `session_closed`) and stamps
`closed_at`. The row is preserved indefinitely after close so audit
history stays reachable.

The Tier-0 orchestrator agent typically opens a session per
user-conversation; specialised flows (e.g. a webhook-driven cron
agent) may open ephemeral sessions per fired event.

**Pair-consistency at admit.** Every `NewTask` admitted by the
router runs an extra check: the `(user_id, session_id)` on the frame
must point at a real session row owned by that user, and the session
must still be open. The two failure modes surface as
`AdmitError("session_unknown")` (no row, or wrong owner) and
`AdmitError("session_closed")` (`closed_at` set). Agents should treat
`session_closed` as a signal to drop their cached state and let the
BFF open a fresh session.

**No agent-facing session-open path today.** Sessions are created
only by clients holding a session JWT (end-user / BFF / admin). An
agent that needs a session must have its calling BFF pre-open one,
or — for webhook / cron flows — have the scheduling infrastructure
play the BFF role. A future `POST /v1/agent/sessions` with agent-JWT
auth could close this gap; deferred until a real use case shows up.

**Soft-close, no GC for user sessions.** User sessions never
auto-expire and are never hard-deleted by the public API. A narrow
GC loop (`tasks.session_gc_loop`, runs hourly) hard-deletes only
admin-test sessions (`metadata->>'kind' = 'admin_test'`) older than
`ROUTER_SESSION_GC_TEST_RETENTION_DAYS` (default 30) when no tasks
still reference them. User sessions accrue indefinitely.

### 2.3 Quotas and budgets — planned

**Status: not yet implemented.** No counters table, no enforcement
hooks. The shape below is the target; until that ships, deployments
have no router-side quota enforcement and must rely on upstream
(BFF, provider) limits.

Every user will carry quota counters tracked in Postgres (or a
Redis cache for hot-path checks):

| Counter              | Window       | Default              | Enforced where                     |
| -------------------- | ------------ | -------------------- | ---------------------------------- |
| `tasks_started`      | per day      | 1 000                | router on `NewTask` admit          |
| `tasks_concurrent`   | live         | 10                   | router on `NewTask` admit          |
| `llm_input_tokens`   | per day      | 1 000 000            | LLM service on call                |
| `llm_output_tokens`  | per day      | 250 000              | LLM service on call                |
| `provider_cost_usd`  | per month    | per-tier-default     | LLM service on call                |
| `file_storage_bytes` | live         | 1 GiB                | ProxyFile upload                   |

Quota enforcement happens at the latest possible point so that a
declined task does not consume downstream budget. Exceeding a quota
returns `Error{code:"quota_exceeded", retryable: false}` with a
`retry_after` hint in metadata.

### 2.4 RBAC — principal levels

Every user is classified by exactly one `level`. The schema is fixed;
deployments may add as many `tierN` values as they like, but the three
non-tier kinds are reserved.

| Level     | Meaning                                                                              |
| --------- | ------------------------------------------------------------------------------------ |
| `admin`   | The only level that satisfies `require_admin`. Manages users, agents, ACL, audit.    |
| `service` | Automated principal. Equivalent to `tier0` for `require_tier(N)`; not `admin`.       |
| `tierN`   | Human user at tier `N`. **`tier0` is most privileged; `tierN` is least** (matches the agent-tier convention in `docs/acl.md` §3.4). |

Tier ordering is "lower number = more privileged." `require_tier(N)`
admits any level whose tier index is `≤ N`, so `require_tier(2)`
accepts `admin`, `service`, `tier0`, `tier1`, `tier2` and rejects
`tier3+`. `admin` and `service` always satisfy any tier ceiling.

Enforcement primitives (FastAPI deps in `bp_router.security.jwt`):

| Dependency             | Admits                                              |
| ---------------------- | --------------------------------------------------- |
| `require_admin`        | `admin` only                                        |
| `require_service`      | `service` only                                      |
| `require_tier(N)`      | `admin`, `service`, `tier0` … `tierN`               |
| `require_authenticated`| any valid level (no tier gate)                      |

Level is enforced at the router HTTP edge (admin endpoints take
`require_admin`; user-facing endpoints take `require_authenticated`
or `require_tier(N)`) and surfaces in the session JWT as the `level`
claim. The ACL evaluator receives it as the `user_level` argument
to `is_allowed_for(...)` on every `NewTask` admit and matches it
against the rule list's `user_level` field (see [`../acl.md`](../acl.md)).

### 2.5 Per-user agent visibility

Agents may be gated per user level via ACL rules. To make
`@image_generator` callable only by `tier1` and stricter, write
two rules — a deny above an allow:

```
ord  effect  user_level  caller    callee
1    allow   tier1       */*   ->  @image_generator
2    deny    *           */*   ->  @image_generator
```

(Or use the `simulate` admin endpoint to verify intent — see
`acl.md` §12.) Permission is re-evaluated on every `NewTask` admit
against the live rule list, so admin edits take effect immediately.
Catalog projection (visibility) is best-effort: an agent's cached
catalog refreshes when the router pushes a `CatalogUpdate` frame
on rule mutation (`acl.md` §8.1).

## 3. Access control

Agent → agent visibility and permission are governed by an ordered
firewall-style rule list. Each rule is a 4-tuple
`(effect, user_level, caller_pattern, callee_pattern)` evaluated
top-to-bottom; first match wins, default deny. The same rule list
covers both the catalog projection in `Welcome.available_destinations`
and the permission check at `NewTask` admit.

`AgentInfo` carries identity only (`groups`, `capabilities`,
`agent_id`); the rule list is admin-managed via
`/v1/admin/acl/rules`.

Full grammar, evaluation algorithm, schema, admin API, observability,
and worked examples are in [`acl.md`](../acl.md).

