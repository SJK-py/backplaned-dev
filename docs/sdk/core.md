# SDK — Core

> Part 1 of the agent SDK design. Covers the agent author surface,
> handler model, transport abstraction, frame dispatch, and lifecycle.
> See [`services.md`](./services.md) for the LLM service, file
> handling, progress, and worked examples.

## 1. Role and design philosophy

The SDK is the **only** code an agent author should need to write
against. Transport (HTTP vs. WebSocket), correlation, ack handling,
heartbeat, reconnection, embedded-vs-external dispatch, and ACL
plumbing all live below the SDK surface. Agent code looks the same
whether the agent runs in-process inside the router or as a separate
container in another datacenter.

Five rules govern the surface:

**S1. Handlers, not endpoints.** Agent authors register typed
coroutines. They never call FastAPI, never write `/receive`, never
touch sockets.

**S2. Typed inputs and outputs.** Every handler declares its accepted
input model and its output model. The SDK validates at the boundary
and raises typed errors before the handler runs.

**S3. One context object.** Every handler receives a `TaskContext`
that exposes everything it needs: cancel token, progress emitter,
file manager, LLM service, peer-call helpers, logger, trace context.
No globals, no singletons reachable from handler code.

**S4. Embedded vs. external is a deployment flag.** The agent author
writes `@agent.handler` once. A config switch decides whether the
agent runs inside the router process or stands up its own WebSocket
client.

**S5. Failures are values.** Handler exceptions become typed `Result`
frames with appropriate status codes. The SDK does not let a stray
exception bring down the agent loop.

## 2. Minimal agent

This is the entire surface required to run a working agent:

```python
from bp_protocol.types import AgentInfo, AgentOutput, LLMData
from bp_sdk import Agent, TaskContext

agent = Agent(
    info=AgentInfo(
        agent_id="echo",
        description="Echoes the prompt back, in uppercase.",
        groups=["rank2"],
        capabilities=["text.transform.uppercase"],
    ),
)

@agent.handler
async def handle(ctx: TaskContext, payload: LLMData) -> AgentOutput:
    return AgentOutput(content=payload.prompt.upper())

if __name__ == "__main__":
    agent.run()
```

That's it. Onboarding (first run only), reconnect, ack, heartbeat,
trace propagation, ACL hand-off, and graceful shutdown are all
handled by `agent.run()`.

The handler's input model is **inferred from the second positional
argument's type annotation** (`payload: LLMData` here). `AgentInfo`
itself carries identity only (`agent_id`, `description`, `groups`,
`capabilities`, `accepts_schema`, `produces_schema`,
`documentation_url`, `hidden`); the optional JSON-schema fields
validate `NewTask.payload` / `Result.output` at the boundary, but
the Python type that drives dispatch comes from the handler signature.

## 3. `Agent` object

The top-level entry point. One per process for external agents; one
per registered agent for embedded agents (multiple may co-exist in the
router process).

```python
class Agent:
    def __init__(
        self,
        info: AgentInfo,
        *,
        config: AgentConfig | None = None,
    ) -> None: ...

    def handler(
        self,
        fn: Callable[[TaskContext, In], Awaitable[Out]],
    ) -> Callable[..., Any]: ...

    def on_startup(self, fn: Callable[[], Awaitable[None]]) -> None: ...
    def on_shutdown(self, fn: Callable[[], Awaitable[None]]) -> None: ...

    def run(self) -> None: ...                    # blocking; for external
    async def run_async(self) -> None: ...        # for embedded
    async def aclose(self) -> None: ...
```

`AgentConfig` is loaded from env vars (`AGENT_*`) by default. Fields:
`embedded`, `router_url`, `state_dir`, `auth_token`, `invitation_token`,
`onboard_url`, `pending_results_timeout_s`, `pending_acks_timeout_s`,
`progress_buffer_size`, `reconnect_initial_backoff_s`,
`reconnect_max_backoff_s`, `log_level`. Same Pydantic Settings
pattern as the router.

A single `Agent` may register multiple handlers via `@agent.handler`,
keyed by their declared input model. Dispatch resolves by trying to
validate the inbound `NewTask.payload` against each registered
handler's input model and using the first that passes (see
`bp_sdk/dispatch.py:_resolve_handler_for`). An agent that handles
only one shape needs only one decorator.

## 4. `TaskContext`

The argument every handler receives. Stable surface; new fields are
additive across SDK versions.

```python
class TaskContext:
    task_id: str
    parent_task_id: str | None
    user_id: str
    user_level: str               # admin | service | tierN — used for tool filtering
    session_id: str
    trace_id: str
    span_id: str

    cancel_token: CancelToken
    log: logging.Logger           # pre-bound with trace_id / task_id / agent_id
    progress: ProgressEmitter
    files: ProxyFileManager
    llm: LlmServiceClient
    peers: PeerClient

    deadline: datetime | None
    extras: dict[str, Any]        # free-form; SDK plugins stash data here

    def child_span(self, name: str) -> AbstractContextManager: ...
    def metric(self, name: str, value: float, **labels: str) -> None: ...
```

- `cancel_token` is checked by the SDK in every `await` helper it
  exposes. Handler code that does its own loops should call
  `ctx.cancel_token.raise_if_cancelled()` periodically.
- `user_level` is the principal level of the session this task was
  admitted under (`admin | service | tierN`). The SDK's tool builder
  filters outbound LLM tool schemas by `callable_user_levels`
  against this value (see `services.md` §5).
- `log` is pre-bound with `trace_id`, `task_id`, `agent_id`. Every
  log line is automatically correlated.
- `progress` (`services.md` §3) emits `Progress` frames.
- `files` is the per-task `ProxyFileManager` (`services.md` §2),
  scoped to this task's inbox.
- `llm` (`services.md` §1) is the LLM service handle.
- `peers` (§7) lets a handler call other agents.

Construction is internal to the SDK; handlers never instantiate it.

## 5. Transport abstraction

A `Transport` is the layer between the framed protocol and the wire.
Two built-in implementations:

**`WebSocketTransport`** — for external agents. Maintains one
WebSocket to the router. On startup: dial, send `Hello`, await
`Welcome`. On shutdown: drain pending acks, send close. Reconnects
with exponential backoff (jittered) on transport errors. Resume token
(`protocol.md` §3.3) is offered automatically when reconnect occurs
within the resume window.

**`InProcessTransport`** — for embedded agents. Frames are passed via
asyncio `Queue` to the router's dispatch loop in the same process.
No serialization, no network. The router routes outbound frames to
the `InProcessTransport` of the destination embedded agent (or to
its WebSocket if external).

Both implement:

```python
class Transport(Protocol):
    async def send(self, frame: Frame) -> None: ...
    async def recv(self) -> Frame: ...
    async def close(self) -> None: ...
    def update_catalog(self, catalog: dict[str, dict[str, Any]]) -> None: ...
    @property
    def is_connected(self) -> bool: ...
```

`update_catalog` is called by the dispatcher when the router pushes
a `CatalogUpdate` frame; `WebSocketTransport` mutates the cached
`Welcome.available_destinations` in place, `InProcessTransport` is
a documented no-op.

Selection happens in `Agent.__init__` from `config.embedded`. Agent
code is unaware of which is in use.

## 6. Frame dispatch and correlation

The SDK runs three coroutines per agent:

1. **Receive loop** — `await transport.recv()`, classify by `type`,
   route to:
   - `NewTask` → handler invocation
   - `Result` for our pending peer calls → resolve correlated Future
   - `Cancel` → trigger cancel token on the matching task
   - `Progress` for our peer calls → forward to subscriber
   - `Ack` → resolve send-side Future
   - `Ping` → respond `Pong`
2. **Send queue drainer** — pulls frames from the agent's outbound
   queue, transmits, registers ack Futures with timeouts.
3. **Heartbeat** — sends `Ping` on idle, fails the socket on missed
   `Pong` (external transport only).

The SDK maintains a `_pending_acks: dict[correlation_id, Future]` and
a `_pending_results: dict[correlation_id, Future]`. The first holds
frame-level send acks; the second holds task-level outcomes for peer
calls. They are independent and time out independently.

Orphan entries (peer never replies, socket dropped before resume) are
reaped by a per-second sweep that fails expired Futures with a typed
error. Entries have per-key TTLs (`pending_acks_timeout_s`,
`pending_results_timeout_s` from `AgentConfig`); the maps are not
size-capped, so a misbehaving peer that never acks could in principle
grow them until the TTL fires. In practice the TTL is short (seconds
to a minute) so this is bounded by `arrival_rate × TTL`. Tighten by
shortening the TTLs if it ever matters.

## 7. Peer calls (`ctx.peers`)

How a handler invokes another agent.

```python
class PeerClient:
    async def spawn(
        self,
        destination_agent_id: str,
        payload: BaseModel,
        *,
        wait: bool = True,
        stream: bool = False,
        timeout_s: float | None = None,
        idempotency_key: str | None = None,
    ) -> ResultFrame | SpawnStream | str: ...

    async def delegate(
        self,
        destination_agent_id: str,
        payload: BaseModel,
        *,
        handoff_note: str | None = None,
    ) -> None: ...

    def visible(self, *, for_user_level: str | None = None) -> dict[str, dict[str, Any]]: ...
    async def find(self, capability: str) -> list[AgentInfo]: ...
    async def describe(self, agent_id: str) -> AgentInfo: ...
```

- `spawn` creates a child task. Three modes:
  - `wait=True, stream=False` (default): awaits the child `Result`.
  - `wait=True, stream=True`: returns a `SpawnStream` async-iterating
    over child `ProgressFrame`s; await `stream.result()` for the
    terminal frame.
  - `wait=False`: returns the assigned `task_id` and the parent task
    transitions to `WAITING_CHILDREN` until the result arrives via
    the receive loop.
- `delegate` hands the current task to another agent. The current
  handler should return after delegating; the SDK suppresses the
  default `Result` so the delegated agent is the one to terminate the
  task.
- `visible` returns the cached catalog from the last `Welcome` /
  `CatalogUpdate`, filtered by `callable_user_levels` against the
  active task's user level by default. Pass `for_user_level=None` to
  bypass the filter (e.g. for admin tooling).
- `find` and `describe` consult `visible()` and so inherit its
  filtering. See [`../acl.md`](../acl.md) §7 for the catalog format.

## 8. Lifecycle

```
   process start
        │
        ├── Agent.__init__         (load AgentConfig, build transport)
        │
        ├── on_startup hooks       (user code)
        │
        ├── transport.connect      (WS dial + Hello, or in-process attach)
        │
        ├── receive / send / hb    (concurrent)
        │
        │   … steady state …
        │
        ├── shutdown signal        (SIGTERM / agent.aclose)
        │
        ├── stop accepting NewTask
        ├── drain in-flight handlers
        │   (each gets its cancel_token tripped after grace_s; default 30)
        │
        ├── on_shutdown hooks
        │
        └── transport.close
```

The SDK installs a SIGTERM/SIGINT handler that enters graceful
shutdown. Embedded agents inherit the router's lifespan and shut down
when the router does.

## 9. Onboarding

External agents handle first-run onboarding automatically:

```python
agent.run()  # if no auth_token in AgentConfig:
             #   prompt for invitation_token via env or stdin,
             #   POST /v1/onboard, persist auth_token to disk,
             #   then proceed to connect.
```

Token persistence path is `${AGENT_STATE_DIR}/credentials.json`,
permissions `0600`. Refresh is automatic via
`POST /v1/agent/refresh-token` before expiry.

Embedded agents skip onboarding — the router registers them at
import time using a deployment-trusted in-process credential.

## 10. Errors

Three layers of failure, distinguished:

- **Validation errors** — input doesn't match the handler's accepted
  model. SDK responds with `Result{status:"failed", status_code:400}`
  before invoking the handler.
- **Handler errors** — exception inside user code. SDK catches,
  logs with traceback, responds with
  `Result{status:"failed", status_code:500, error:{...}}`. The agent
  loop continues.
- **Transport errors** — socket dropped, ack timeout, etc. SDK
  triggers reconnect; pending peer calls are failed with
  `transport_error`.

The SDK exposes typed exceptions agent code may raise to control
status codes:

```python
class HandlerError(Exception): status_code = 500
class ValidationError(HandlerError): status_code = 400
class PermissionError(HandlerError): status_code = 403
class NotFoundError(HandlerError): status_code = 404
class CancellationError(HandlerError): status_code = 499
class UpstreamError(HandlerError): status_code = 502
```

Anything that's not one of these is logged at ERROR and surfaces as
`status_code=500`.
