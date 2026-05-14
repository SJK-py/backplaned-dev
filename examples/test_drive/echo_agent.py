"""Test-drive: simple echo agent.

Receives a `LLMData` payload, returns the prompt uppercased as
`AgentOutput`. Used as the callee in `caller_agent.py`'s
`peers.spawn` round-trip.

Run with:

    AGENT_INVITATION_TOKEN=<token-from-POST-/v1/admin/invitations> \
    AGENT_ROUTER_URL=ws://127.0.0.1:8000/v1/agent \
    AGENT_STATE_DIR=/tmp/echo-agent-state \
        python examples/test_drive/echo_agent.py
"""

from __future__ import annotations

from bp_protocol.types import AgentInfo, AgentOutput, LLMData
from bp_sdk import Agent, TaskContext


agent = Agent(
    info=AgentInfo(
        agent_id="echo_agent",
        description="Test-drive echo agent — uppercases the prompt.",
        groups=["test_drive"],
        capabilities=["text.transform.uppercase"],
    ),
)


@agent.handler
async def handle_echo(ctx: TaskContext, payload: LLMData) -> AgentOutput:
    return AgentOutput(content=payload.prompt.upper())


if __name__ == "__main__":
    agent.run()
