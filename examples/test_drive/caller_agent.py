"""Test-drive: caller agent that spawns the echo agent.

Receives `LLMData`, spawns a child task on `echo_agent` with the
same prompt, awaits the result, and returns a composed
`AgentOutput` proving the round-trip worked.

Run AFTER `echo_agent.py` is connected:

    AGENT_INVITATION_TOKEN=<token> \
    AGENT_ROUTER_URL=ws://127.0.0.1:8000/v1/agent \
    AGENT_STATE_DIR=/tmp/caller-agent-state \
        python examples/test_drive/caller_agent.py
"""

from __future__ import annotations

from bp_protocol.frames import ResultFrame
from bp_protocol.types import AgentInfo, AgentOutput, LLMData, TaskStatus
from bp_sdk import Agent, TaskContext


agent = Agent(
    info=AgentInfo(
        agent_id="caller_agent",
        description="Test-drive caller — spawns echo_agent and returns its result.",
        groups=["test_drive"],
        capabilities=["text.transform.uppercase"],
    ),
)


@agent.handler
async def handle_call(ctx: TaskContext, payload: LLMData) -> AgentOutput:
    # Spawn a child task on echo_agent. `wait=True` (default) blocks
    # until the child terminates; the return is the child's
    # ResultFrame.
    result: ResultFrame = await ctx.peers.spawn(
        "echo_agent",
        LLMData(prompt=payload.prompt),
        wait=True,
        timeout_s=30.0,
    )

    if result.status != TaskStatus.SUCCEEDED:
        return AgentOutput(
            content=f"echo_agent failed with status {result.status.value}",
        )

    echoed = (result.output.content if result.output else "") or ""
    return AgentOutput(
        content=f"caller_agent saw echo_agent return: {echoed!r}",
    )


if __name__ == "__main__":
    agent.run()
