"""bp_sdk — Python SDK for writing agents against the bp_router.

See `docs/sdk/core.md` and `docs/sdk/services.md`.

The expected agent surface is small:

    from bp_sdk import Agent, TaskContext
    from bp_protocol import AgentInfo, AgentOutput, LLMData

    agent = Agent(info=AgentInfo(...))

    @agent.handler
    async def handle(ctx: TaskContext, payload: LLMData) -> AgentOutput:
        ...

    if __name__ == "__main__":
        agent.run()

LLM-side imports for agents that build their own messages, tools,
and stream consumers (review item gemini-readiness #6 — these
were previously importable only via the internal `bp_sdk.llm`
module path):

    from bp_sdk import (
        Message, ToolCall, ToolSpec,
        LlmResponse, LlmDelta, TokenUsage,
        StreamAccumulator,
        image_part,
        RetryPolicy,
    )
"""

from bp_sdk.agent import Agent
from bp_sdk.context import TaskContext
from bp_sdk.errors import (
    CancellationError,
    HandlerError,
    NotFoundError,
    PermissionError,
    UpstreamError,
    ValidationError,
)
from bp_sdk.llm import (
    LlmCallError,
    LlmDelta,
    LlmResponse,
    LlmServiceClient,
    Message,
    RetryPolicy,
    StreamAccumulator,
    TokenUsage,
    ToolCall,
    ToolSpec,
    image_part,
)
from bp_sdk.settings import AgentConfig, load_agent_config

__all__ = [
    "Agent",
    "AgentConfig",
    "CancellationError",
    "HandlerError",
    "LlmCallError",
    "LlmDelta",
    "LlmResponse",
    "LlmServiceClient",
    "Message",
    "NotFoundError",
    "PermissionError",
    "RetryPolicy",
    "StreamAccumulator",
    "TaskContext",
    "TokenUsage",
    "ToolCall",
    "ToolSpec",
    "UpstreamError",
    "ValidationError",
    "image_part",
    "load_agent_config",
]
