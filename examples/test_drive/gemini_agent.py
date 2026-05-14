"""Test-drive: gemini agent that calls a real LLM through the router.

Receives `LLMData`, asks Gemini (via the router's `default` preset)
for a one-line haiku, and returns the model's response as
`AgentOutput`. Used to validate the LLM call path end-to-end.

Pre-reqs:
  - `GEMINI_API_KEY` in the router process's environment so the
    secrets resolver can expand `env://GEMINI_API_KEY` from the
    `default` preset's `api_key_ref`.
  - `google-genai>=1.14` in the router's venv (the
    `llm-gemini` extra in pyproject.toml).

Run AFTER the router is up and its env has the key:

    AGENT_INVITATION_TOKEN=<token> \\
    AGENT_ROUTER_URL=ws://127.0.0.1:8000/v1/agent \\
    AGENT_STATE_DIR=/tmp/gemini-agent-state \\
        python examples/test_drive/gemini_agent.py
"""

from __future__ import annotations

from bp_protocol.types import AgentInfo, AgentOutput, LLMData
from bp_sdk import Agent, TaskContext


agent = Agent(
    info=AgentInfo(
        agent_id="gemini_agent",
        description="Test-drive — relays a prompt to Gemini via the default preset.",
        groups=["test_drive"],
        capabilities=["text.generation"],
    ),
)


@agent.handler
async def handle(ctx: TaskContext, payload: LLMData) -> AgentOutput:
    # Don't cap `max_tokens` here. Gemini 2.5-flash (the `default`
    # preset's concrete_model) is a thinking model — `max_output_tokens`
    # is the BUDGET the model splits between thoughts and visible
    # output, not a cap on visible output alone. A small cap (e.g. 256)
    # gets eaten almost entirely by thoughts on creative prompts and
    # `finish_reason="length"` truncates the visible answer to a few
    # tokens. Leave it unset and let the provider apply its own
    # default; surface `thoughts_tokens` in metadata so callers can
    # see the split.
    response = await ctx.llm.generate(
        prompt=payload.prompt,
        preset="default",
    )
    return AgentOutput(
        content=response.text,
        metadata={
            "finish_reason": response.finish_reason,
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
            "thoughts_tokens": response.usage.thoughts_tokens,
        },
    )


if __name__ == "__main__":
    agent.run()
