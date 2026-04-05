from __future__ import annotations

import time

from harness.providers import LLMProvider
from harness.tools.registry import ToolRegistry
from harness.trajectory import Trajectory

SYSTEM_PROMPT = (
    "You are a coding agent with access to tools. "
    "Use the provided tools to complete the task.\n"
    "When you are done, respond with your final answer in text (no tool call).\n"
    "If a tool call fails, analyze the error and try a different approach."
)


class AgentHarness:
    """Minimal agentic coding loop that drives an LLM with tool use."""

    def __init__(
        self,
        provider: LLMProvider,
        registry: ToolRegistry,
        max_turns: int = 15,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:
        self.provider = provider
        self.registry = registry
        self.max_turns = max_turns
        self.system_prompt = system_prompt

    def run(
        self,
        task_id: str,
        prompt: str,
        mode: str,
        temperature: float = 0,
    ) -> Trajectory:
        """Run the agent loop. Returns a Trajectory with the full conversation."""
        trajectory = Trajectory(
            task_id=task_id,
            model=self.provider.model,
            mode=mode,
            start_time=time.time(),
        )

        messages: list[dict] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt},
        ]

        tool_definitions = self.registry.get_definitions()

        for _ in range(self.max_turns):
            response = self.provider.chat(
                messages,
                tools=tool_definitions,
                temperature=temperature,
            )

            # Log the assistant turn to trajectory
            trajectory.log_assistant(
                content=response.content,
                tool_calls=response.tool_calls,
                tokens=response.usage,
            )

            if response.has_tool_calls:
                # Append assistant message (OpenAI format) with tool_calls
                assistant_message: dict = {"role": "assistant", "content": response.content}
                # Build tool_calls in OpenAI wire format
                openai_tool_calls = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": _serialize_args(tc["args"]),
                        },
                    }
                    for tc in response.tool_calls
                ]
                assistant_message["tool_calls"] = openai_tool_calls
                messages.append(assistant_message)

                # Execute each tool call and feed results back
                for tc in response.tool_calls:
                    t_start = time.time()
                    try:
                        result = self.registry.execute(tc["name"], tc["args"])
                    except Exception as e:
                        result = f"Error: {e}"
                    latency_ms = (time.time() - t_start) * 1000

                    trajectory.log_tool_result(
                        tool_call_id=tc["id"],
                        content=result,
                        latency_ms=latency_ms,
                    )

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": result,
                        }
                    )
            else:
                # Text response — agent is done
                messages.append({"role": "assistant", "content": response.content})
                trajectory.finalize("completed")
                return trajectory

        # Loop exhausted without a text response
        trajectory.finalize("max_turns")
        return trajectory


def _serialize_args(args: dict) -> str:
    """Serialize tool call arguments to a JSON string (OpenAI wire format)."""
    import json

    return json.dumps(args)
