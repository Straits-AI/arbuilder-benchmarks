from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Trajectory:
    """Records the full conversation trajectory for a benchmark run."""

    task_id: str
    model: str
    mode: str
    start_time: float
    turns: list[dict] = field(default_factory=list)
    outcome: str = "incomplete"
    end_time: float | None = None

    # ------------------------------------------------------------------
    # Mutation helpers
    # ------------------------------------------------------------------

    def log_assistant(
        self,
        content: str,
        tool_calls: list[dict],
        tokens: dict,
    ) -> None:
        """Append an assistant turn to the trajectory."""
        self.turns.append(
            {
                "role": "assistant",
                "content": content,
                "tool_calls": tool_calls,
                "tokens": tokens,
                "timestamp": time.time(),
            }
        )

    def log_tool_result(
        self,
        tool_call_id: str,
        content: str,
        latency_ms: float,
    ) -> None:
        """Append a tool-result turn to the trajectory."""
        self.turns.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": content,
                "latency_ms": latency_ms,
                "timestamp": time.time(),
            }
        )

    def finalize(self, outcome: str) -> None:
        """Set the outcome and record the end time."""
        self.outcome = outcome
        self.end_time = time.time()

    # ------------------------------------------------------------------
    # Computed properties
    # ------------------------------------------------------------------

    @property
    def total_tokens(self) -> int:
        """Sum of total_tokens across all assistant turns."""
        return sum(
            t["tokens"].get("total_tokens", 0)
            for t in self.turns
            if t["role"] == "assistant"
        )

    @property
    def total_latency_ms(self) -> float:
        """Wall-clock duration in milliseconds (requires finalize to have been called)."""
        if self.end_time is None:
            return 0.0
        return (self.end_time - self.start_time) * 1000

    @property
    def num_turns(self) -> int:
        """Number of assistant turns."""
        return sum(1 for t in self.turns if t["role"] == "assistant")

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Return a JSON-serialisable representation of the trajectory."""
        return {
            "task_id": self.task_id,
            "model": self.model,
            "mode": self.mode,
            "turns": self.turns,
            "total_tokens": self.total_tokens,
            "total_latency_ms": self.total_latency_ms,
            "num_turns": self.num_turns,
            "outcome": self.outcome,
        }

    def save(self, path: Path) -> None:
        """Write the trajectory as JSON to *path*, creating parent directories."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
