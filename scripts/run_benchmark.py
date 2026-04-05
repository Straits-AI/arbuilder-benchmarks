#!/usr/bin/env python3
"""CLI entry point for running benchmarks."""
import argparse
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))
from dotenv import load_dotenv

load_dotenv()

from harness.providers import LLMProvider
from harness.tools.arbuilder_defs import ARBUILDER_TOOL_DEFINITIONS
from harness.task_loader import load_tasks_from_dir
from evaluation.tool_match import evaluate_tool_selection
from evaluation.report import L1Report


def run_l1(model, api_key, tasks_dir, output_dir):
    provider = LLMProvider(model=model, api_key=api_key)
    tasks = load_tasks_from_dir(tasks_dir, layer="l1_tool_selection")
    if not tasks:
        print(f"No L1 tasks found in {tasks_dir}")
        return

    print(f"Running L1 benchmark: {len(tasks)} tasks with model {model}")
    print("-" * 60)

    report = L1Report(model=model)
    for i, task in enumerate(tasks):
        print(f"  [{i+1}/{len(tasks)}] {task.id}...", end=" ", flush=True)
        try:
            response = provider.chat(
                messages=[
                    {
                        "role": "system",
                        "content": "You are a coding agent. Use the available tools to help with the task. If no tool is needed, respond in text.",
                    },
                    {"role": "user", "content": task.prompt},
                ],
                tools=ARBUILDER_TOOL_DEFINITIONS,
                temperature=0,
            )
            result = evaluate_tool_selection(
                task.expected_tools,
                response.tool_calls,
                also_accept=task.also_accept if task.also_accept else None,
            )
            result.task_id = task.id
            result_dict = result.to_dict()
            result_dict["category"] = task.category
            result_dict["difficulty"] = task.difficulty
            result_dict["expected_tools_count"] = len(task.expected_tools)
            result_dict["actual_tools"] = [tc["name"] for tc in response.tool_calls]
            report.results.append(result_dict)
            print("PASS" if result.passed else "FAIL")
        except Exception as e:
            print(f"ERROR: {e}")
            report.results.append(
                {
                    "task_id": task.id,
                    "category": task.category,
                    "difficulty": task.difficulty,
                    "passed": False,
                    "error": str(e),
                    "tool_name_accuracy": 0,
                    "precision": 0,
                    "recall": 0,
                    "arg_completeness": 0,
                    "false_call": False,
                    "expected_tools_count": len(task.expected_tools),
                    "actual_tools": [],
                }
            )

    print("-" * 60)
    print(report.to_text())
    output_path = output_dir / f"l1_{model.replace('/', '_')}.json"
    report.save(output_path)
    print(f"\nResults saved to {output_path}")
    provider.close()


def main():
    parser = argparse.ArgumentParser(description="ARBuilder LLM Benchmark")
    parser.add_argument("--layer", choices=["l1", "l2", "l3"], required=True)
    parser.add_argument(
        "--model", required=True, help="Model ID (e.g., anthropic/claude-sonnet-4)"
    )
    parser.add_argument("--tasks-dir", default="tasks", help="Tasks directory")
    parser.add_argument("--output-dir", default="results", help="Output directory")
    parser.add_argument(
        "--api-key",
        default=None,
        help="OpenRouter API key (or OPENROUTER_API_KEY env)",
    )
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("Error: OPENROUTER_API_KEY required (--api-key or env var)")
        sys.exit(1)

    tasks_dir = Path(args.tasks_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.layer == "l1":
        run_l1(args.model, api_key, tasks_dir, output_dir)
    else:
        print(f"Layer {args.layer} not yet implemented")
        sys.exit(1)


if __name__ == "__main__":
    main()
