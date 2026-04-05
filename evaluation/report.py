from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import json
from typing import List


@dataclass
class L1Report:
    model: str
    results: list[dict] = field(default_factory=list)

    @property
    def overall_accuracy(self) -> float:
        """Fraction of results where passed=True."""
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if r["passed"]) / len(self.results)

    @property
    def by_category(self) -> dict[str, float]:
        """Accuracy per category."""
        cats = defaultdict(list)
        for r in self.results:
            cats[r.get("category", "unknown")].append(r["passed"])
        return {cat: sum(v) / len(v) for cat, v in cats.items()}

    @property
    def avg_precision(self) -> float:
        vals = [r["precision"] for r in self.results if r.get("precision") is not None]
        return sum(vals) / len(vals) if vals else 0.0

    @property
    def avg_recall(self) -> float:
        vals = [r["recall"] for r in self.results if r.get("recall") is not None]
        return sum(vals) / len(vals) if vals else 0.0

    @property
    def false_call_rate(self) -> float:
        no_tool = [r for r in self.results if r.get("expected_tools_count", 0) == 0]
        if not no_tool:
            return 0.0
        return sum(1 for r in no_tool if r["false_call"]) / len(no_tool)

    def to_text(self) -> str:
        """Human-readable report."""
        lines = [
            f"Model: {self.model}",
            "",
            f"L1 Tool Selection:",
            f"  Overall Accuracy: {self.overall_accuracy:.1%} ({sum(1 for r in self.results if r['passed'])}/{len(self.results)})",
            f"  Avg Precision: {self.avg_precision:.1%}",
            f"  Avg Recall: {self.avg_recall:.1%}",
            f"  False Call Rate: {self.false_call_rate:.1%}",
            f"  By Category:",
        ]
        for cat, acc in sorted(self.by_category.items()):
            lines.append(f"    {cat}: {acc:.1%}")
        return "\n".join(lines)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "model": self.model,
            "overall_accuracy": self.overall_accuracy,
            "avg_precision": self.avg_precision,
            "avg_recall": self.avg_recall,
            "false_call_rate": self.false_call_rate,
            "by_category": self.by_category,
            "results": self.results,
        }
        path.write_text(json.dumps(data, indent=2))


@dataclass
class L2Report:
    model: str
    results: List[dict] = field(default_factory=list)

    @property
    def overall_pass_rate(self) -> float:
        """Fraction of tasks that passed."""
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if r.get("passed")) / len(self.results)

    @property
    def compilation_rate(self) -> float:
        """Fraction of tasks that compiled successfully."""
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if r.get("compilation_success")) / len(self.results)

    @property
    def by_category(self) -> dict:
        """Pass rate per category."""
        cats: dict = defaultdict(list)
        for r in self.results:
            cats[r.get("category", "unknown")].append(r.get("passed", False))
        return {cat: sum(v) / len(v) for cat, v in cats.items()}

    def to_text(self) -> str:
        """Human-readable report."""
        passed = sum(1 for r in self.results if r.get("passed"))
        total = len(self.results)
        lines = [
            f"Model: {self.model}",
            "",
            "L2 Single-Tool Execution:",
            f"  Overall Pass Rate:    {self.overall_pass_rate:.1%} ({passed}/{total})",
            f"  Compilation Rate:     {self.compilation_rate:.1%}",
            "  By Category:",
        ]
        for cat, rate in sorted(self.by_category.items()):
            cat_total = sum(1 for r in self.results if r.get("category") == cat)
            cat_passed = sum(1 for r in self.results if r.get("category") == cat and r.get("passed"))
            lines.append(f"    {cat}: {rate:.1%} ({cat_passed}/{cat_total})")
        return "\n".join(lines)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "model": self.model,
            "overall_pass_rate": self.overall_pass_rate,
            "compilation_rate": self.compilation_rate,
            "by_category": self.by_category,
            "results": self.results,
        }
        path.write_text(json.dumps(data, indent=2))
