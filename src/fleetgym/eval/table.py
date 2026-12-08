"""Several policies on the same days, in one table."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from fleetgym.eval.harness import Evaluation, evaluate
from fleetgym.eval.metrics import mean_ci
from fleetgym.eval.stats import PairedComparison, compare

__all__ = ["PolicyTable", "compare_policies"]


@dataclass
class PolicyTable:
    """Results of `compare_policies`: print it for the table.

    Attributes
    ----------
    results
        The evaluation of each policy, by name, in the order given.
    """

    results: dict[str, Evaluation]

    @property
    def reference(self) -> str:
        """The policy the others are compared with: the first."""
        return next(iter(self.results))

    def versus(self, name: str) -> PairedComparison:
        """Paired comparison of ``name`` with the reference, day by day."""
        return compare(self.results[name].costs, self.results[self.reference].costs)

    def rows(self) -> list[dict[str, Any]]:
        """One dictionary per policy: mean cost, 95% interval, gap, p-value, time per decision."""
        base = mean_ci(self.results[self.reference].costs)[0]
        out = []
        for name, result in self.results.items():
            mean, low, high = mean_ci(result.costs)
            row: dict[str, Any] = {"policy": name, "cost": mean, "ci": (low, high)}
            if name != self.reference:
                row["gap"] = mean / base - 1 if base else float("nan")
                row["p"] = self.versus(name).t_pvalue
            row["ms"] = result.summary.mean_decision_ms
            out.append(row)
        return out

    def __str__(self) -> str:
        width = max(len("policy"), *(len(n) for n in self.results))
        days = len(self.results[self.reference].costs)
        lines = [f"{'policy':{width}}  {'cost':>10}  {'95% interval':>21}  {'gap':>7}  p"]
        for row in self.rows():
            low, high = row["ci"]
            line = f"{row['policy']:{width}}  {row['cost']:10.1f}  {low:10.1f}{high:11.1f}"
            if "gap" in row:
                line += f"  {row['gap']:+7.1%}  {row['p']:.2g}"
            lines.append(line)
        lines.append(f"{days} episodes each, the same for all; gap to {self.reference}")
        return "\n".join(lines)


def compare_policies(
    env: Any, policies: Mapping[str, Any], seeds: Sequence[int], **kwargs: Any
) -> PolicyTable:
    """Evaluate several policies on the same days and compare them with the first one.

    Parameters
    ----------
    env
        Environment, ID, YAML path, spec or spec dict.
    policies
        Policies by name; the first is the reference. Each is whatever `evaluate` accepts.
    seeds
        Episode seeds.
    **kwargs
        Passed to `evaluate`: ``instances`` (test instances), ``max_nodes``, ...
    """
    if not policies:
        raise ValueError("compare_policies needs at least one policy")
    return PolicyTable({n: evaluate(env, p, seeds, **kwargs) for n, p in policies.items()})
