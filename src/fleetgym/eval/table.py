"""Several policies on the same days, in one table."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from fleetgym.eval.harness import Evaluation, evaluate
from fleetgym.eval.metrics import mean_ci
from fleetgym.eval.stats import PairedComparison, compare

__all__ = ["PolicyTable", "compare_policies"]


@dataclass
class PolicyTable:
    """Results of `compare_policies`: print it for the table.

    Attributes
    ----------
    runs
        The evaluations of each policy, by name, in the order given: one, or one per training run.
    per_instance
        Consecutive episodes that share an instance. Intervals and tests use one value per
        instance, because episodes on the same instance are not independent.
    """

    runs: dict[str, list[Evaluation]]
    per_instance: int = 1

    @property
    def results(self) -> dict[str, Evaluation]:
        """The (first) evaluation of each policy."""
        return {name: runs[0] for name, runs in self.runs.items()}

    @property
    def reference(self) -> str:
        """The policy the others are compared with: the first."""
        return next(iter(self.runs))

    def costs(self, name: str) -> list[float]:
        """Mean cost per instance (per episode without instances), averaged over training runs."""
        costs = np.mean([run.costs for run in self.runs[name]], axis=0)
        return costs.reshape(-1, self.per_instance).mean(axis=1).tolist()

    def versus(self, name: str, other: str | None = None) -> PairedComparison:
        """Paired comparison of ``name`` with ``other`` (default: the reference), day by day."""
        return compare(self.costs(name), self.costs(other or self.reference))

    def components(self) -> dict[str, dict[str, float]]:
        """Mean amount of each cost component per policy, before the weights of the objective."""
        out = {}
        for name, runs in self.runs.items():
            episodes = [e.costs for run in runs for e in run.episodes]
            keys = sorted({k for costs in episodes for k in costs})
            out[name] = {k: float(np.mean([c.get(k, 0.0) for c in episodes])) for k in keys}
        return out

    def rows(self) -> list[dict[str, Any]]:
        """One dictionary per policy.

        ``cost``, ``ci`` (95%), ``gap`` and ``p`` (against the reference), ``ms`` per decision, and
        with several training runs ``runs`` (their number) and ``spread`` (lowest and highest mean).
        """
        base = float(np.mean(self.costs(self.reference)))
        out = []
        for name, runs in self.runs.items():
            mean, low, high = mean_ci(self.costs(name))
            row: dict[str, Any] = {"policy": name, "cost": mean, "ci": (low, high)}
            if name != self.reference:
                row["gap"] = mean / base - 1 if base else float("nan")
                row["p"] = self.versus(name).t_pvalue
            if len(runs) > 1:
                means = [float(np.mean(run.costs)) for run in runs]
                row |= {"runs": len(runs), "spread": (min(means), max(means))}
            row["ms"] = float(np.mean([run.summary.mean_decision_ms for run in runs]))
            out.append(row)
        return out

    def __str__(self) -> str:
        width = max(len("policy"), *(len(n) for n in self.runs))
        rows = self.rows()
        several = any("runs" in row for row in rows)
        head = f"{'policy':{width}}  {'cost':>10}  {'95% interval':>21}  {'gap':>7}  {'p':7}"
        lines = [(head + ("  training runs" if several else "")).rstrip()]
        for row in rows:
            low, high = row["ci"]
            line = f"{row['policy']:{width}}  {row['cost']:10.1f}  {low:10.1f}{high:11.1f}"
            gap = f"  {row['gap']:+7.1%}  {row['p']:<7.2g}" if "gap" in row else " " * 18
            if "runs" in row:
                worst = f"{row['spread'][0]:.1f} to {row['spread'][1]:.1f}"
                gap += f"  {row['runs']}: {worst}"
            lines.append((line + gap).rstrip())
        episodes = len(self.results[self.reference].costs)
        units = episodes // self.per_instance
        what = f"{episodes} episodes each" + (
            f" on {units} instances" if self.per_instance > 1 else ""
        )
        lines.append(f"{what}, the same for all; gap to {self.reference}")
        return "\n".join(lines)


def compare_policies(
    env: Any,
    policies: Mapping[str, Any],
    seeds: Sequence[int],
    *,
    problems: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> PolicyTable:
    """Evaluate several policies on the same days and compare them with the first one.

    Parameters
    ----------
    env
        Environment, ID, YAML path, spec or spec dict.
    policies
        Policies by name; the first is the reference. Each is whatever `evaluate` accepts, or a list
        of them: the same method trained with different seeds, which makes one row.
    seeds
        Episode seeds.
    problems
        Another spec for some of the policies, by name: agents with different actions
        (``decisions.routing``) on the same days. The specs may differ in nothing else.
    **kwargs
        Passed to `evaluate`: ``instances`` (test instances), ``max_nodes``, ...

    Raises
    ------
    ValueError
        If there are no policies, or a spec in ``problems`` differs in more than the decisions.
    """
    if not policies:
        raise ValueError("compare_policies needs at least one policy")
    own = dict(problems or {})
    if unknown := set(own) - set(policies):
        raise ValueError(f"`problems` names no policy: {sorted(unknown)}")
    if own:
        reference = _without_decisions(env)
        for name, spec in own.items():
            if _without_decisions(spec) != reference:
                raise ValueError(
                    f"the spec of {name!r} differs in more than `decisions`: the costs would not "
                    "be comparable"
                )
    runs = {
        name: [
            evaluate(own.get(name, env), p, seeds, **kwargs)
            for p in (policy if isinstance(policy, list | tuple) else [policy])
        ]
        for name, policy in policies.items()
    }
    return PolicyTable(runs, len(seeds) if kwargs.get("instances") is not None else 1)


def _without_decisions(env: Any) -> dict[str, Any]:
    from fleetgym.spec import load_spec

    spec = env.problem_spec if hasattr(env, "problem_spec") else load_spec(env)
    return {k: v for k, v in spec.to_dict().items() if k not in ("decisions", "id", "meta")}
