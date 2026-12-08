"""Check that instances, or your instance generator, provide what your problem needs.

`check_instances(spec, MyInstances())` draws instances and lists every problem it finds, each with
the generator method to change:

* the methods run and return valid data (shapes, signs, finite numbers: the instance schema);
* every field the spec reads is there (`fleetgym.spec.needs.instance_needs`);
* the spec accepts the instance, and an episode with random valid decisions passes the validator;
* the same seed gives the same instances and another seed gives others;
* customers that no vehicle can serve at the start of the day are reported as a warning.
"""

from __future__ import annotations

import traceback
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from fleetgym.data.generation import InstanceGenerator
from fleetgym.data.instance import Instance
from fleetgym.data.instance_set import InstanceSet, read_instance_set
from fleetgym.envs.factory import make_any
from fleetgym.errors import FleetGymError
from fleetgym.spec import ProblemSpec, load_spec
from fleetgym.spec.needs import missing
from fleetgym.testing.random_play import random_masked_rollout
from fleetgym.testing.validator import validate

__all__ = ["InstanceCheckError", "InstanceReport", "check_instances"]

_HOOKS = (
    "nodes",
    "demands",
    "fleet",
    "time_windows",
    "service_times",
    "fields",
    "distributions",
    "dynamics",
    "extend",
    "build",
    "read",
)


class InstanceCheckError(FleetGymError):
    """The instances do not fit the problem; the message lists every problem found."""


@dataclass
class InstanceReport:
    """What `check_instances` saw: print it to compare the instances with what you intended.

    Attributes
    ----------
    n
        Number of instances checked.
    nodes
        Smallest and largest number of nodes, depot included.
    ranges
        Smallest, mean and largest value of the numeric fields.
    warnings
        Things that are allowed but often not intended.
    """

    n: int
    nodes: tuple[int, int]
    ranges: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        lines = [f"{self.n} instances fit the problem", f"  nodes: {_span(*self.nodes)}"]
        lines += [
            f"  {name}: {low:g} to {high:g}, mean {mean:g}"
            for name, (low, mean, high) in self.ranges.items()
        ]
        if self.nodes[0] != self.nodes[1]:
            lines.append("  sizes differ: pass max_nodes= with the largest size that can occur")
        return "\n".join(lines + [f"  warning: {w}" for w in self.warnings])


def _span(low: int, high: int) -> str:
    return str(low) if low == high else f"{low} to {high}"


def _where(error: BaseException) -> str:
    """The generator method the error came from (the innermost one)."""
    names = [f.name for f in traceback.extract_tb(error.__traceback__) if f.name in _HOOKS]
    inner = [n for n in names if n not in ("build", "extend")] or names
    return f"`{inner[-1]}`: " if inner else ""


def _draw(generator: InstanceGenerator, n: int, seed: int, problems: list[str]) -> list[Instance]:
    try:
        return generator.instances(n, seed)
    except NotImplementedError as error:
        problems.append(f"{_where(error)}not written yet ({error})")
    except Exception as error:  # whatever the user's methods raise is a finding, not a crash
        problems.append(f"{_where(error)}{type(error).__name__}: {error}")
    return []


def _customers(instance: Instance, values: Any, column: int | None = None) -> Any:
    if values is None:
        return None
    rows = values[instance.n_depots :]
    return rows if column is None else rows[:, column]


def _ranges(instances: Sequence[Instance]) -> dict[str, tuple[float, float, float]]:
    def stats(arrays: list[Any]) -> tuple[float, float, float]:
        flat = np.concatenate([np.ravel(a) for a in arrays]).astype(float)
        return float(flat.min()), float(flat.mean()), float(flat.max())

    out: dict[str, tuple[float, float, float]] = {}
    for name, get in (
        ("coordinates", lambda i: i.coords),
        ("demands of customers", lambda i: i.demands[i.n_depots :]),
        ("windows open", lambda i: _customers(i, i.time_windows, 0)),
        ("windows close", lambda i: _customers(i, i.time_windows, 1)),
        ("depot closes", lambda i: None if i.time_windows is None else i.time_windows[0, 1]),
        ("service times of customers", lambda i: _customers(i, i.service_times)),
        ("vehicles", lambda i: [vt["count"] for vt in i.vehicle_types if vt.get("count")]),
        ("capacities", lambda i: [vt["capacity"] for vt in i.vehicle_types if vt.get("capacity")]),
    ):
        values = [v for v in map(get, instances) if v is not None and np.size(v)]
        if values:
            out[name] = stats(values)
    for key in sorted({k for i in instances for k in i.extra}):
        values = [i.extra[key] for i in instances if key in i.extra]
        if all(np.issubdtype(np.asarray(v).dtype, np.number) and np.size(v) for v in values):
            out[key] = stats(values)
    return out


def check_instances(
    spec: str | Path | ProblemSpec | dict[str, Any],
    instances: InstanceGenerator | InstanceSet | Sequence[Instance] | str | Path,
    *,
    n: int = 20,
    seed: int = 0,
    episodes: int = 3,
) -> InstanceReport:
    """Check a generator, an instance set or a list of instances against a problem.

    Parameters
    ----------
    spec
        The problem: ID, YAML path, spec or dictionary.
    instances
        Your generator, a list of instances, an instance set or its folder.
    n
        Instances to draw from a generator.
    seed
        Seed of the generator and of the episodes.
    episodes
        Instances on which an episode is played and validated.

    Returns
    -------
    InstanceReport
        Sizes and ranges of the values, to compare with what you intended.

    Raises
    ------
    InstanceCheckError
        Listing every problem, with the generator method to change.
    """
    problem = load_spec(spec)
    problems: list[str] = []
    warnings: list[str] = []
    generator: InstanceGenerator | None = None
    if isinstance(instances, InstanceGenerator):
        generator = instances
        drawn = _draw(generator, n, seed, problems)
        if drawn:
            try:
                generator.params()
            except FleetGymError as error:
                problems.append(str(error))
            hashes = [i.content_hash() for i in drawn]
            if hashes != [i.content_hash() for i in generator.instances(n, seed)]:
                problems.append(
                    "the same seed gives other instances: draw every number from the `rng` that "
                    "the method receives, not from `np.random` or `random`"
                )
            if len(set(hashes)) == 1 and n > 1:
                warnings.append("all instances are the same: is `rng` used?")
    elif isinstance(instances, str | Path):
        drawn = list(read_instance_set(instances))
    else:
        drawn = list(instances)
        if not drawn:
            problems.append("there are no instances")

    absent: dict[str, str] = {}
    for instance in drawn:
        for need in missing(problem, instance):
            absent.setdefault(
                need.field,
                f"`{need.hook}`: {need.field} is missing; the problem needs it ({need.why})",
            )
    problems += absent.values()
    if drawn and not absent:
        largest = max(drawn, key=lambda i: i.n_nodes)
        unserved = 0
        for k, instance in enumerate(drawn):
            try:
                env = make_any(problem, instance=instance)
                _, info = env.reset(seed=seed + k)
                if problem.dynamics is None and problem.decisions.interface == "next_node":
                    customers = info["action_mask"][instance.n_depots : instance.n_nodes]
                    unserved += int(np.sum(~customers))
                if k < episodes or instance is largest:
                    random_masked_rollout(env, np.random.default_rng(seed + k), seed=seed + k)
                    report = validate(
                        env.event_log, problem, env.base_instance, scenario=env.scenario
                    )
                    if not report.ok:
                        problems.append(f"{instance.name}: invalid episode: {report.violations[0]}")
                        break
            except FleetGymError as error:
                problems.append(str(error))
                break
        if unserved:
            warnings.append(
                f"{unserved} customers cannot be served by a vehicle that leaves the depot at the "
                "start of the day (demand above the capacity, a window that closes too early, or a "
                "trip that is too long)"
            )
    if problems:
        who = type(generator).__name__ if generator is not None else "the instances"
        name = problem.id or problem.source or "the problem"
        raise InstanceCheckError(
            f"{who} and {name} do not fit:\n" + "\n".join(f"  - {p}" for p in problems)
        )
    sizes = [i.n_nodes for i in drawn]
    return InstanceReport(len(drawn), (min(sizes), max(sizes)), _ranges(drawn), warnings)
