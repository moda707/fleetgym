"""Feature fragments and their pairwise composition (M22d): what FleetGym supports together.

Each feature is a spec fragment; `compose` merges a base model with any set of features (and the
features they need). `classify` builds the composed environment and reports whether the
combination is built (`supported`), not built yet (`not built`, with the `NotInScopeError`
message), or impossible by definition (`exclusive`: two settings of the same key). The tests in
``tests/combinations`` run every supported pair with validated, non-anticipative episodes, and
``scripts/build_support_matrix.py`` writes the support matrix page from `classify`.
"""

from __future__ import annotations

import copy
import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from fleetgym.data.instance import Instance
from fleetgym.envs.env import FleetGymEnv
from fleetgym.errors import NotInScopeError
from fleetgym.spec import ProblemSpec, load_spec

__all__ = [
    "BASE",
    "EXCLUSIVE",
    "FEATURES",
    "Feature",
    "classify",
    "combination_instance",
    "compose",
    "pairs",
]


@dataclass(frozen=True)
class Feature:
    """A spec fragment, a short label and the features it needs."""

    label: str
    fragment: Mapping[str, Any]
    needs: tuple[str, ...] = ()


#: The base model: a fixed fleet, capacity, the agent routes; weights for every cost a feature
#: can add, so the composition never fails for a missing weight.
BASE: dict[str, Any] = {
    "network": {"type": "euclidean", "rounding": "none"},
    "fleet": {"sizing": "fixed", "types": [{"name": "van", "capacity": 40.0, "count": 3}]},
    "constraints": {"capacity": {}},
    "decisions": {"requests": None, "routing": {"decide": "next_node", "when": "vehicle_free"}},
    "objective": {
        "distance": 1.0,
        "unserved": 1000.0,
        "rejected": 50.0,
        "lateness": 1.0,
        "overtime": 5.0,
        "outsourcing": 1.0,
    },
}

FEATURES: dict[str, Feature] = {
    "random_demand": Feature(
        "random demands (on arrival)",
        {
            "uncertainty": {
                "demand": {"dist": "poisson", "mean": "from_instance", "revealed": "on_arrival"}
            },
            "recourse": {"capacity_failure": "return_to_depot"},
        },
    ),
    "random_service": Feature(
        "random service times",
        {
            "uncertainty": {
                "service_time": {"dist": "exponential", "mean": 5.0, "revealed": "on_completion"}
            }
        },
    ),
    "random_travel": Feature(
        "random travel times",
        {
            "uncertainty": {
                "travel_time": {
                    "dist": "gamma_per_distance",
                    "shape": 1.0,
                    "scale": 1.0,
                    "revealed": "on_arrival",
                }
            }
        },
    ),
    "context": Feature(
        "context source (correlated demands)",
        {
            "uncertainty": {
                "weather": {
                    "dist": "normal",
                    "mean": 0.0,
                    "std": 1.0,
                    "scope": "global",
                    "revealed": "a_priori",
                },
                "demand": {
                    "dist": "affine_context",
                    "context": "weather",
                    "base": "from_instance",
                    "coef": 2.0,
                    "lower": 0.0,
                    "revealed": "on_arrival",
                },
            },
            "recourse": {"capacity_failure": "return_to_depot"},
        },
    ),
    "dynamic": Feature(
        "requests during the day",
        {
            "dynamics": {
                "arrivals": {"process": "poisson", "rate": 0.05},
                "cutoff": 200.0,
                "max_requests": 20,
                "overflow": "reject",
                "request_class": {
                    "location": {"dist": "kde", "data": "from_instance"},
                    "demand": {"dist": "categorical", "values": [2, 5], "probs": [0.5, 0.5]},
                },
            }
        },
    ),
    "agent_requests": Feature(
        "agent decides on requests and routes",
        {"decisions": {"requests": {"decide": "accept_reject", "by": "agent"}}},
        needs=("dynamic",),
    ),
    "planned": Feature(
        "agent decides on requests, a rule routes",
        {
            "decisions": {
                "requests": {"decide": "accept_reject", "by": "agent"},
                "routing": {"decide": "insertion", "by": {"rule": "cheapest_insertion"}},
            }
        },
        needs=("dynamic",),
    ),
    "hard_windows": Feature(
        "hard time windows",
        {"constraints": {"time_windows": {"mode": "hard"}}},
    ),
    "soft_windows": Feature(
        "soft time windows", {"constraints": {"time_windows": {"mode": "soft"}}}
    ),
    "breaks": Feature(
        "service breaks",
        {"constraints": {"time_windows": {"breaks": "from_instance"}}},
    ),
    "duration": Feature(
        "hard route duration",
        {"constraints": {"route_duration": {"mode": "hard", "max": 400.0}}},
    ),
    "multi_trip": Feature("multi-trip routes", {"fleet": {"multi_trip": True}}),
}

#: Pairs that set the same key two ways: impossible together by definition.
EXCLUSIVE = frozenset(
    {
        frozenset({"hard_windows", "soft_windows"}),
        frozenset({"agent_requests", "planned"}),
        frozenset({"random_demand", "context"}),
    }
)


def _merge(base: dict[str, Any], fragment: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in fragment.items():
        if key in ("requests", "routing"):  # a decision is replaced whole (ADR 0036)
            out[key] = copy.deepcopy(value)
        elif isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _closure(names: Sequence[str]) -> list[str]:
    out: list[str] = []
    for name in names:
        for need in FEATURES[name].needs:
            if need not in out:
                out.append(need)
        if name not in out:
            out.append(name)
    return out


def compose(*names: str) -> ProblemSpec:
    """The base model with ``names`` (and the features they need) merged in."""
    data = copy.deepcopy(BASE)
    names_with_needs = _closure(names)
    for name in names_with_needs:
        data = _merge(data, FEATURES[name].fragment)
    windows = data["constraints"].get("time_windows")
    missable = {"random_travel", "random_demand", "context"} & set(names_with_needs)
    if windows is not None and windows.get("mode", "hard") == "hard" and missable:
        # random travel or forced restock trips can miss a hard window: skip the customer
        data.setdefault("recourse", {})["time_window_failure"] = "skip"
    return load_spec(data)


def combination_instance(instance: Instance) -> Instance:
    """``instance`` with a lunch break (``service_breaks``) for the ``breaks`` feature."""
    assert instance.time_windows is not None
    close = float(instance.time_windows[0, 1])
    return replace(
        instance,
        extra={**instance.extra, "service_breaks": [[0.4 * close, 0.5 * close]]},
    )


Status = Literal["supported", "not built", "exclusive"]


def classify(names: Sequence[str], instance: Instance) -> tuple[Status, str]:
    """Whether the combination of ``names`` is built (`FleetGymEnv` resets) on ``instance``."""
    if any(frozenset(pair) in EXCLUSIVE for pair in itertools.combinations(names, 2)):
        return "exclusive", "two settings of the same key"
    try:
        env = FleetGymEnv(compose(*names), instance=combination_instance(instance))
        env.reset(seed=0)
    except NotInScopeError as exc:
        return "not built", str(exc).split("\n")[0]
    return "supported", ""


def pairs() -> list[tuple[str, str]]:
    """Every unordered pair of features."""
    return list(itertools.combinations(FEATURES, 2))
