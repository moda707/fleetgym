"""Initial plans given by the instance: ``plan_vehicle`` and ``plan_order``."""

from dataclasses import replace

import numpy as np
import pytest

import fleetgym as fg
from fleetgym.data import Instance
from fleetgym.errors import InstanceError, NotInScopeError
from fleetgym.spec import load_spec
from fleetgym.spec.binding import instance_from_source
from fleetgym.testing.non_anticipativity import check_non_anticipativity
from fleetgym.testing.random_play import random_masked_rollout
from fleetgym.testing.validator import validate
from tests.dynamics.test_planned import DYN, planned_decisions

SPEC = load_spec({**DYN, "decisions": planned_decisions("accept_reject")})


def base() -> Instance:
    return instance_from_source(SPEC, np.random.default_rng(0))


def with_plans(instance: Instance, plans: dict[int, list[int]]) -> Instance:
    vehicle = np.full(instance.n_nodes, -1, dtype=np.int64)
    order = np.zeros(instance.n_nodes, dtype=np.int64)
    for v, route in plans.items():
        for position, node in enumerate(route):
            vehicle[node], order[node] = v, position
    return replace(instance, extra={**instance.extra, "plan_vehicle": vehicle, "plan_order": order})


def nearest_customers(instance: Instance, k: int) -> list[int]:
    assert instance.coords is not None
    d = np.hypot(*(instance.coords[1:] - instance.coords[0]).T)
    return [int(n) + 1 for n in np.argsort(d)[:k]]


def test_vehicles_start_on_the_instance_plans():
    inst = base()
    a, b, c = nearest_customers(inst, 3)
    planned = with_plans(inst, {0: [b, a], 1: [c]})
    env = fg.make(SPEC, instance=planned)
    env.reset(seed=0)
    sim = env.simulator
    assert [v.plan for v in sim.state.vehicles][:2] == [[b, a], [c]]
    accepted = {row["node"]: row["vehicle"] for row in env.event_log.of_kind("accept")}
    assert accepted[a] == 0 and accepted[b] == 0 and accepted[c] == 1
    for seed in range(3):
        random_masked_rollout(env, np.random.default_rng(seed), seed=seed)
        report = validate(env.event_log, env.problem_spec, env.base_instance, scenario=env.scenario)
        assert report.ok, report
    check_non_anticipativity(env, seed=1)


def test_an_infeasible_plan_is_an_instance_error():
    inst = base()
    customers = list(range(inst.n_depots, inst.n_nodes))
    too_long = with_plans(inst, {0: customers})  # one vehicle cannot visit every customer
    with pytest.raises(InstanceError, match="infeasible"):
        fg.make(SPEC, instance=too_long).reset(seed=0)


def test_malformed_plans_are_instance_errors():
    inst = base()
    with pytest.raises(InstanceError, match="vehicles"):
        fg.make(SPEC, instance=with_plans(inst, {9: [nearest_customers(inst, 1)[0]]})).reset(seed=0)
    only_one = replace(
        inst, extra={**inst.extra, "plan_vehicle": np.full(inst.n_nodes, -1, dtype=np.int64)}
    )
    with pytest.raises(InstanceError, match="plan_order"):
        fg.make(SPEC, instance=only_one).reset(seed=0)


def test_plans_need_planned_routes():
    agent = load_spec(
        {
            **DYN,
            "decisions": {"requests": None, "routing": {"decide": "next_node"}},
            "objective": {"distance": 1.0, "unserved": 100.0, "rejected": 100.0},
        }
    )
    inst = with_plans(base(), {0: [1]})
    with pytest.raises(NotInScopeError, match="planned routes"):
        fg.make(agent, instance=inst).reset(seed=0)


def test_the_validator_checks_the_start_against_the_instance():
    inst = base()
    a, b = nearest_customers(inst, 2)
    planned = with_plans(inst, {0: [a, b]})
    env = fg.make(SPEC, instance=planned)
    random_masked_rollout(env, np.random.default_rng(0), seed=0)
    forged = env.event_log.copy()
    stops = [r for r in forged.rows if r["kind"] == "plan" and r.get("node") is not None][:2]
    stops[0]["node"], stops[1]["node"] = stops[1]["node"], stops[0]["node"]
    report = validate(forged, env.problem_spec, env.base_instance, scenario=env.scenario)
    assert any(v.code == "plan" for v in report.violations)


def test_requests_of_the_day_are_never_planned():
    inst = with_plans(base(), {0: [nearest_customers(base(), 1)[0]]})
    env = fg.make(SPEC, instance=inst)
    env.reset(seed=0)
    episode = env.problem.instance
    static = int(np.sum(np.isfinite(episode.extra["_release"]) & (episode.extra["_release"] <= 0)))
    assert np.all(np.asarray(episode.extra["plan_vehicle"])[static:] == -1)
