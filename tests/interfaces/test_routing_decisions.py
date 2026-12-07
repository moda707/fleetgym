"""Routing actions of the user's own (ADR 0044), with the template of example 25."""

from __future__ import annotations

import importlib.util
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

import fleetgym as fg
from fleetgym.baselines import CheapestInsertion, NearestNeighbor, run_episode
from fleetgym.data import Instance
from fleetgym.errors import ConfigError, InfeasibleActionError, NotInScopeError
from fleetgym.interfaces.next_node import ROUTING_DECISION_CLASSES
from fleetgym.plugins import PluginError
from fleetgym.spec.registries import ROUTING_DECISIONS
from fleetgym.testing.non_anticipativity import check_non_anticipativity
from fleetgym.testing.random_play import random_masked_rollout
from fleetgym.testing.validator import validate

PATH = Path(__file__).parents[2] / "examples" / "25_custom_routing" / "plugins.py"


def unregister(name: str) -> None:
    for registry in (ROUTING_DECISIONS, ROUTING_DECISION_CLASSES):
        if name in registry:
            registry.unregister(name)


@pytest.fixture(scope="module", autouse=True)
def plugins() -> Iterator[ModuleType]:
    unregister("direct_or_via_depot")
    module_spec = importlib.util.spec_from_file_location("example_moves", PATH)
    assert module_spec is not None
    assert module_spec.loader is not None
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    yield module
    unregister("direct_or_via_depot")


def instance(n: int = 4, vehicles: int = 2, seed: int = 0) -> Instance:
    rng = np.random.default_rng(seed)
    return Instance(
        name="square",
        source="test",
        demands=np.r_[0.0, rng.choice([5.0, 10.0, 15.0], n)],
        coords=rng.integers(0, 60, (n + 1, 2)).astype(float),
        vehicle_types=({"capacity": 12.0, "count": vehicles},),
        extra={"max_route_duration": 90.0},
    )


def make(
    inst: Instance,
    *,
    decide: str = "direct_or_via_depot",
    wait: int | None = 1,
    **spec,
):
    routing = {"decide": decide, "when": "vehicle_free", "wait": wait, "wait_at": "depot"}
    return fg.make(
        {
            "extends": "SVRP-v1",
            "network": {"rounding": "none"},
            "fleet": {
                "sizing": "fixed",
                "multi_trip": True,
                "reload_time": 2.0,
                "end_route": "while_others_work",
            },
            "constraints": {"route_duration": {"mode": "soft"}},
            "uncertainty": {
                "demand": {
                    "dist": "discrete_uniform",
                    "center": "from_instance",
                    "half_width": 5,
                    "floor": 1,
                    "revealed": "on_arrival",
                }
            },
            "recourse": {"capacity_failure": {"serve": "what_fits", "remainder": "open"}},
            "decisions": {"routing": routing},
            "objective": {"time": 1.0, "idle": 1.0, "overtime": 1.0, "unserved": 1000.0},
            **spec,
        },
        instance=inst,
        debug=True,
    )


def report(env):
    return validate(env.event_log, env.problem_spec, env.base_instance, scenario=env.scenario)


def test_the_actions_of_the_template():
    inst = Instance(
        name="line",
        source="test",
        demands=np.array([0.0, 6.0, 6.0]),
        coords=np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]]),
        vehicle_types=({"capacity": 12.0, "count": 1},),
        extra={"max_route_duration": 90.0},
    )
    env = make(inst)
    _, info = env.reset(seed=0)
    assert env.action_space.n == 3 + 3 + 1  # pyright: ignore[reportAttributeAccessIssue]
    assert np.flatnonzero(info["action_mask"]).tolist() == [1, 2]  # at the depot: directly only
    info = env.step(1)[4]
    assert np.flatnonzero(info["action_mask"]).tolist() == [0, 2, 5]
    info = env.step(5)[4]  # customer 2 through the depot: one decision, two legs
    departures = [(r["from_node"], r["node"], r["time"]) for r in env.event_log.of_kind("depart")]
    assert departures[:3] == [(0, 1, 0.0), (1, 0, 10.0), (0, 2, 22.0)]  # 2 to reload
    assert info["time"] >= 42.0
    served = env.event_log.of_kind("service_start")
    assert served[1]["load"] == served[1]["quantity"]  # it arrived empty


def test_the_next_customer_is_reserved_at_once():
    inst = Instance(
        name="line",
        source="test",
        demands=np.array([0.0, 6.0, 6.0, 6.0]),
        coords=np.array([[0.0, 0.0], [10.0, 0.0], [11.0, 0.0], [30.0, 0.0]]),
        vehicle_types=({"capacity": 12.0, "count": 2},),
        extra={"max_route_duration": 90.0},
    )
    env = make(inst)
    env.reset(seed=0)
    env.step(1)
    env.step(2)
    info = env.step(4 + 3)[4]  # vehicle 0, at customer 1: customer 3 through the depot
    assert info["vehicle"] == 1
    mask = info["action_mask"]
    assert not mask[3]
    assert not mask[4 + 3]


@pytest.mark.parametrize("vehicles", [1, 3])
def test_random_days(vehicles: int):
    via = 0
    env = make(instance(6, vehicles))
    for seed in range(40):
        env = make(instance(6, vehicles, seed))
        random_masked_rollout(env, np.random.default_rng(seed), seed=seed)
        assert report(env).ok, report(env).violations
        assert not env.event_log.of_kind("unserved")
        via += sum(r.get("component") == "via_depot" for r in env.event_log.of_kind("decision"))
    assert via > 20
    assert check_non_anticipativity(env, seed=0) > 0


def test_through_the_depot_equals_two_decisions_for_one_vehicle():
    """Alone, "customer i through the depot" is "the depot" and then "customer i"."""
    for seed in range(20):
        inst = instance(5, 1, seed)
        one, two = make(inst), make(inst, decide="next_node")
        rng = np.random.default_rng(seed)
        n = inst.n_nodes
        _, info = one.reset(seed=seed)
        two.reset(seed=seed)
        done = other = False
        last: dict = {}
        while not done:
            action = int(rng.choice(np.flatnonzero(info["action_mask"])))
            _, _, done, _, info = one.step(action)
            for step in (action,) if action < n else (0, action - n):
                _, _, other, _, last = two.step(step)
        assert other
        assert info["total_costs"] == pytest.approx(last["total_costs"])


def test_the_validator_follows_the_action():
    env = make(instance(6, 1, 2))
    for seed in range(50):
        random_masked_rollout(env, np.random.default_rng(seed), seed=seed)
        rows = env.event_log.of_kind("decision")
        if any(r.get("component") == "via_depot" for r in rows):
            break
    row = next(r for r in env.event_log.rows if r.get("component") == "via_depot")
    row["node"] = next(i for i in range(1, 7) if i != row["node"])
    assert any(v.code == "recourse" for v in report(env).violations)


def test_hard_limits_are_checked_after_the_reload():
    inst = Instance(
        name="line",
        source="test",
        demands=np.array([0.0, 1.0, 1.0]),
        coords=np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]]),
        vehicle_types=({"capacity": 12.0, "count": 1},),
        extra={"max_route_duration": 61.0},
    )
    env = make(
        inst,
        wait=None,
        constraints={"route_duration": {"mode": "hard"}},
        objective={"distance": 1.0, "unserved": 100.0},
    )
    env.reset(seed=0)
    info = env.step(1)[4]
    assert info["action_mask"][2]  # 10 + 10 + 20 = 40
    assert not info["action_mask"][3 + 2]  # 10 + 10 + 2 + 20 + 20 = 62


@pytest.mark.parametrize(
    ("stops", "message"),
    [((1, 2), r"must mean \(node,\)"), ((99,), "must mean"), (None, "no action")],
)
def test_a_broken_set_is_explained(stops, message):
    @fg.register_routing_decision("test_broken")
    class Broken(fg.NextNode):
        def size(self):
            return 2

        def stops(self, action, info, vehicle):
            return stops

    try:
        with pytest.raises(PluginError, match=message):
            make(instance(), decide="test_broken").reset(seed=0)
    finally:
        unregister("test_broken")


def test_scope_and_baselines():
    inst = instance()
    with pytest.raises(ConfigError, match="unknown routing decision 'nope'; built in: next_node"):
        make(inst, decide="nope")
    with pytest.raises(NotInScopeError, match="multi-agent"):
        fg.make_multi(make(inst).problem_spec, instance=inst)
    with pytest.raises(InfeasibleActionError, match="its own routing decision"):
        run_episode(make(inst), NearestNeighbor(), seed=0)
    with pytest.raises(InfeasibleActionError, match="its own routing decision"):
        run_episode(make(inst), CheapestInsertion(), seed=0)
    spec = make(inst).problem_spec
    assert fg.load_spec(spec.to_dict()).content_hash() == spec.content_hash()
