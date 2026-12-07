"""The routing level of Dastpak, Errico and Jabali (arXiv 2607.16875): what fits on every visit,
waiting at the depot for a remainder another vehicle leaves, and the cost of that time."""

from __future__ import annotations

import numpy as np
import pytest

import fleetgym as fg
from fleetgym.data import Instance
from fleetgym.errors import ConfigError, InfeasibleActionError
from fleetgym.testing.non_anticipativity import check_non_anticipativity
from fleetgym.testing.random_play import random_masked_rollout
from fleetgym.testing.validator import validate


def line(demands: list[float], at: list[float], *, vehicles: int, limit: float = 1e6) -> Instance:
    return Instance(
        name="line",
        source="test",
        demands=np.r_[0.0, demands],
        coords=np.c_[np.r_[0.0, at], np.zeros(len(at) + 1)],
        vehicle_types=({"capacity": 10.0, "count": vehicles},),
        extra={"max_route_duration": limit},
    )


def make(instance: Instance, *, dist=None, routing=None, fleet=None, objective=None, **spec):
    return fg.make(
        {
            "extends": "SVRP-v1",
            "network": {"rounding": "none"},
            "fleet": {
                "sizing": "fixed",
                "multi_trip": True,
                "end_route": "while_others_work",
                **(fleet or {}),
            },
            "constraints": {"route_duration": {"mode": "soft"}},
            "uncertainty": {
                "demand": {
                    "revealed": "on_arrival",
                    **(dist or {"dist": "fixed", "value": "from_instance"}),
                }
            },
            "recourse": {"capacity_failure": {"serve": "what_fits", "remainder": "open"}},
            "decisions": {
                "routing": {
                    "decide": "next_node",
                    "when": "vehicle_free",
                    "wait": 1,
                    "wait_at": "depot",
                    **(routing or {}),
                }
            },
            "objective": objective
            or {"time": 1.0, "idle": 1.0, "overtime": 1.0, "unserved": 1000.0},
            **spec,
        },
        instance=instance,
        debug=True,
    )


def play(env, actions: list[int]):
    """Play ``actions``; -1 is the wait action."""
    _, info = env.reset(seed=0)
    done, total = False, 0.0
    for action in actions:
        assert not done
        chosen = env.interface.n_actions - 1 if action == -1 else action
        _, reward, done, _, info = env.step(chosen)
        total -= float(reward)
    return info, done, total


def check(env) -> None:
    result = validate(env.event_log, env.problem_spec, env.base_instance, scenario=env.scenario)
    assert result.ok, result.violations


def test_a_vehicle_takes_what_fits_of_a_known_remainder():
    # Vehicle 0 takes 10 of 14 at customer 1 (x=10). Vehicle 1 takes 8 at customer 2 (x=20), has 2
    # free, and may take 2 of the 4 that are left at customer 1.
    env = make(line([14.0, 8.0], [10.0, 20.0], vehicles=2))
    info, _, _ = play(env, [1, 2, 0])
    assert (info["vehicle"], info["time"]) == (0, 20.0)
    info = env.step(env.interface.n_actions - 1)[4]  # vehicle 0 is at the depot and waits
    assert (info["vehicle"], info["time"]) == (1, 20.0)
    assert info["action_mask"][1]
    env.step(1)
    quantities = [(r["vehicle"], r["quantity"]) for r in env.event_log.of_kind("service_start")]
    assert quantities == [(0, 10.0), (1, 8.0)]
    while env.event_log.of_kind("service_start")[-1]["node"] != 1 or len(quantities) < 3:
        env.step(env.interface.n_actions - 1)
        quantities = [(r["vehicle"], r["quantity"]) for r in env.event_log.of_kind("service_start")]
    assert quantities[-1] == (1, 2.0)
    assert env.simulator.info.open_demands[1] == 2.0


def test_a_full_vehicle_goes_to_the_depot():
    env = make(line([14.0, 3.0], [10.0, 20.0], vehicles=1))
    info, _, _ = play(env, [1])
    assert np.flatnonzero(info["action_mask"]).tolist() == [0]


def test_an_idle_vehicle_waits_for_a_remainder_and_takes_it():
    # Customer 1 (x=10, demand 4) and customer 2 (x=50, demand 14). Vehicle 0 is back at 20 with
    # nobody available; vehicle 1 leaves 4 open at 50. Vehicle 0 waits 30 steps and takes them.
    env = make(line([4.0, 14.0], [10.0, 50.0], vehicles=2))
    info, done, total = play(env, [1, 2, 0, *[-1] * 30])
    assert info["time"] == 50.0
    assert not done
    while not done:
        mask = info["action_mask"]
        action = 2 if mask[2] and info["vehicle"] == 0 else int(np.flatnonzero(mask)[0])
        _, reward, done, _, info = env.step(action)
        total -= float(reward)
    check(env)
    served = [
        (r["vehicle"], r["node"], r["quantity"])
        for r in env.event_log.rows
        if r["kind"] == "service_start"
    ]
    assert served == [(0, 1, 4.0), (1, 2, 10.0), (0, 2, 4.0)]
    costs = info["total_costs"]
    assert costs["time"] == 20 + 100 + 100
    assert costs["idle"] == 30.0
    assert total == 250.0


def test_idle_time_counts_as_time_on_duty():
    """The same day with a shift of 100: vehicle 0 ends at 150, 50 over; vehicle 1 at 100."""
    env = make(line([4.0, 14.0], [10.0, 50.0], vehicles=2, limit=100.0))
    info, done, _ = play(env, [1, 2, 0, *[-1] * 30])
    while not done:
        mask = info["action_mask"]
        action = 2 if mask[2] and info["vehicle"] == 0 else int(np.flatnonzero(mask)[0])
        _, _, done, _, info = env.step(action)
    assert info["total_costs"]["overtime"] == 50.0
    check(env)


def test_a_wait_before_the_first_trip_counts_too():
    env = make(line([4.0, 4.0], [10.0, 20.0], vehicles=2, limit=30.0))
    info, done, _ = play(env, [1, -1, -1, -1])
    assert info["time"] == 3.0
    while not done:
        mask = info["action_mask"]
        _, _, done, _, info = env.step(2 if mask[2] else int(np.flatnonzero(mask)[0]))
    check(env)
    ends = {r["vehicle"]: r["value"] for r in env.event_log.of_kind("route_end")}
    assert max(ends.values()) == pytest.approx(info["total_costs"]["overtime"] + 30.0)


def test_waiting_only_at_the_depot_and_only_for_someone():
    env = make(line([4.0, 4.0], [10.0, 20.0], vehicles=2))
    _, info = env.reset(seed=0)
    wait = env.interface.n_actions - 1
    assert not info["action_mask"][wait]  # nobody is on the way: nothing to wait for
    info = env.step(1)[4]
    assert info["action_mask"][wait]
    info = env.step(2)[4]  # now both drive; vehicle 0 arrives at customer 1
    assert (info["vehicle"], info["time"]) == (0, 10.0)
    with pytest.raises(InfeasibleActionError, match="at the depot only"):
        env.step(wait)


def test_the_last_vehicle_serves_everyone():
    env = make(line([4.0, 4.0], [10.0, 20.0], vehicles=2))
    info, _, _ = play(env, [0])  # vehicle 0 ends its day
    assert info["vehicle"] == 1
    assert not info["action_mask"][0]
    with pytest.raises(InfeasibleActionError, match="last vehicle"):
        env.step(0)


@pytest.mark.parametrize("wait_at", ["depot", "anywhere"])
@pytest.mark.parametrize("vehicles", [1, 2, 4])
def test_random_days_serve_everyone(vehicles: int, wait_at: str):
    rng = np.random.default_rng(vehicles)
    dist = {"dist": "discrete_uniform", "center": "from_instance", "half_width": 5, "floor": 1}
    split = 0
    env = None
    for seed in range(40):
        n = int(rng.integers(1, 9))
        instance = Instance(
            name="square",
            source="test",
            demands=np.r_[0.0, rng.choice([5.0, 10.0, 15.0], n)],
            coords=rng.integers(0, 60, (n + 1, 2)).astype(float),
            vehicle_types=({"capacity": 12.0, "count": vehicles},),
            extra={"max_route_duration": 90.0},
        )
        env = make(instance, dist=dist, routing={"wait_at": wait_at})
        random_masked_rollout(env, rng, seed=seed)
        check(env)
        assert not env.event_log.of_kind("unserved")
        split += len(env.event_log.of_kind("failure"))
    assert split > 20
    assert env is not None
    assert check_non_anticipativity(env, seed=1) > 0


def test_what_the_spec_requires():
    instance = line([4.0], [10.0], vehicles=1)
    with pytest.raises(ConfigError, match="something to wait for"):
        make(
            instance,
            recourse={"capacity_failure": {"serve": "what_fits", "remainder": "come_back"}},
            objective={"distance": 1.0, "overtime": 1.0, "unserved": 1.0},
        )
    with pytest.raises(ConfigError, match="`idle` cost needs"):
        make(instance, routing={"wait": "next_event"})
