"""Uncertain values together with requests arriving during the day."""

import numpy as np
import pytest

import fleetgym as fg
from fleetgym.errors import NotInScopeError
from fleetgym.spec import load_spec
from fleetgym.testing.non_anticipativity import check_non_anticipativity
from fleetgym.testing.random_play import random_masked_rollout
from fleetgym.testing.validator import validate
from tests.dynamics.test_planned import planned_decisions
from tests.families import instance_source

AGENT_ROUTES = {"requests": None, "routing": {"decide": "next_node", "when": "vehicle_free"}}


def data(**changes):
    out = {
        "extends": "DVRP-v1",
        "instance_source": instance_source("dvrp"),
        "fleet": {"sizing": "fixed", "types": [{"name": "van", "capacity": 25.0, "count": 4}]},
        "dynamics": {"max_requests": 60, "overflow": "reject"},
        "uncertainty": {
            "demand": {"dist": "poisson", "mean": "from_instance", "revealed": "on_arrival"}
        },
        "recourse": {"capacity_failure": "return_to_depot", "time_window_failure": "skip"},
        "decisions": AGENT_ROUTES,
        "objective": {"distance": 1.0, "unserved": 100.0, "rejected": 100.0, "overtime": 1.0},
    }
    out.update(changes)
    return out


def test_random_demands_of_requests_validate_and_fail_sometimes():
    env = fg.make(load_spec(data()))
    failures = 0
    for seed in range(6):
        random_masked_rollout(env, np.random.default_rng(seed), seed=seed)
        report = validate(env.event_log, env.problem_spec, env.base_instance, scenario=env.scenario)
        assert report.ok, report
        failures += len(env.event_log.of_kind("failure"))
    assert failures > 0


def test_a_request_s_demand_is_the_mean_of_its_realized_demand():
    env = fg.make(load_spec(data()))
    expected, realized = [], []
    for seed in range(30):
        env.reset(seed=seed)
        scenario = env.scenario
        assert scenario is not None
        release = scenario["request.release"]
        slots = np.flatnonzero(np.isfinite(release) & (release > 0))
        expected += scenario["request.demand"][slots].tolist()
        realized += scenario["demand"][slots].tolist()
    assert np.mean(realized) == pytest.approx(np.mean(expected), rel=0.05)


def test_forks_keep_what_is_revealed_and_are_non_anticipative():
    env = fg.make(load_spec(data()))
    env.reset(seed=2)
    rng = np.random.default_rng(2)
    for _ in range(25):
        if env.epoch is None:
            break
        env.step(int(rng.choice(np.flatnonzero(env.action_masks()))))
    fork = env.fork(seed=7)
    revealed = env.simulator.revealed_masks()["demand"]
    assert env.scenario is not None and fork.scenario is not None
    np.testing.assert_array_equal(
        fork.scenario["demand"][revealed], env.scenario["demand"][revealed]
    )
    check_non_anticipativity(fg.make(load_spec(data())), seed=3)


def test_random_service_times_with_requests():
    spec = load_spec(
        data(
            uncertainty={
                "service_time": {"dist": "exponential", "mean": 5.0, "revealed": "on_completion"}
            },
            recourse={},
        )
    )
    env = fg.make(spec)
    for seed in range(3):
        random_masked_rollout(env, np.random.default_rng(seed), seed=seed)
        report = validate(env.event_log, env.problem_spec, env.base_instance, scenario=env.scenario)
        assert report.ok, report


def test_what_is_still_out_of_scope():
    planned = load_spec(data(decisions=planned_decisions("accept_reject"), recourse={}))
    with pytest.raises(NotInScopeError):
        fg.make(planned).reset(seed=0)
    travel = data(
        uncertainty={
            "travel_time": {
                "dist": "gamma_per_distance",
                "shape": 1.0,
                "scale": 1.0,
                "revealed": "on_arrival",
            }
        },
        recourse={"time_window_failure": "skip"},
    )
    with pytest.raises(NotInScopeError, match="travel times with dynamic"):
        fg.make(load_spec(travel)).reset(seed=0)
