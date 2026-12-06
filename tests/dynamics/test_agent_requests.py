"""The agent decides on requests and routes (ADR 0028, M18b).

Bent and Van Hentenryck's two settings: flexible (``accept_reject`` + ``next_node``; any vehicle
serves an accepted request) and commitment (``assign`` + ``next_node`` + ``commitment: vehicle``;
only the assigned vehicle serves it).
"""

import numpy as np
import pytest

import fleetgym as fg
from fleetgym.envs.env import FleetGymEnv
from fleetgym.errors import ConfigError, InfeasibleActionError, NotInScopeError
from fleetgym.interfaces.accept_reject import ACCEPT, REJECT
from fleetgym.sim.state import RequestStatus
from fleetgym.spec.models import ProblemSpec
from fleetgym.testing.env_checker import check_env
from fleetgym.testing.non_anticipativity import check_non_anticipativity
from fleetgym.testing.strategies import random_masked_rollout
from fleetgym.testing.validator import validate
from tests.families import spec_for

OBJECTIVE = {"distance": 1.0, "rejected": 50.0, "unserved": 100.0}


def setting(decide: str, **requests) -> ProblemSpec:
    return spec_for(
        "DVRP-v1",
        decisions={
            "requests": {"decide": decide, **requests},
            "routing": {"by": "agent", "decide": "next_node"},
            "commitment": "vehicle" if decide == "assign" else "next_stop",
        },
        objective=OBJECTIVE,
    )


FLEXIBLE = setting("accept_reject")
COMMITMENT = setting("assign")


def run_to_request(env: FleetGymEnv, policy) -> None:
    """Step with ``policy(env)`` until a request epoch."""
    while env.epoch is not None and env.epoch.kind != "requests":
        env.step(policy(env))


def first_valid(env: FleetGymEnv) -> int:
    return int(np.flatnonzero(env.action_masks())[0])


def test_interfaces_of_the_two_settings():
    assert FLEXIBLE.decisions.interface == "accept_reject+next_node"
    assert COMMITMENT.decisions.interface == "assign+next_node"


@pytest.mark.parametrize(
    ("decide", "commitment"), [("assign", "next_stop"), ("accept_reject", "vehicle")]
)
def test_commitment_must_match_the_request_decision(decide, commitment):
    with pytest.raises(ConfigError, match="commitment"):
        spec_for(
            "DVRP-v1",
            decisions={
                "requests": {"decide": decide},
                "routing": {"by": "agent", "decide": "next_node"},
                "commitment": commitment,
            },
            objective=OBJECTIVE,
        )


def test_requests_are_decided_before_any_vehicle_moves():
    env = fg.make(FLEXIBLE)
    env.reset(seed=0)
    sim = env.simulator
    while env.epoch is not None:
        if sim.state.request_queue:
            assert env.epoch.kind == "requests" and env.epoch.node == sim.state.request_queue[0]
        env.step(first_valid(env))


def test_reject_closes_and_accept_opens_a_request():
    env = fg.make(FLEXIBLE)
    env.reset(seed=0)
    assert env.epoch is not None and env.epoch.kind == "requests"
    mask = env.action_masks()
    assert mask[REJECT] and mask[ACCEPT] and not mask[2] and mask.size > 3
    rejected = env.epoch.node
    env.step(REJECT)
    assert env.simulator.state.request_status[rejected] == RequestStatus.REJECTED
    run_to_request(env, first_valid)
    accepted = env.epoch.node
    env.step(ACCEPT)
    assert env.simulator.state.request_status[accepted] == RequestStatus.PENDING
    if env.epoch is not None and env.epoch.kind == "routing":
        assert not env.action_masks()[rejected]


def test_only_the_assigned_vehicle_may_serve():
    env = fg.make(COMMITMENT)
    env.reset(seed=0)
    assert env.epoch is not None and env.epoch.kind == "requests"
    node = env.epoch.node
    env.step(1)  # assign to vehicle 1
    assert env.simulator.state.assigned_to[node] == 1
    for _ in range(200):
        epoch = env.epoch
        if epoch is None:
            break
        if epoch.kind == "routing":
            assert env.action_masks()[node] == (
                epoch.vehicle == 1
                and env.simulator.state.request_status[node] == RequestStatus.PENDING
                and env.simulator.mask(1)[node]
            )
        env.step(first_valid(env))


def test_a_routing_decision_while_a_request_waits_is_refused():
    env = fg.make(FLEXIBLE)
    env.reset(seed=0)
    from fleetgym.sim.decisions import Wait

    with pytest.raises(InfeasibleActionError, match="awaits a decision"):
        env.simulator.apply(Wait(0))


@pytest.mark.parametrize("spec", [FLEXIBLE, COMMITMENT], ids=["flexible", "commitment"])
def test_rollouts_validate_and_clones_replay(spec):
    env = fg.make(spec)
    for seed in range(4):
        random_masked_rollout(env, np.random.default_rng(seed), seed=seed)
        report = validate(env.event_log, spec, env.base_instance, scenario=env.scenario)
        assert report.ok, report.violations[:3]
    env.reset(seed=1)
    rng = np.random.default_rng(1)
    for _ in range(3):
        env.step(int(rng.choice(np.flatnonzero(env.action_masks()))))
    twin = env.clone()
    for e in (env, twin):
        r = np.random.default_rng(7)
        while e.epoch is not None:
            e.step(int(r.choice(np.flatnonzero(e.action_masks()))))
    assert env.event_log.digest() == twin.event_log.digest()


@pytest.mark.parametrize("spec", [FLEXIBLE, COMMITMENT], ids=["flexible", "commitment"])
def test_env_checks_and_non_anticipativity(spec):
    check_env(spec, n_rollouts=3)
    assert check_non_anticipativity(fg.make(spec), seed=0, n_forks=2) > 0


def test_validator_catches_serving_by_another_vehicle():
    env = fg.make(COMMITMENT)
    random_masked_rollout(env, np.random.default_rng(0), seed=0)
    log = env.event_log.copy()
    served = {(r["vehicle"], r["node"]) for r in log.of_kind("service_start")}
    accept = next(
        r for r in log.rows if r["kind"] == "accept" and (r["vehicle"], r["node"]) in served
    )
    accept["vehicle"] = 1 - accept["vehicle"]
    assert not validate(log, COMMITMENT, env.base_instance, scenario=env.scenario).ok


def test_validator_catches_serving_an_undecided_request():
    env = fg.make(FLEXIBLE)
    random_masked_rollout(env, np.random.default_rng(0), seed=0)
    log = env.event_log.copy()
    served = {r["node"] for r in log.of_kind("service_start")}
    accept = next(r for r in log.rows if r["kind"] == "accept" and r["node"] in served)
    log.rows.remove(accept)
    assert not validate(log, FLEXIBLE, env.base_instance, scenario=env.scenario).ok


def test_out_of_scope_combinations():
    spec = setting("accept_reject", when="on_vehicle_arrival")
    env = fg.make(spec)
    with pytest.raises(NotInScopeError, match="on release"):
        env.reset(seed=0)
