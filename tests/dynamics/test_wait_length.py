"""Waits of a fixed length, limits on waiting, ties between requests, one route per vehicle."""

from __future__ import annotations

import numpy as np
import pytest

import fleetgym as fg
from fleetgym.baselines import CheapestInsertion, NearestNeighbor
from fleetgym.baselines.protocol import run_episode
from fleetgym.constraints.base import CONSTRAINT_CLASSES
from fleetgym.data import Instance
from fleetgym.errors import ConfigError, InfeasibleActionError
from fleetgym.spec.models import FrozenModel
from fleetgym.spec.registries import CONSTRAINTS
from fleetgym.testing.non_anticipativity import check_non_anticipativity
from fleetgym.testing.random_play import random_masked_rollout
from fleetgym.testing.validator import validate


def wait_action(env) -> int:
    """The last action."""
    return env.interface.n_actions - 1


def line(release: list[float], *, vehicles: int = 1, close: float = 100.0, **extra) -> Instance:
    """Depot at 0, customers at 10, 20, ...; one request per customer, at the given times."""
    n = len(release)
    x = 10.0 * np.arange(n + 1)
    return Instance(
        name="line",
        source="test",
        demands=np.r_[0.0, np.ones(n)],
        coords=np.c_[x, np.zeros(n + 1)],
        time_windows=np.tile([0.0, close], (n + 1, 1)),
        vehicle_types=({"capacity": 1.0, "count": vehicles},),
        distributions={"requests": {"release": release, "site": list(range(1, n + 1))}},
        extra=extra,
    )


def make(
    instance: Instance, *, wait=None, fleet=None, constraints=None, requests=None, **decisions
):
    routing = {"decide": "next_node", "by": "agent", "when": "vehicle_free"}
    if wait is not None:
        routing["wait"] = wait
    spec = {
        "extends": "DVRP-v1",
        "network": {"rounding": "none"},
        "fleet": {"sizing": "fixed", **(fleet or {})},
        "constraints": {"time_windows": {"mode": "hard"}, **(constraints or {})},
        "dynamics": {
            "arrivals": {"process": "replay"},
            "initial_requests": "none",
            "cutoff": 50.0,
            "max_requests": 4,
        },
        "decisions": {"requests": requests, "routing": routing, **decisions},
        "objective": {"distance": 1.0, "rejected": 10.0, "unserved": 10.0},
    }
    return fg.make(spec, instance=instance, debug=True)


def valid(env) -> bool:
    return validate(env.event_log, env.problem_spec, env.base_instance, scenario=env.scenario).ok


def test_a_wait_lasts_exactly_its_length():
    env = make(line([7.0]), wait=5)
    _, info = env.reset(seed=0)
    wait = wait_action(env)
    times = [info["time"]]
    for _ in range(3):
        _, _, _, _, info = env.step(wait)
        times.append(info["time"])
    assert times == [0.0, 5.0, 10.0, 15.0]  # the request at 7 does not end a wait
    assert info["action_mask"][1]


def test_next_event_is_the_default():
    env = make(line([7.0]))
    env.reset(seed=0)
    assert env.problem_spec.decisions.routing.wait == "next_event"
    assert env.step(wait_action(env))[4]["time"] == 7.0


def test_a_request_that_arrives_as_the_wait_ends_is_known():
    env = make(line([5.0]), wait=5)
    env.reset(seed=0)
    info = env.step(wait_action(env))[4]
    assert info["time"] == 5.0
    assert info["action_mask"][1]


def test_waiting_is_masked_when_the_vehicle_could_not_return_in_time():
    # Customer at 10, served at 11; the depot closes at 40: a wait of 10 fits twice (11, 21 -> 31)
    # but not from 21 (31 + 10 = 41 > 40).
    env = make(line([1.0], close=40.0), wait=10)
    env.reset(seed=0)
    wait = wait_action(env)
    env.step(wait)  # 0 -> 10
    info = env.step(1)[4]  # arrives at 20
    assert info["time"] == 20.0
    assert info["action_mask"][wait]  # 30, then 10 to drive: back at 40
    info = env.step(wait)[4]
    assert info["time"] == 30.0
    assert not info["action_mask"][wait]


def test_waiting_ends_with_the_day():
    env = make(line([1.0]), wait=20)
    _, info = env.reset(seed=0)
    wait, done, steps = wait_action(env), False, 0
    while not done:
        action = wait if info["action_mask"][wait] else int(np.flatnonzero(info["action_mask"])[0])
        _, _, done, _, info = env.step(action)
        steps += 1
        assert steps < 20
    assert valid(env)


def test_the_length_can_come_from_the_instance():
    env = make(line([7.0], wait=4.0), wait="from_instance")
    env.reset(seed=0)
    assert env.step(wait_action(env))[4]["time"] == 4.0


@pytest.mark.parametrize("vehicles", [1, 3])
def test_random_play_is_valid_and_non_anticipative(vehicles: int):
    env = make(line([3.0, 5.0, 5.0, 31.0], vehicles=vehicles), wait=5)
    for seed in range(10):
        random_masked_rollout(env, np.random.default_rng(seed), seed=seed)
        assert valid(env)
    check_non_anticipativity(env, seed=0)


def test_wait_needs_requests_of_the_day_and_next_node():
    with pytest.raises(ConfigError, match="wait"):
        fg.load_spec({"extends": "CVRP-v1", "decisions": {"routing": {"wait": 5}}})
    with pytest.raises(ConfigError, match="next_node"):
        fg.load_spec({"extends": "DVRP-v1", "decisions": {"routing": {"wait": 5}}})


# ---------------------------------------------------------------- limits on waiting


class _MaxWaits(FrozenModel):
    max: int


@pytest.fixture
def max_waits():
    @fg.register_constraint("test_max_waits", params=_MaxWaits)
    class MaxWaits(fg.Constraint):
        def mask(self, state, info, vehicle, candidates):
            return np.ones(candidates.shape, dtype=bool)

        def allow_wait(self, state, info, vehicle):
            return info.vehicle(vehicle).waits < self.params.max

    yield
    CONSTRAINTS.unregister("test_max_waits")
    CONSTRAINT_CLASSES.unregister("test_max_waits")


def test_a_constraint_limits_consecutive_waits(max_waits):
    env = make(line([0.0, 1.0]), wait=5, constraints={"test_max_waits": {"max": 2}})
    _, info = env.reset(seed=0)
    wait = wait_action(env)
    for _ in range(2):
        assert info["action_mask"][wait]
        info = env.step(wait)[4]
    assert not info["action_mask"][wait]
    with pytest.raises(InfeasibleActionError, match="test_max_waits"):
        env.step(wait)
    info = env.step(1)[4]
    assert info["action_mask"][wait]  # driving starts the count again


def test_a_vehicle_with_nothing_to_serve_may_always_wait(max_waits):
    env = make(line([40.0], vehicles=2), wait=5, constraints={"test_max_waits": {"max": 1}})
    _, info = env.reset(seed=0)
    wait = wait_action(env)
    for _ in range(6):  # ending the day is not an alternative to waiting for work
        assert info["action_mask"][wait]
        info = env.step(wait)[4]


# ---------------------------------------------------------------- ties and single routes


def test_requests_of_the_same_moment_are_known_together():
    env = make(line([5.0, 5.0, 5.0]))
    env.reset(seed=0)
    info = env.step(wait_action(env))[4]
    assert info["time"] == 5.0
    assert info["action_mask"][1:4].all()


def test_tied_requests_are_all_decided_before_a_vehicle_moves():
    env = make(line([5.0, 5.0, 5.0]), requests={"decide": "accept_reject", "by": "agent"})
    env.reset(seed=0)
    obs, _, _, _, info = env.step(wait_action(env))
    kinds = []
    for _ in range(3):
        kinds.append(info["epoch_kind"])
        assert obs["node_valid"][1:4].all()
        obs, _, _, _, info = env.step(1)
    assert kinds == ["requests"] * 3
    assert info["epoch_kind"] == "routing"


@pytest.mark.parametrize(("multi_trip", "served"), [(None, 2), (True, 2), (False, 1)])
def test_multi_trip_false_holds_with_requests_of_the_day(multi_trip, served):
    fleet = {} if multi_trip is None else {"multi_trip": multi_trip}
    env = make(line([0.0, 0.0]), fleet=fleet)
    _, info = env.reset(seed=0)
    done = False
    while not done:  # capacity 1: each trip serves one customer
        allowed = np.flatnonzero(info["action_mask"])
        customers = [a for a in allowed if 1 <= a < wait_action(env)]
        _, _, done, _, info = env.step(int(customers[0] if customers else allowed[0]))
    assert len(env.event_log.of_kind("service_start")) == served
    assert len(env.event_log.of_kind("unserved")) == 2 - served
    assert valid(env)


def test_the_validator_rejects_a_second_trip_of_a_single_trip_fleet():
    env = make(line([0.0, 0.0]))
    env.reset(seed=0)
    for action in (1, 0, 2, 0):
        env.step(action)
    single = make(line([0.0, 0.0]), fleet={"multi_trip": False})
    single.reset(seed=0)
    report = validate(
        env.event_log, single.problem_spec, env.base_instance, scenario=single.scenario
    )
    assert any("multi_trip: false" in v.message for v in report.violations)


@pytest.mark.parametrize("decide", ["accept_reject", "assign"])
def test_baselines_decide_requests_when_the_agent_routes(decide: str):
    more = {"commitment": "vehicle"} if decide == "assign" else {}
    env = make(line([3.0, 5.0], vehicles=2), requests={"decide": decide, "by": "agent"}, **more)
    for policy in (NearestNeighbor(), CheapestInsertion()):
        run_episode(env, policy, seed=0)
        assert len(env.event_log.of_kind("service_start")) == 2
        assert valid(env)
