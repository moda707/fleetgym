"""Request rules with agent routing (`requests.by: {rule: ...}`, ADR 0028 and 0032)."""

import numpy as np
import pytest
from pydantic import NonNegativeFloat

import fleetgym as fg
from fleetgym.errors import ConfigError
from fleetgym.sim.request_rules import REQUEST_RULE_CLASSES, RequestRule
from fleetgym.spec.models import FrozenModel
from fleetgym.spec.registries import REQUEST_RULES
from fleetgym.testing.env_checker import check_env
from fleetgym.testing.non_anticipativity import AnticipationError, check_non_anticipativity
from fleetgym.testing.strategies import random_masked_rollout
from fleetgym.testing.validator import validate
from tests.families import spec_for


class RadiusParams(FrozenModel):
    radius: NonNegativeFloat


class NearDepot(RequestRule):
    def accept(self, info, node):
        return bool(info.distances[0, node] <= self.params.radius)


class Leaking(RequestRule):
    """Accepts when the number of queued events (future releases among them) is even."""

    def accept(self, info, node):
        return len(info._state.queue.heap) % 2 == 0


@pytest.fixture(scope="module", autouse=True)
def rules():
    fg.register_request_rule("tests.near_depot", params=RadiusParams)(NearDepot)
    fg.register_request_rule("tests.leaking")(Leaking)
    yield
    for name in ("tests.near_depot", "tests.leaking"):
        REQUEST_RULES.unregister(name)
        REQUEST_RULE_CLASSES.unregister(name)


def spec(rule, objective=None):
    return spec_for(
        "DVRP-v1",
        decisions={
            "requests": {"decide": "accept_reject", "by": rule},
            "routing": {"by": "agent", "decide": "next_node"},
        },
        objective=objective or {"distance": 1.0, "rejected": 50.0, "unserved": 100.0},
    )


NEAR = {"rule": "tests.near_depot", "radius": 40.0}


def test_rule_parameters_come_from_the_spec():
    s = spec(NEAR)
    assert s.decisions.interface == "next_node"
    assert s.decisions.request_rule is not None
    assert s.decisions.request_rule.params.radius == 40.0  # pyright: ignore[reportAttributeAccessIssue]


def test_rejected_requests_are_closed_and_never_served():
    env = fg.make(spec(NEAR))
    random_masked_rollout(env, np.random.default_rng(0), seed=0)
    log = env.event_log
    rejected = {r["node"] for r in log.of_kind("reject") if r.get("component") == "rule"}
    served = {r["node"] for r in log.of_kind("service_start")}
    distances = env.simulator.info.distances
    assert rejected and not rejected & served
    assert all(distances[0, n] > 40.0 for n in rejected)
    assert validate(log, env.problem_spec, env.base_instance, scenario=env.scenario).ok


def test_the_validator_rejects_serving_a_rejected_request():
    env = fg.make(spec(NEAR))
    random_masked_rollout(env, np.random.default_rng(0), seed=0)
    log = env.event_log.copy()
    rejected = next(r for r in log.rows if r["kind"] == "reject" and r.get("component") == "rule")
    served = next(r for r in log.rows if r["kind"] == "service_start")
    rejected["node"] = served["node"]
    assert not validate(log, env.problem_spec, env.base_instance, scenario=env.scenario).ok


def test_env_checks_pass():
    check_env(spec(NEAR), n_rollouts=3)


def test_leaking_rule_is_caught():
    check_non_anticipativity(fg.make(spec(NEAR)), seed=0, n_forks=2)
    with pytest.raises(AnticipationError, match="request rule"):
        check_non_anticipativity(fg.make(spec({"rule": "tests.leaking"})), seed=0, n_forks=2)


def test_a_rule_that_can_reject_needs_a_rejected_weight():
    env = fg.make(spec(NEAR, objective={"distance": 1.0, "unserved": 100.0}))
    with pytest.raises(ConfigError, match="rejected"):
        env.reset(seed=0)
