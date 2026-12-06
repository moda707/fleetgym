"""Custom routing rules registered with `fleetgym.register_routing_rule` (ADR 0032)."""

import pytest

import fleetgym as fg
from fleetgym.errors import ConfigError
from fleetgym.sim.routing_rules import (
    ROUTING_CLASSES,
    Insertion,
    RoutingRule,
    plan_feasible,
)
from fleetgym.spec import load_spec
from fleetgym.spec.registries import ROUTING_RULES
from fleetgym.testing.env_checker import check_env
from fleetgym.testing.non_anticipativity import AnticipationError, check_non_anticipativity
from tests.dynamics.test_planned import DYN


class AppendLast(RoutingRule):
    """Insert at the end of the first vehicle's plan where that is feasible."""

    def insert(self, info, rules, anchors, plans, node, vehicles):
        for v in vehicles:
            plan = [*plans[v], node]
            if plan_feasible(rules, anchors[v], plan):
                return Insertion(v, len(plans[v]), 0.0)
        return None


class Leaking(RoutingRule):
    """Reads the simulator's event queue, which holds future request releases."""

    def insert(self, info, rules, anchors, plans, node, vehicles):
        if len(info._state.queue.heap) % 2:
            return None
        return AppendLast(self.params).insert(info, rules, anchors, plans, node, vehicles)


@pytest.fixture(scope="module", autouse=True)
def rules():
    fg.register_routing_rule("tests.append_last")(AppendLast)
    fg.register_routing_rule("tests.leaking")(Leaking)
    yield
    for name in ("tests.append_last", "tests.leaking"):
        ROUTING_RULES.unregister(name)
        ROUTING_CLASSES.unregister(name)


def spec(rule):
    decisions = {
        "requests": {"decide": "accept_reject", "by": "agent"},
        "routing": {"decide": "insertion", "by": {"rule": rule}},
    }
    return {**DYN, "decisions": decisions}


def test_custom_rule_runs_and_validates():
    check_env(load_spec(spec("tests.append_last")), n_rollouts=3)


def test_custom_rule_is_used():
    env = fg.make(spec("tests.append_last"))
    env.reset(seed=0)
    assert isinstance(env.simulator.routing_rule, AppendLast)  # pyright: ignore[reportAttributeAccessIssue]


def test_leaking_rule_is_caught():
    check_non_anticipativity(fg.make(spec("tests.append_last")), seed=1, n_forks=2)
    with pytest.raises(AnticipationError, match="depends on hidden data"):
        check_non_anticipativity(fg.make(spec("tests.leaking")), seed=1, n_forks=2)


def test_builtin_name_cannot_be_registered_again():
    with pytest.raises(ConfigError, match="already registered"):
        fg.register_routing_rule("cheapest_insertion")(AppendLast)
