"""Custom cost components registered with `fleetgym.register_cost_component` (ADR 0032)."""

import numpy as np
import pytest

import fleetgym as fg
from fleetgym.errors import ConfigError
from fleetgym.eval import evaluate, report_card
from fleetgym.sim.costs import COST_CLASSES, CostComponent
from fleetgym.spec.registries import COST_COMPONENTS
from fleetgym.testing.strategies import random_masked_rollout
from fleetgym.testing.validator import validate
from tests.families import spec_for


class Stops(CostComponent):
    """One unit per service start."""

    def cost(self, row, info):
        return 1.0 if row["kind"] == "service_start" else 0.0


def count_serves(rows, instance):
    return float(sum(row["kind"] == "service_start" for row in rows))


@pytest.fixture(scope="module", autouse=True)
def components():
    fg.register_cost_component("tests.stops")(Stops)
    fg.register_cost_component("tests.checked_stops", validator=count_serves)(Stops)
    yield
    for name in ("tests.stops", "tests.checked_stops"):
        COST_COMPONENTS.unregister(name)
        COST_CLASSES.unregister(name)


def cvrp(component):
    return spec_for("CVRP-v1", objective={"distance": 1.0, component: 2.0})


def rollout(component, seed=0):
    env = fg.make(cvrp(component))
    random_masked_rollout(env, np.random.default_rng(seed), seed=seed)
    return env


def test_custom_component_is_charged_and_rewarded():
    env = rollout("tests.stops")
    serves = len(env.event_log.of_kind("service_start"))
    charged = [r for r in env.event_log.of_kind("cost") if r["component"] == "tests.stops"]
    assert serves > 0 and sum(r["amount"] for r in charged) == serves
    report = validate(env.event_log, env.problem_spec, env.base_instance)
    assert report.ok, report.violations
    assert report.unvalidated == ["tests.stops"]
    assert report.costs["tests.stops"] == serves


def test_validator_function_checks_the_logged_amount():
    env = rollout("tests.checked_stops")
    report = validate(env.event_log, env.problem_spec, env.base_instance)
    assert report.ok and report.unvalidated == []
    log = env.event_log.copy()
    row = next(r for r in log.rows if r.get("component") == "tests.checked_stops")
    row["amount"] += 1.0
    assert not validate(log, env.problem_spec, env.base_instance).ok


def test_info_costs_carry_the_component():
    env = fg.make(cvrp("tests.stops"))
    env.reset(seed=0)
    total = 0.0
    rng = np.random.default_rng(0)
    done = False
    while not done:
        _, _, terminated, truncated, info = env.step(
            int(rng.choice(np.flatnonzero(env.action_masks())))
        )
        total += info["costs"].get("tests.stops", 0.0)
        done = terminated or truncated
    assert total == len(env.event_log.of_kind("service_start"))


def test_report_card_flags_unvalidated_components():
    from fleetgym.baselines.nearest import NearestNeighbor

    card = report_card(evaluate(cvrp("tests.stops"), NearestNeighbor(), seeds=[0, 1]))
    assert card["unvalidated_costs"] == ["tests.stops"]
    card = report_card(evaluate(cvrp("tests.checked_stops"), NearestNeighbor(), seeds=[0]))
    assert card["unvalidated_costs"] == []


def test_builtin_name_cannot_be_registered_again():
    with pytest.raises(ConfigError, match="already registered"):
        fg.register_cost_component("distance")(Stops)
