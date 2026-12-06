"""The `decisions` section: one form, `decide`, `by` and `when` per decision (ADR 0028, 0036)."""

import pytest
import yaml
from pydantic import ValidationError

from fleetgym.errors import ConfigError
from fleetgym.spec import load_spec
from fleetgym.spec.models import DecisionsSpec
from tests.families import spec_for

PLANNED = {
    "requests": {"decide": "accept_reject", "by": "agent", "when": "on_release"},
    "routing": {"decide": "insertion", "by": {"rule": "cheapest_insertion"}},
}


@pytest.mark.parametrize(
    ("written", "full"),
    [
        ({}, {"routing": {"decide": "next_node", "by": "agent", "when": "vehicle_free"}}),
        ({"routing": {"by": "agent"}}, {"routing": {"decide": "next_node"}}),
        (
            {
                "requests": {"decide": "accept_reject"},
                "routing": {"by": {"rule": "cheapest_insertion"}},
            },
            PLANNED,
        ),
        (
            {
                "routing": {"decide": "dispatch", "when": "periodic", "period": 5.0},
                "commitment": "route",
            },
            {
                "routing": {
                    "decide": "dispatch",
                    "by": "agent",
                    "when": "periodic",
                    "period": 5.0,
                    "builder": {"rule": "cheapest_insertion"},
                },
                "commitment": "route",
            },
        ),
    ],
)
def test_defaults_fill_the_full_form(written, full):
    assert DecisionsSpec.model_validate(written) == DecisionsSpec.model_validate(full)


@pytest.mark.parametrize(
    ("routing", "epochs"),
    [
        ({"when": "vehicle_free"}, "on_event"),
        ({"when": "sequential"}, "sequential"),
    ],
)
def test_the_simulators_epoch_mode_follows_routing_when(routing, epochs):
    assert DecisionsSpec.model_validate({"routing": routing}).epochs == epochs


def test_the_dump_round_trips():
    spec = spec_for("DVRP-v1")
    dumped = spec.model_dump(mode="json")["decisions"]
    assert set(dumped) == {"requests", "routing", "layers", "commitment", "observation"}
    assert dumped["routing"]["decide"] == "insertion" and dumped["routing"]["when"] is None
    assert DecisionsSpec.model_validate(dumped) == spec.decisions
    assert spec.decisions.interface == "accept_reject"
    assert spec.decisions.routing_rule is not None
    assert spec.decisions.routing_rule.name == "cheapest_insertion"


def test_a_child_that_decides_something_else_replaces_the_parents_decision(tmp_path):
    # DVRP-v1 routes by a rule; the child's agent routing does not inherit the rule.
    child = spec_for(
        "DVRP-v1",
        decisions={"requests": None, "routing": {"decide": "next_node"}},
        objective={"distance": 1.0, "unserved": 100.0},
    )
    assert child.decisions.interface == "next_node" and child.decisions.requests is None
    # A parent with plan choice: the child's next_node does not inherit `candidates`.
    parent = tmp_path / "Parent-v1.yaml"
    plans = spec_for(
        "DVRP-v1",
        decisions={"routing": {"decide": "plan_choice", "by": "agent", "candidates": 3}},
    )
    parent.write_text(yaml.safe_dump(plans.model_dump(mode="json")), encoding="utf-8")
    child = load_spec(
        {
            "extends": str(parent),
            "decisions": {"routing": {"decide": "next_node"}},
            "objective": {"distance": 1.0, "rejected": 50.0, "unserved": 100.0},
        }
    )
    assert child.decisions.interface == "accept_reject+next_node"
    assert child.decisions.routing.candidates is None
    # Changing only `when` keeps the rest of the parent's decision.
    seq = load_spec({"extends": "CVRP-v1", "decisions": {"routing": {"when": "vehicle_free"}}})
    assert seq.decisions.routing.decide == "next_node" and seq.decisions.epochs == "on_event"


@pytest.mark.parametrize(
    ("decisions", "message"),
    [
        ({"interface": "next_node"}, "was removed"),
        ({"epochs": "on_event"}, "was removed"),
        ({"period": 5.0}, "was removed"),
        ({"request_epochs": "on_vehicle_arrival"}, "was removed"),
        ({"routing": "cheapest_insertion"}, "was removed"),
        ({"routing": {"action": "next_node"}}, "now `routing.decide`"),
        ({"routing": {"by": {"rule": "cheapest_insertion"}}}, "no decision is taken by the agent"),
        (
            {"routing": {"by": {"rule": "cheapest_insertion"}, "decide": "next_node"}},
            "agent decision",
        ),
        ({"routing": {"decide": "insertion"}}, "done by a rule"),
        (
            {
                "routing": {
                    "decide": "insertion",
                    "by": {"rule": "cheapest_insertion"},
                    "when": "vehicle_free",
                }
            },
            "takes no `when`",
        ),
        ({"routing": {"decide": "next_node", "when": "periodic", "period": 5.0}}, "needs `when"),
        (
            {"routing": {"decide": "dispatch"}, "commitment": "route"},
            "`routing.period` is required",
        ),
        ({"requests": {"decide": "accept_reject", "when": "periodic"}}, "`requests.period`"),
        ({"routing": {"by": {"rule": "nowhere"}}, "requests": {"decide": "assign"}}, "nowhere"),
    ],
)
def test_invalid_compositions(decisions, message):
    with pytest.raises(ValidationError, match=message):
        DecisionsSpec.model_validate(decisions)


def test_periodic_request_decisions_are_reserved():
    with pytest.raises(ConfigError, match=r"decisions\.requests\.when"):
        spec_for(
            "DVRP-v1",
            decisions={"requests": {"decide": "accept_reject", "when": "periodic", "period": 30.0}},
        )


def test_errors_carry_the_key_path():
    with pytest.raises(ConfigError, match="decisions"):
        spec_for("DVRP-v1", decisions={"routing": "nowhere_rule"})
