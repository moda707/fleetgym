"""The `decisions` section: composition, shorthand and inheritance (ADR 0028)."""

import pytest
import yaml
from pydantic import ValidationError

from fleetgym.errors import ConfigError
from fleetgym.spec import load_spec
from fleetgym.spec.models import DecisionsSpec
from tests.families import spec_for

PLANNED_SHORT = {"interface": "accept_reject", "routing": "cheapest_insertion"}
PLANNED_FULL = {
    "requests": {"decide": "accept_reject", "by": "agent", "when": "on_release"},
    "routing": {"by": {"rule": "cheapest_insertion"}},
}


@pytest.mark.parametrize(
    ("short", "full"),
    [
        ({"interface": "next_node"}, {"routing": {"by": "agent", "action": "next_node"}}),
        ({"interface": "next_node"}, {}),
        (PLANNED_SHORT, PLANNED_FULL),
        (
            {
                "interface": "assign",
                "routing": "cheapest_insertion",
                "request_epochs": "on_vehicle_arrival",
            },
            {
                "requests": {"decide": "assign", "when": "on_vehicle_arrival"},
                "routing": {"by": {"rule": "cheapest_insertion"}},
            },
        ),
        ({"interface": "ev_route"}, {"routing": {"action": "ev_route"}}),
    ],
)
def test_shorthand_equals_the_full_form(short, full):
    assert DecisionsSpec.model_validate(short) == DecisionsSpec.model_validate(full)


def test_the_dump_is_the_full_form_and_round_trips():
    spec = spec_for("DVRP-v1")
    dumped = spec.model_dump(mode="json")["decisions"]
    assert "interface" not in dumped and dumped["requests"]["decide"] == "accept_reject"
    assert DecisionsSpec.model_validate(dumped) == spec.decisions
    assert spec.decisions.interface == "accept_reject"
    assert spec.decisions.routing_rule is not None
    assert spec.decisions.routing_rule.name == "cheapest_insertion"


def test_both_forms_of_a_model_have_one_hash():
    short = spec_for("DVRP-v1", decisions=PLANNED_SHORT)
    full = spec_for("DVRP-v1", decisions=PLANNED_FULL)
    assert short.content_hash() == full.content_hash()


def test_a_child_may_use_the_other_form_than_its_parent(tmp_path):
    # Parent in the shorthand (DVRP-v1), child in the full form.
    full = spec_for("DVRP-v1", decisions={**PLANNED_FULL, "requests": {"decide": "assign"}})
    assert full.decisions.interface == "assign"
    # Parent in the full form, child in the shorthand.
    parent = tmp_path / "Parent-v1.yaml"
    parent.write_text(yaml.safe_dump(full.model_dump(mode="json")), encoding="utf-8")
    child = load_spec({"extends": str(parent), "decisions": {"interface": "next_node"}})
    assert child.decisions.interface == "next_node" and child.decisions.requests is None


@pytest.mark.parametrize(
    ("decisions", "message"),
    [
        ({"interface": "next_node", "requests": {"decide": "assign"}}, "shorthand"),
        ({"interface": "accept_reject"}, "requires `routing`"),
        ({"interface": "next_node", "request_epochs": "on_vehicle_arrival"}, "request interfaces"),
        ({"interface": "plan"}, "reserved"),
        ({"routing": "cheapest_insertion"}, "belongs to the shorthand"),
        ({"request_epochs": "on_vehicle_arrival"}, "belongs to the shorthand"),
        ({"routing": {"by": {"rule": "cheapest_insertion"}}}, "no decision is taken by the agent"),
        (
            {"routing": {"by": {"rule": "cheapest_insertion"}, "action": "next_node"}},
            "applies only",
        ),
        ({"requests": {"decide": "accept_reject", "when": "at_epoch"}}, "periodic"),
        ({"routing": {"by": {"rule": "nowhere"}}, "requests": {"decide": "assign"}}, "nowhere"),
    ],
)
def test_invalid_compositions(decisions, message):
    with pytest.raises(ValidationError, match=message):
        DecisionsSpec.model_validate(decisions)


def test_errors_carry_the_key_path():
    with pytest.raises(ConfigError, match="decisions"):
        spec_for("DVRP-v1", decisions={"routing": "nowhere_rule"})
