"""`fleetgym explain`: a spec in plain words."""

import pytest

from fleetgym.cli.__main__ import main
from fleetgym.spec import REGISTRY, load_spec
from fleetgym.spec.explain import explain
from tests.dynamics.test_dispatch import spec as dispatch_spec
from tests.dynamics.test_plan_choice import spec as plan_choice_spec


@pytest.mark.parametrize("env_id", [e.id for e in REGISTRY.entries()])
def test_every_registered_config_is_explained(env_id):
    text = explain(load_spec(env_id))
    for part in ("Problem", "Information", "Decisions (the MDP)", "Costs and reward"):
        assert part in text


def test_compositions_say_what_an_action_means():
    assert "plan generator proposes up to 4 plans" in explain(plan_choice_spec())
    assert "marks which pending requests leave now" in explain(dispatch_spec())
    assert "known when a vehicle arrives" in explain(load_spec("SVRP-v1"))


def test_cli(capsys):
    assert main(["explain", "DVRP-v1"]) == 0
    assert "requests epoch" in capsys.readouterr().out
