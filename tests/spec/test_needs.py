"""What a problem needs from its instances, the generator template, and the instance checker."""

from __future__ import annotations

import runpy
from pathlib import Path

import numpy as np
import pytest

import fleetgym as fg
from fleetgym.cli.__main__ import main
from fleetgym.data import DynamicGenerator, StochasticGenerator
from fleetgym.spec.needs import generator_template, instance_needs
from fleetgym.testing.instance_checker import InstanceCheckError, check_instances

SHIFT = {
    "extends": "SVRP-v1",
    "fleet": {"sizing": "fixed"},
    "constraints": {"route_duration": {"mode": "soft"}},
    "objective": {"distance": 1.0, "overtime": 2.0, "unserved": 1000.0},
}


class Full(StochasticGenerator, DynamicGenerator):
    """Everything any of the problems below may need."""

    def __init__(self, customers=6):
        self.customers = customers

    def nodes(self, parts, rng):
        return {"coords": np.vstack([[50.0, 50.0], rng.uniform(0, 100, (self.customers, 2))])}

    def demands(self, parts, rng):
        return np.r_[0.0, rng.integers(1, 6, self.customers)]

    def fleet(self, parts, rng):
        return {"vehicle_types": [{"capacity": 15.0, "count": 3}]}

    def time_windows(self, parts, rng):
        return np.tile([0.0, 1000.0], (self.customers + 1, 1))

    def fields(self, parts, rng):
        return {"max_route_duration": 300.0}

    def distributions(self, instance, rng):
        return {"demand": {"dist": "poisson", "mean": "demand"}}

    def dynamics(self, instance, rng):
        return {
            "arrivals": {"process": "poisson", "rate": 0.01},
            "request.location": {"dist": "uniform", "low": 0, "high": 100},
            "request.demand": {"dist": "fixed", "value": 1},
        }


def test_needs_name_the_field_the_method_and_the_reason():
    needs = {n.field: n for n in instance_needs(fg.load_spec(SHIFT))}
    assert set(needs) == {
        "coords",
        "demands",
        "vehicle_types",
        "vehicle_types.capacity",
        "vehicle_types.count",
        "max_route_duration",
        "distributions.demand",
    }
    assert needs["max_route_duration"].hook == "fields"
    assert needs["max_route_duration"].why == "constraints.route_duration.max"


@pytest.mark.parametrize("spec", ["CVRP-v1", "VRPTW-v1", "SVRP-v1", "DVRP-v1", SHIFT])
def test_filling_in_the_template_is_enough(spec, tmp_path: Path):
    """The template asks for neither too little nor too much: filled in, the instances fit."""
    loaded = fg.load_spec(spec)
    file = tmp_path / "days.py"
    file.write_text(generator_template(loaded, "Days"))
    template = runpy.run_path(str(file))["Days"]
    with pytest.raises(InstanceCheckError, match=r"`nodes`: not written yet .*coords"):
        check_instances(loaded, template())
    asked = {name for name in vars(template) if hasattr(Full, name) and not name.startswith("_")}
    filled = type("Filled", (template,), {name: vars(Full)[name] for name in asked})
    report = check_instances(loaded, filled(customers=6), n=5)
    assert report.nodes == (7, 7) and "5 instances fit" in str(report)
    assert {n.hook for n in instance_needs(loaded)} | {"fleet"} == asked


class Without(Full):
    def time_windows(self, parts, rng):  # pyright: ignore[reportIncompatibleMethodOverride]
        return None

    def dynamics(self, instance, rng):
        return {"arrivals": {"process": "poisson", "rate": 0.01}}


class Unseeded(Full):
    def demands(self, parts, rng):
        return np.r_[0.0, np.random.default_rng().uniform(1, 5, self.customers)]


class Broken(Full):
    def demands(self, parts, rng):
        return np.r_[0.0, rng.integers(1, 6, self.customers)] * self.scale  # pyright: ignore[reportAttributeAccessIssue]


def test_every_problem_is_listed_at_once_with_the_method_to_change():
    with pytest.raises(InstanceCheckError) as error:
        check_instances("DVRP-v1", Without())
    message = str(error.value)
    assert "`time_windows`: time_windows is missing; the problem needs it" in message
    assert "`dynamics`: distributions.request.location is missing" in message
    assert "`dynamics`: distributions.request.demand is missing" in message
    with pytest.raises(InstanceCheckError, match=r"the same seed gives other instances"):
        check_instances("SVRP-v1", Unseeded())
    with pytest.raises(InstanceCheckError, match=r"`demands`: AttributeError.*scale"):
        check_instances("SVRP-v1", Broken())
    with pytest.raises(InstanceCheckError, match="there are no instances"):
        check_instances("SVRP-v1", [])


def test_customers_nobody_can_serve_are_a_warning():
    class Heavy(Full):
        def demands(self, parts, rng):
            return np.r_[0.0, np.full(self.customers, 99.0)]

    assert "cannot be served" in check_instances("CVRP-v1", Heavy(), n=2, episodes=0).warnings[0]


def test_a_list_or_a_folder_is_checked_like_a_generator(tmp_path: Path):
    assert check_instances("SVRP-v1", Full().instances(3, seed=1)).n == 3
    data = Full().generate(4, seed=1, folder=tmp_path / "days")
    assert check_instances("SVRP-v1", data.root).n == check_instances("SVRP-v1", data).n == 4


def test_commands(tmp_path: Path, capsys):
    file = tmp_path / "days.py"
    assert main(["template", "SVRP-v1", "--name", "Days", "--out", str(file)]) == 0
    assert f"--instances {file}:Days" in capsys.readouterr().out
    assert main(["template", "SVRP-v1", "--out", str(file)]) == 1  # never overwritten
    assert main(["validate", "SVRP-v1", "--instances", f"{file}:Days"]) == 1
    assert "not written yet" in capsys.readouterr().err
    good = f"{Path(__file__)}:Full"
    assert main(["validate", "SVRP-v1", "--instances", good]) == 0
    assert "20 instances fit the problem" in capsys.readouterr().out
    assert main(["validate", "SVRP-v1", "--instances", f"{file}:Nobody"]) == 1
