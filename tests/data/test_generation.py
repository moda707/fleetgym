"""Instance generators (ADR 0034): pipeline, hooks, streams, combination and provenance."""

import json

import numpy as np
import pytest

from fleetgym.data import (
    DeterministicGenerator,
    DynamicGenerator,
    Instance,
    StochasticGenerator,
    read_instance,
    read_instance_set,
)
from fleetgym.errors import ConfigError, InstanceError


class Square(DeterministicGenerator):
    """Customers uniform in a square, integer demands."""

    def __init__(self, customers: int = 6, capacity: float = 30.0) -> None:
        self.customers, self.capacity = customers, capacity

    def nodes(self, parts, rng):
        return {"coords": np.vstack([[50.0, 50.0], rng.uniform(0, 100, (self.customers, 2))])}

    def demands(self, parts, rng):
        return np.concatenate([[0.0], rng.integers(1, 10, size=self.customers)])

    def fleet(self, parts, rng):
        return {"vehicle_types": [{"capacity": self.capacity}]}


class FlatDemands(Square):
    def demands(self, parts, rng):
        return np.concatenate([[0.0], np.full(self.customers, 3.0)])


def test_same_seed_same_instances_and_instances_do_not_depend_on_n():
    a = Square().instances(3, seed=4)
    b = Square().instances(5, seed=4)
    assert [i.content_hash() for i in a] == [i.content_hash() for i in b[:3]]
    c = Square().instances(3, seed=5)
    assert a[0].content_hash() != c[0].content_hash()


def test_overriding_one_hook_leaves_the_other_draws_unchanged():
    square, flat = Square().instances(2, seed=1), FlatDemands().instances(2, seed=1)
    for s, f in zip(square, flat, strict=True):
        assert s.coords is not None and f.coords is not None
        np.testing.assert_array_equal(s.coords, f.coords)
        assert np.all(f.demands[1:] == 3.0)


def test_required_hooks_without_a_source_raise():
    class Empty(DeterministicGenerator):
        pass

    with pytest.raises(NotImplementedError, match="override `nodes`"):
        Empty().instances(1, seed=0)


def solomon_like() -> Instance:
    rng = np.random.default_rng(0)
    n = 6
    return Instance(
        name="r-like",
        source="test",
        demands=np.concatenate([[0.0], rng.integers(1, 9, n - 1)]),
        coords=rng.uniform(0, 50, (n, 2)),
        time_windows=np.column_stack([np.zeros(n), np.full(n, 200.0)]),
        service_times=np.full(n, 10.0),
        vehicle_types=({"capacity": 200.0, "count": 3},),
        extra={"max_route_duration": 230.0},
    )


class Capacity100(DeterministicGenerator):
    """A transform: the read instance with another capacity."""

    def read(self, index):
        return solomon_like()

    def fleet(self, parts, rng):
        return {"vehicle_types": [{"capacity": 100.0}]}


def test_a_transform_keeps_what_it_does_not_override():
    (out,) = Capacity100().instances(1, seed=0)
    src = solomon_like()
    np.testing.assert_array_equal(out.demands, src.demands)
    assert out.coords is not None and src.coords is not None
    np.testing.assert_array_equal(out.coords, src.coords)
    assert out.time_windows is not None and src.time_windows is not None
    np.testing.assert_array_equal(out.time_windows, src.time_windows)
    assert out.extra["max_route_duration"] == 230.0
    assert [dict(vt) for vt in out.vehicle_types] == [{"capacity": 100.0}]
    assert out.name == "r-like-0001"


class Poisson(StochasticGenerator, Square):
    def distributions(self, instance, rng):
        return {"demand": {"dist": "poisson", "mean": "demand"}}


class Day(StochasticGenerator, DynamicGenerator, Square):
    def distributions(self, instance, rng):
        return {"demand": {"dist": "poisson", "mean": "demand"}}

    def dynamics(self, instance, rng):
        rate = float(rng.uniform(0.1, 0.3))
        return {
            "arrivals": {"process": "poisson", "rate": rate},
            "request.location": {"dist": "kde", "data": "customer_coords"},
        }


def test_stochastic_and_dynamic_combine():
    (poisson,) = Poisson().instances(1, seed=0)
    assert set(poisson.distributions) == {"demand"}
    (day,) = Day().instances(1, seed=0)
    assert set(day.distributions) == {"demand", "arrivals", "request.location"}
    (square,) = Square().instances(1, seed=0)
    assert day.coords is not None and square.coords is not None
    np.testing.assert_array_equal(day.coords, square.coords)


def test_generate_writes_a_set_with_provenance(tmp_path):
    data = Day(customers=4).generate(3, seed=7, folder=tmp_path / "days", name="days")
    again = read_instance_set(tmp_path / "days")
    assert len(again) == 3
    manifest = json.loads((tmp_path / "days" / "manifest.json").read_text())
    assert manifest["generator"]["class"].endswith("Day")
    assert manifest["generator"]["params"] == {"customers": 4, "capacity": 30.0}
    assert manifest["generator"]["seed"] == 7
    assert [read_instance(path).content_hash() for path in data.paths] == [
        i.content_hash() for i in Day(customers=4).instances(3, seed=7)
    ]


def test_parameters_must_be_json():
    gen = Square()
    gen.weird = object()  # pyright: ignore[reportAttributeAccessIssue]
    with pytest.raises(ConfigError, match="JSON-serializable"):
        gen.params()


def test_invalid_instances_name_the_generator_and_the_instance():
    class Extra(Square):
        def fields(self, parts, rng):
            return {"not_a_field": 1.0}

    with pytest.raises(InstanceError, match=r"Extra, instance 0: .*not_a_field"):
        Extra().instances(1, seed=0)

    class BadNodes(Square):
        def nodes(self, parts, rng):
            return {"coords": np.zeros((7, 2)), "points": 3}

    with pytest.raises(ConfigError, match="points"):
        BadNodes().instances(1, seed=0)
