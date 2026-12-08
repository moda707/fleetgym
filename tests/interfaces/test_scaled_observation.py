"""The observation ``scaled_graph``: one scale for customers and vehicles."""

import dataclasses

import numpy as np
import pytest

import fleetgym as fg
from fleetgym.data import Instance
from fleetgym.errors import ConfigError
from fleetgym.testing.env_checker import check_env
from fleetgym.testing.non_anticipativity import check_non_anticipativity
from tests.families import spec_for

SQUARE = Instance(
    name="square",
    source="test",
    demands=np.array([0.0, 2.0, 1.0, 4.0]),
    coords=np.array([[10.0, 10.0], [13.0, 14.0], [10.0, 20.0], [4.0, 10.0]]),
    vehicle_types=({"capacity": 8.0},),
)


def square(**params):
    spec = {"extends": "CVRP-v1", "network": {"rounding": "none"}}
    return fg.make(spec, instance=SQUARE, observation={"name": "scaled_graph", **params})


def test_units_come_from_the_instance():
    obs, _ = square().reset(seed=0)
    # The farthest customer is 10 away and a vehicle carries 8.
    assert obs["nodes"][:4, 0:2] == pytest.approx(
        np.array([[0, 0], [0.3, 0.4], [0, 1.0], [-0.6, 0]]), abs=1e-6
    )
    assert obs["nodes"][:4, 2] == pytest.approx([0, 0.25, 0.125, 0.5])
    assert obs["nodes"][:4, 10] == pytest.approx([0, 0.5, 1.0, 0.6])  # from the vehicle
    assert obs["nodes"][:4, 11] == pytest.approx([0, 0.5, 1.0, 0.6])  # to the depot


def test_a_vehicle_and_its_customer_have_the_same_place():
    env = square()
    env.reset(seed=0)
    obs, *_ = env.step(1)
    assert obs["vehicle"][0:2] == pytest.approx(obs["nodes"][1, 0:2])
    assert obs["vehicles"][0, 1:3] == pytest.approx(obs["nodes"][1, 0:2])
    assert obs["vehicle"][2] == pytest.approx(0.75)  # 6 of 8 left
    assert obs["nodes"][1, 10] == 0.0
    assert obs["nodes"][2, 10] == pytest.approx(np.hypot(3, 6) / 10)


def test_units_can_be_given():
    obs, _ = square(distance=100, load=4).reset(seed=0)
    assert obs["nodes"][1, 0:3] == pytest.approx([0.03, 0.04, 0.5])
    with pytest.raises(ConfigError, match="distance"):
        square(distance=0)


def test_requests_of_the_day_need_a_unit_of_distance():
    with pytest.raises(ConfigError, match="farthest customer is not known"):
        fg.make(spec_for("DVRP-v1"), observation="scaled_graph").reset(seed=0)
    spec, seen = spec_for("DVRP-v1"), {"name": "scaled_graph", "distance": 50}
    check_env(spec, n_rollouts=2, observation=seen)
    check_non_anticipativity(fg.make(spec, observation=seen), seed=0, n_forks=2)


@pytest.mark.parametrize("env_id", ["CVRP-v1", "VRPTW-v1", "SVRP-v1"])
def test_values_are_small_in_every_family(env_id):
    spec = spec_for(env_id)
    check_env(spec, n_rollouts=2, observation="scaled_graph")
    env = fg.make(spec, observation="scaled_graph")
    obs, info = env.reset(seed=1)
    rng = np.random.default_rng(0)
    done = False
    while not done:
        for key in ("nodes", "vehicle", "vehicles"):
            assert np.abs(obs[key]).max() < 50, key
        obs, _, terminated, truncated, info = env.step(
            int(rng.choice(np.flatnonzero(info["action_mask"])))
        )
        done = terminated or truncated


def test_late_windows_are_not_cut_off():
    windows = np.array([[0.0, 1000.0], [200.0, 210.0], [0.0, 400.0], [0.0, 1000.0]])
    day = dataclasses.replace(SQUARE, time_windows=windows)
    spec = {"extends": "VRPTW-v1", "network": {"rounding": "none"}}
    env = fg.make(spec, instance=day, observation={"name": "scaled_graph", "time": 50})
    obs, _ = env.reset(seed=0)
    assert obs["nodes"][:3, 4].tolist() == pytest.approx([20.0, 4.2, 8.0])


def test_a_mixed_fleet_shows_the_size_of_its_vehicles():
    trucks = ({"capacity": 8.0, "count": 1}, {"capacity": 4.0, "count": 2})
    day = dataclasses.replace(SQUARE, vehicle_types=trucks)
    routing = {"decide": "next_node", "by": "agent", "when": "vehicle_free"}
    spec = {
        "extends": "CVRP-v1",
        "fleet": {"sizing": "fixed"},
        "decisions": {"routing": routing},
        "objective": {"distance": 1.0, "unserved": 100.0},
    }
    env = fg.make(spec, instance=day, observation="scaled_graph")
    obs, _ = env.reset(seed=0)
    assert obs["vehicles"][:, 6].tolist() == [1.0, 0.5, 0.5]  # and three slots, not one per node
    assert obs["vehicle"][6] == 1.0 and env.observation_space.contains(obs)
