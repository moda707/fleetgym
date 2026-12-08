"""`instances=`: your generator, a list, an instance set or its folder."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import fleetgym as fg
from fleetgym.baselines import NearestNeighbor, run_episode
from fleetgym.data import DeterministicGenerator
from fleetgym.errors import ConfigError
from fleetgym.eval import evaluate


class Square(DeterministicGenerator):
    def __init__(self, low=6, high=6):
        self.low, self.high = low, high

    def nodes(self, parts, rng):
        n = int(rng.integers(self.low, self.high + 1))
        return {"coords": np.vstack([[50.0, 50.0], rng.uniform(0, 100, (n, 2))])}

    def demands(self, parts, rng):
        return np.r_[0.0, rng.integers(1, 6, len(parts["coords"]) - 1)]

    def fleet(self, parts, rng):
        return {"vehicle_types": [{"capacity": 15.0, "count": 4}]}


def coords(env, seed=None):
    env.reset(seed=seed)
    return np.array(env.base_instance.coords)


def test_a_generator_gives_a_new_instance_every_episode():
    env = fg.make("CVRP-v1", instances=Square())
    assert env.max_nodes == 7
    first, second = coords(env, seed=1), coords(env)
    assert not np.array_equal(first, second)
    again = fg.make("CVRP-v1", instances=Square())
    assert np.array_equal(coords(again, seed=1), first) and np.array_equal(coords(again), second)
    twin = env.clone()
    assert np.array_equal(coords(twin, seed=1), first)


def test_sizes_that_differ_need_max_nodes_at_once():
    with pytest.raises(ConfigError, match=r"differ in size .* pass `max_nodes=`"):
        fg.make("CVRP-v1", instances=Square(3, 9))
    env = fg.make("CVRP-v1", instances=Square(3, 9), max_nodes=10)
    assert len({len(coords(env, seed=s)) for s in range(20)}) > 1


def test_a_list_a_set_or_a_folder(tmp_path: Path):
    few = Square().instances(3, seed=0)
    data = Square().generate(3, seed=0, folder=tmp_path / "few")
    for given in (few, data, data.root):
        env = fg.make("CVRP-v1", instances=given)
        seen = {coords(env, seed=s).tobytes() for s in range(30)}
        assert seen == {np.array(i.coords).tobytes() for i in few}


def test_wrong_arguments_are_refused():
    for wrong, message in (([], "not empty"), (Square, "pass an object"), ([1], "must be")):
        with pytest.raises(ConfigError, match=message):
            fg.make("CVRP-v1", instances=wrong)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ConfigError, match="not both"):
        fg.make("CVRP-v1", instance=Square().instances(1, 0)[0], instances=Square())
    with pytest.raises(ConfigError, match="fleetgym template"):
        fg.make("CVRP-v1")


def test_vector_and_multi_agent_environments_take_a_generator():
    vec = fg.make_vec("CVRP-v1", 3, instances=Square())
    obs, _ = vec.reset(seed=0)
    assert len({o.tobytes() for o in obs["nodes"]}) == 3
    spec = {
        "extends": "CVRP-v1",
        "fleet": {"sizing": "fixed"},
        "decisions": {"routing": {"decide": "next_node", "by": "agent", "when": "vehicle_free"}},
        "objective": {"distance": 1.0, "unserved": 100.0},
        "agents": {"mode": "multi", "api": "parallel"},
    }
    assert len(fg.make_multi(spec, instances=Square()).possible_agents) == 4


def test_evaluate_plays_every_instance_once_per_seed(tmp_path: Path):
    tests = Square(3, 9).instances(4, seed=5)
    result = evaluate("CVRP-v1", NearestNeighbor, [0, 1], instances=tests)
    alone = [
        run_episode(fg.make("CVRP-v1", instance=i), NearestNeighbor(), seed=0).cost for i in tests
    ]
    assert len(result.costs) == 8 and result.costs[::2] == pytest.approx(alone)
    folder = Square(3, 9).generate(4, seed=5, folder=tmp_path / "tests").root
    assert evaluate("CVRP-v1", NearestNeighbor, [0, 1], instances=folder).costs == result.costs


def test_a_function_is_a_policy():
    def first_valid(obs, info):
        return int(np.flatnonzero(info["action_mask"])[0])

    result = evaluate("CVRP-v1", first_valid, [0], instances=Square().instances(2, seed=0))
    assert result.policy == "first_valid" and len(result.costs) == 2
    with pytest.raises(TypeError, match="is not a policy"):
        evaluate("CVRP-v1", 3, [0], instances=Square().instances(1, 0))  # pyright: ignore[reportArgumentType]
