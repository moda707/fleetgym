"""The information state shows nothing about requests that have not arrived."""

from __future__ import annotations

import numpy as np
import pytest

import fleetgym as fg
from fleetgym import errors as fg_errors
from fleetgym.data import Instance

BASE = Instance(
    name="base",
    source="test",
    demands=np.r_[0.0, np.ones(5)],
    coords=np.random.default_rng(0).uniform(0, 50, (6, 2)),
    time_windows=np.tile([0.0, 540.0], (6, 1)),
    service_times=np.r_[0.0, np.full(5, 3.0)],
    vehicle_types=({"capacity": 100.0, "count": 2},),
)


def make(decisions: dict, **spec):
    return fg.make(
        {
            "extends": "DVRP-v1",
            "network": {"rounding": "none"},
            "fleet": {"sizing": "fixed"},
            "dynamics": {
                "arrivals": {"process": "poisson", "rate": 0.05},
                "cutoff": 480,
                "max_requests": 80,
                "initial_requests": "none",
                "request_class": {
                    "location": {"dist": "nodes"},
                    "demand": {"dist": "poisson", "mean": 5},
                    "time_window_width": {"dist": "fixed", "value": 60},
                },
            },
            "decisions": decisions,
            "objective": {"distance": 1.0, "rejected": 5.0, "unserved": 5.0},
            **spec,
        },
        instance=BASE,
        debug=True,
    )


SETTINGS = [
    {"requests": None, "routing": {"decide": "next_node", "by": "agent"}},
    {
        "requests": {"decide": "accept_reject", "by": "agent"},
        "routing": {"decide": "insertion", "by": {"rule": "cheapest_insertion"}},
    },
]


@pytest.mark.parametrize("decisions", SETTINGS)
def test_hidden_requests_are_nan_until_they_arrive(decisions):
    env = make(decisions)
    _, info = env.reset(seed=1)
    rng = np.random.default_rng(0)
    done, checked = False, 0
    while not done:
        state = env.simulator.info
        hidden = np.isnan(state.release_times)
        hidden[0] = False
        for values in (state.demands, state.service_times, state.open_demands):
            assert np.isnan(values[hidden]).all()
            assert np.isfinite(values[~hidden]).all()
        assert state.time_windows is not None
        assert np.isnan(state.time_windows[hidden]).all()
        assert np.isfinite(state.time_windows[~hidden]).all()
        for matrix in (state.distances, state.travel_times):
            assert np.isnan(matrix[hidden]).all()
            assert np.isnan(matrix[:, hidden]).all()
            assert np.isfinite(matrix[np.ix_(~hidden, ~hidden)]).all()
        checked += int(hidden.any())
        _, _, done, _, info = env.step(int(rng.choice(np.flatnonzero(info["action_mask"]))))
    assert checked > 5


def test_forks_show_the_same_information():
    env = make(SETTINGS[0])
    _, info = env.reset(seed=1)
    for _ in range(6):
        fork = env.fork(seed=9)
        mine, other = env.simulator.info, fork.simulator.info
        n = min(mine.n_nodes, other.n_nodes)
        np.testing.assert_array_equal(mine.travel_times[:n, :n], other.travel_times[:n, :n])
        np.testing.assert_array_equal(mine.demands[:n], other.demands[:n])
        _, _, _, _, info = env.step(int(np.flatnonzero(info["action_mask"])[-1]))


def test_a_fork_after_the_cutoff_asks_for_no_arrivals(monkeypatch):
    from fleetgym.uncertainty.arrivals import ARRIVAL_CLASSES

    env = make(SETTINGS[0])
    _, info = env.reset(seed=1)
    poisson = ARRIVAL_CLASSES.get("poisson")
    original = poisson.sample

    def sample(self, rng, start, end):
        assert start < end
        return original(self, rng, start, end)

    monkeypatch.setattr(poisson, "sample", sample)
    done = False
    while not done and info["time"] <= 480:
        _, _, done, _, info = env.step(int(np.flatnonzero(info["action_mask"])[-1]))
    assert info["time"] >= 480
    if not done:
        env.fork(seed=0)


def test_cutoff_from_the_instance_is_explained():
    with pytest.raises(fg_errors.ConfigError, match="leave `cutoff` out"):
        make(SETTINGS[0], dynamics={"cutoff": "from_instance", "max_requests": 5})
