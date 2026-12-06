"""General per-arc travel-time distributions; masks use each arc's mean (M22c, ADR 0040)."""

from dataclasses import replace

import numpy as np
import pytest

import fleetgym as fg
from fleetgym.sim.events import EventKind
from fleetgym.spec import load_spec
from fleetgym.spec.binding import bind
from fleetgym.testing.non_anticipativity import check_non_anticipativity
from fleetgym.testing.random_play import random_masked_rollout
from fleetgym.testing.validator import validate
from fleetgym.uncertainty.sampling import sample_scenario
from tests.uncertainty.test_stochastic_times import tas_instance


def instance(seed=0):
    """Taş-like instance with an arc field of mean travel times (longer than the distances)."""
    base = tas_instance(seed)
    assert base.coords is not None
    d = np.hypot(*(base.coords[:, None, :] - base.coords[None, :, :]).transpose(2, 0, 1))
    return replace(base, extra={**base.extra, "travel_time": 1.5 * d})


def spec(**soft):
    return load_spec(
        {
            "network": {"type": "euclidean", "rounding": "none"},
            "fleet": {"sizing": "fixed", "types": [{"name": "v", "capacity": 200.0, "count": 3}]},
            "constraints": {"capacity": {}, "time_windows": {"mode": "soft", **soft}},
            "uncertainty": {
                "travel_time": {
                    "dist": "gamma",
                    "shape": 4.0,
                    "mean": {"from_instance": "travel_time"},
                    "revealed": "on_arrival",
                }
            },
            "decisions": {
                "requests": None,
                "routing": {"decide": "next_node", "when": "vehicle_free"},
            },
            "objective": {"distance": 1.0, "lateness": 1.0, "unserved": 500.0},
        }
    )


def test_arcs_draw_around_the_instance_s_means():
    inst = instance()
    problem = bind(spec(), inst)
    n = inst.n_nodes
    draws = np.array([sample_scenario(problem, s)["travel_time"] for s in range(400)])
    mean = draws.mean(axis=0).reshape(n, n)
    expected = np.asarray(inst.extra["travel_time"])
    off = ~np.eye(n, dtype=bool)
    np.testing.assert_allclose(mean[off], expected[off], rtol=0.1)
    assert np.all(np.diag(mean) == 0.0)


def test_masks_use_each_arc_s_mean():
    inst = instance()
    env = fg.make(spec(), instance=inst)
    env.reset(seed=0)
    expected = np.asarray(inst.extra["travel_time"]).copy()
    np.fill_diagonal(expected, 0.0)
    np.testing.assert_allclose(env.simulator.info.travel_times, expected)


@pytest.mark.parametrize("seed", range(4))
def test_episodes_validate(seed):
    inst = instance(seed)
    env = fg.make(spec(), instance=inst)
    random_masked_rollout(env, np.random.default_rng(seed), seed=seed)
    report = validate(env.event_log, env.problem_spec, inst, scenario=env.scenario)
    assert report.ok, report


def test_forks_redraw_arcs_in_progress_given_the_elapsed_time():
    env = fg.make(spec(), instance=instance(1))
    check_non_anticipativity(env, seed=2)
    env.reset(seed=3)
    rng = np.random.default_rng(3)
    for _ in range(4):
        env.step(int(rng.choice(np.flatnonzero(env.action_masks()))))
    now = env.simulator.state.time
    for k in range(5):
        fork = env.fork(seed=k)
        arrivals = [
            e.time for e in fork.simulator.state.queue.heap if e.kind == EventKind.VEHICLE_ARRIVAL
        ]
        assert all(t >= now - 1e-9 for t in arrivals)  # an arc in progress ends after now
