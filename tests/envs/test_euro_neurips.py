"""FleetGym against the official EURO-NeurIPS 2022 environment (M23).

``tests/fixtures/euro_neurips/runs.json`` holds runs of the official environment and baselines
(recorded by ``record.py`` next to it). Replaying the same orders and routes must give the same
must-go orders at every epoch and the same total driving duration.
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import fleetgym as fg
from fleetgym.sim.decisions import SetPlan
from fleetgym.sim.dispatch import DispatchSimulator
from fleetgym.spec import load_spec
from fleetgym.testing.validator import validate
from tests.envs.test_paper_configs import example_module

RUNS = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "euro_neurips" / "runs.json").read_text()
)
EURO = example_module("19_dvrptw_euro")


@pytest.mark.network
@pytest.mark.parametrize("run", RUNS, ids=lambda run: run["instance"][17:25])
def test_the_official_runs_replay_exactly(run):
    (day,) = EURO.EuroDays([run["instance"]]).instances(1, seed=0)
    assert list(EURO.EuroDays([]).epochs(day)) == run["epochs"]
    site, window, demand, service = np.array(run["rows"]).T
    assert day.time_windows is not None
    assert day.service_times is not None
    orders = {
        "release": run["release"],
        "site": site.tolist(),
        "demand": day.demands[demand].tolist(),
        "service_time": day.service_times[service].tolist(),
        "tw_open": day.time_windows[window, 0].tolist(),
        "tw_close": day.time_windows[window, 1].tolist(),
    }
    raw = load_spec(dict(fg.load_preset("kool2023-euro-dvrptw").spec_data)).to_dict()
    raw["dynamics"] |= {"arrivals": {"process": "replay"}, "request_class": {}}
    env = fg.make(load_spec(raw), instance=replace(day, distributions={"requests": orders}))
    for strategy, epochs in run["strategies"].items():
        env.reset(seed=0)
        for official in epochs:
            assert env.epoch is not None, strategy
            assert env.epoch.time == official["time"]
            sim = env.simulator
            assert isinstance(sim, DispatchSimulator)
            _, must_go = sim.dispatch_options()
            assert np.flatnonzero(must_go).tolist() == sorted(official["must_go"])
            env.step_plan(SetPlan(tuple(tuple(route) for route in official["routes"])))
        assert env.epoch is None
        report = validate(env.event_log, env.problem_spec, env.base_instance, scenario=env.scenario)
        assert report.ok, report
        assert -report.episode_return == sum(e["cost"] for e in epochs)


@pytest.mark.network
def test_the_preset_draws_the_day_s_orders(tmp_path):
    EURO.write_euro(tmp_path, [RUNS[0]["instance"]])
    env = fg.make_preset("kool2023-euro-dvrptw", instances=tmp_path)
    assert isinstance(env, fg.FleetGymEnv)
    env.reset(seed=0)
    assert env.scenario is not None
    release = env.scenario["request.release"]
    times, counts = np.unique(release[np.isfinite(release)][1:], return_counts=True)
    first, last = RUNS[0]["epochs"]
    np.testing.assert_array_equal(times, 3600.0 * np.arange(first + 1, last + 2))
    assert np.all(counts <= 100)
    assert counts[-1] < 100  # late candidates that no vehicle could serve are dropped
