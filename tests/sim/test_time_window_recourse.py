"""Time-window failures and late returns under realized times (M22a, ADR 0038)."""

from dataclasses import replace

import numpy as np
import pytest

import fleetgym as fg
from fleetgym.errors import ConfigError
from fleetgym.spec import load_spec
from fleetgym.testing.non_anticipativity import check_non_anticipativity
from fleetgym.testing.random_play import random_masked_rollout
from fleetgym.testing.validator import validate
from tests.uncertainty.test_stochastic_times import ERRICO, errico_instance, tas_instance

HARD = {"capacity": {}, "time_windows": {"mode": "hard"}}
OBJECTIVE = {
    "distance": 1.0,
    "vehicles": 400.0,
    "unserved": 500.0,
    "lateness": 2.0,
    "outsourcing": 1.0,
    "overtime": 5.0,
}


def travel_spec(rule, shape=0.0625, scale=16.0):
    """Very variable travel times (CV 4), hard windows, a closing depot."""
    return load_spec(
        {
            "network": {"type": "euclidean", "rounding": "none"},
            "fleet": {"sizing": "unlimited"},
            "constraints": HARD,
            "uncertainty": {
                "travel_time": {
                    "dist": "gamma_per_distance",
                    "shape": shape,
                    "scale": scale,
                    "revealed": "on_arrival",
                }
            },
            "recourse": {"time_window_failure": rule},
            "decisions": {
                "requests": None,
                "routing": {"decide": "next_node", "when": "sequential"},
            },
            "objective": OBJECTIVE,
        }
    )


RULES = [
    "skip",
    "serve_late",
    {"rule": "outsource", "per_customer": 30.0},
    {"rule": "agent_decides", "options": ["skip", "serve_late"]},
    {"rule": "agent_decides", "options": ["skip", "outsource"], "per_customer": 30.0},
]


@pytest.mark.parametrize("rule", RULES, ids=["skip", "late", "outsource", "ask-late", "ask-out"])
def test_missed_windows_are_resolved_and_validate(rule):
    spec = travel_spec(rule)
    missed = 0
    actions: set[str] = set()
    for seed in range(12):
        inst = tas_instance(seed)
        env = fg.make(spec, instance=inst)
        random_masked_rollout(env, np.random.default_rng(seed), seed=seed)
        report = validate(env.event_log, spec, inst, scenario=env.scenario)
        assert report.ok, report
        rows = env.event_log.of_kind("window_missed")
        missed += len(rows)
        actions |= {row["component"] for row in rows}
    assert missed > 0  # the setting does miss windows
    name = rule if isinstance(rule, str) else rule["rule"]
    expected = (
        set(rule["options"]) if isinstance(rule, dict) and name == "agent_decides" else {name}
    )
    assert actions <= expected


def test_forks_with_missed_windows_are_non_anticipative():
    env = fg.make(travel_spec("skip"), instance=tas_instance(3))
    check_non_anticipativity(env, seed=1)


def test_a_late_return_is_charged_as_overtime():
    spec = load_spec(
        {
            **ERRICO,
            "constraints": {"time_windows": {"mode": "hard"}},
            "objective": {**ERRICO["objective"], "overtime": 3.0},
        }
    )
    late = 0
    for seed in range(40):
        inst = errico_instance(seed)
        assert inst.time_windows is not None
        windows = inst.time_windows.copy()
        windows[0, 1] = 60.0  # a tight closing time: realized service times overrun it
        inst = replace(inst, time_windows=windows)
        env = fg.make(spec, instance=inst)
        random_masked_rollout(env, np.random.default_rng(seed), seed=seed)
        report = validate(env.event_log, spec, inst, scenario=env.scenario)
        assert report.ok, report
        for row in env.event_log.of_kind("late_return"):
            late += 1
            assert inst.time_windows is not None
            assert row["value"] == pytest.approx(row["time"] - inst.time_windows[0, 1])
    assert late > 0


def test_the_validator_rejects_forged_failures():
    spec = travel_spec("skip")
    found = None
    for seed in range(12):
        inst = tas_instance(seed)
        env = fg.make(spec, instance=inst)
        random_masked_rollout(env, np.random.default_rng(seed), seed=seed)
        if env.event_log.of_kind("window_missed"):
            found = (env, inst)
            break
    assert found is not None
    env, inst = found
    forged = env.event_log.copy()
    for row in forged.rows:
        if row["kind"] == "window_missed":
            row["value"] = float(row["value"]) + 5.0
    assert not validate(forged, spec, inst, scenario=env.scenario).ok


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"recourse": {}}, "time_window_failure"),
        ({"objective": {k: v for k, v in OBJECTIVE.items() if k != "overtime"}}, "overtime"),
        ({"objective": {k: v for k, v in OBJECTIVE.items() if k != "unserved"}}, "unserved"),
    ],
)
def test_what_the_spec_must_say(change, message):
    data = travel_spec("skip").to_dict()
    data.update(change)
    with pytest.raises(ConfigError, match=message):
        fg.make(load_spec(data), instance=tas_instance(0)).reset(seed=0)


def test_rules_fit_their_failures():
    data = travel_spec("skip").to_dict()
    data["recourse"] = {"capacity_failure": "skip"}
    with pytest.raises(ConfigError, match="time-window rule"):
        load_spec(data)
    data["recourse"] = {"time_window_failure": "return_to_depot"}
    with pytest.raises(ConfigError, match="skip, serve_late, outsource or agent_decides"):
        load_spec(data)
    data["recourse"] = {
        "time_window_failure": {
            "rule": "agent_decides",
            "options": ["serve_late", "outsource"],
            "per_customer": 30.0,
        }
    }
    with pytest.raises(ConfigError, match="at most one"):
        load_spec(data)


def test_forced_come_back_trips_can_miss_windows_too():
    """Deterministic times, but a restock trip delays the come-back past the window."""
    spec = load_spec(
        {
            "network": {"type": "euclidean", "rounding": "none"},
            "fleet": {"sizing": "unlimited", "types": [{"name": "v", "capacity": 25.0}]},
            "constraints": HARD,
            "uncertainty": {
                "demand": {"dist": "poisson", "mean": "from_instance", "revealed": "on_arrival"}
            },
            "recourse": {
                "capacity_failure": "return_to_depot",
                "time_window_failure": "skip",
            },
            "decisions": {
                "requests": None,
                "routing": {"decide": "next_node", "when": "sequential"},
            },
            "objective": {"distance": 1.0, "unserved": 500.0, "overtime": 5.0},
        }
    )
    for seed in range(10):
        inst = tas_instance(seed)
        env = fg.make(spec, instance=inst)
        random_masked_rollout(env, np.random.default_rng(seed), seed=seed)
        report = validate(env.event_log, spec, inst, scenario=env.scenario)
        assert report.ok, report
