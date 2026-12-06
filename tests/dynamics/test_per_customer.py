"""Customers who call with their own probability, and vehicles that wait first (ADR 0041)."""

from dataclasses import replace

import numpy as np
import pytest

import fleetgym as fg
from fleetgym.data import Instance
from fleetgym.errors import ConfigError
from fleetgym.spec import load_spec
from fleetgym.spec.binding import bind
from fleetgym.testing.non_anticipativity import check_non_anticipativity
from fleetgym.testing.random_play import random_masked_rollout
from fleetgym.testing.validator import validate
from fleetgym.uncertainty.requests import resample_future_requests, sample_requests

LINE = Instance(
    name="line",
    source="test",
    demands=np.array([0.0, 1.0, 2.0, 3.0]),
    coords=np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [10.0, 0.0]]),
    capacity=10.0,
    n_vehicles=2,
    time_windows=np.array([[0.0, 100.0], [50.0, 60.0], [0.0, 90.0], [0.0, 80.0]]),
    service_times=np.array([0.0, 1.0, 2.0, 3.0]),
)
#: Customer 1 may call before the day and in [10, 30]; 2 in [0, 40]; 3 always calls at 5.
TABLE = {
    "process": "per_customer",
    "node": [1, 1, 2, 3],
    "start": [0.0, 10.0, 0.0, 5.0],
    "end": [0.0, 30.0, 40.0, 5.0],
    "probability": [0.5, 0.4, 0.8, 1.0],
}


def data(departure="drive_first", **dynamics):
    return {
        "network": {"type": "euclidean", "rounding": "none"},
        "fleet": {"sizing": "fixed"},
        "constraints": {"capacity": {}, "time_windows": {"mode": "hard", "waiting": "allowed"}},
        "dynamics": {"initial_requests": "none", "max_requests": 4, **dynamics},
        "decisions": {
            "requests": {"decide": "accept_reject", "by": "agent", "when": "on_release"},
            "routing": {
                "decide": "insertion",
                "by": {"rule": "cheapest_insertion"},
                "departure": departure,
            },
        },
        "objective": {"rejected": 1.0},
    }


def line(**table):
    return replace(LINE, distributions={"arrivals": {**TABLE, **table}})


def problem(**table):
    return bind(load_spec(data()), line(**table))


def calls(values):
    """(site, release) of the requests of a day."""
    used = np.flatnonzero(np.isfinite(values["request.release"]))
    return [(int(values["request.site"][i]), float(values["request.release"][i])) for i in used[1:]]


def test_calls_follow_their_probabilities_and_periods():
    bound, n = problem(), 4000
    days = [calls(sample_requests(bound, seed)) for seed in range(n)]
    early = sum((1, 0.0) in day for day in days) / n
    late = [t for day in days for s, t in day if s == 1 and t > 0]
    two = [t for day in days for s, t in day if s == 2]
    for share, p in ((early, 0.5), (len(late) / n, 0.4), (len(two) / n, 0.8)):
        assert abs(share - p) < 4 * np.sqrt(p * (1 - p) / n)
    assert all((3, 5.0) in day for day in days)
    assert min(late) >= 10 and max(late) <= 30 and abs(np.mean(late) - 20) < 0.6
    assert abs(np.mean(two) - 20) < 0.9
    # independent across periods: customer 1 calls twice on 0.5 * 0.4 of the days
    twice = sum(sum(s == 1 for s, _ in day) == 2 for day in days) / n
    assert abs(twice - 0.2) < 4 * np.sqrt(0.2 * 0.8 / n)


def test_requests_copy_the_customer_record():
    values = sample_requests(problem(probability=[1.0] * 4), 0)
    sites = values["request.site"][1:].astype(int)
    assert sorted(sites) == [1, 1, 2, 3]
    assert LINE.time_windows is not None and LINE.service_times is not None
    np.testing.assert_array_equal(values["request.demand"][1:], LINE.demands[sites])
    np.testing.assert_array_equal(values["request.service_time"][1:], LINE.service_times[sites])
    np.testing.assert_array_equal(values["request.tw_close"][1:], LINE.time_windows[sites, 1])


def test_forks_condition_on_who_has_not_called_yet():
    """At time 20, over the days: forks have the days' own distribution of later calls."""
    bound, now, n = problem(), 20.0, 4000
    for seed in range(n):
        day = sample_requests(bound, seed)
        none = np.zeros(day["request.release"].size, dtype=bool)
        fork = resample_future_requests(bound, day, now, seed + 10**6, none)
        before = [c for c in calls(day) if c[1] <= now]
        assert [c for c in calls(fork) if c[1] <= now] == before
        later = [s for s, t in calls(fork) if t > now]
        for site, time in before:
            if site == 2 or (site == 1 and time > 0):
                assert site not in later  # that call was made
    # Customer 2 silent until 20: p(1-F)/(1-pF) = 0.8*0.5/(1-0.4) = 2/3; customer 1: 0.2/0.8 = 1/4.
    silent = next(
        day
        for day in (sample_requests(bound, s) for s in range(1000))
        if all(t <= 0 or s == 3 or t > now for s, t in calls(day))
    )
    none = np.zeros(silent["request.release"].size, dtype=bool)
    forks = [calls(resample_future_requests(bound, silent, now, s, none)) for s in range(n)]
    for site, p in ((2, 2 / 3), (1, 1 / 4)):
        times = [t for fork in forks for s, t in fork if s == site and t > now]
        assert abs(len(times) / n - p) < 4 * np.sqrt(p * (1 - p) / n)
        assert abs(np.mean(times) - (30 if site == 2 else 25)) < 1.0


@pytest.mark.parametrize(
    ("table", "message"),
    [
        ({"node": [1, 1, 2, 9]}, "must be customers"),
        ({"end": [0.0, 30.0, 40.0, 500.0]}, "must fall in the window"),
        ({"start": [0.0, 10.0, 50.0, 5.0]}, "must not be after"),
        ({"node": [2, 1, 2, 3], "end": [10.0, 30.0, 40.0, 5.0]}, "overlap"),
        ({"probability": [0.5]}, "equal lengths"),
    ],
)
def test_bad_tables(table, message):
    with pytest.raises(ConfigError, match=message):
        sample_requests(problem(**table), 0)


def test_the_spec_gives_no_attributes_and_enough_slots():
    with pytest.raises(ConfigError, match="max_requests"):
        sample_requests(bind(load_spec(data(max_requests=3)), line()), 0)
    spec = load_spec(data(request_class={"demand": {"dist": "fixed", "value": 1}}))
    with pytest.raises(ConfigError, match="from the customers"):
        sample_requests(bind(spec, line()), 0)


@pytest.mark.parametrize("departure", ["drive_first", "wait_first"])
def test_episodes_validate_and_are_non_anticipative(departure):
    spec = load_spec(data(departure))
    env = fg.make(spec, instance=line())
    for seed in range(20):
        random_masked_rollout(env, np.random.default_rng(seed), seed=seed)
        assert validate(env.event_log, spec, line(), scenario=env.scenario).ok
    check_non_anticipativity(env, seed=3)


def test_wait_first_leaves_just_in_time():
    """Customer 1 (one away, window [50, 60]) is known at 0: leave at 0 or at 49."""
    known = {"node": [1], "start": [0.0], "end": [0.0], "probability": [1.0]}
    for departure, leaves in (("drive_first", 0.0), ("wait_first", 49.0)):
        env = fg.make(load_spec(data(departure)), instance=line(**known))
        env.reset(seed=0)
        env.step(1)
        first = env.event_log.of_kind("depart")[0]
        assert (first["node"], first["time"]) == (1, pytest.approx(leaves))


def test_departure_needs_planned_routes():
    raw = data()
    raw["decisions"] = {
        "routing": {"decide": "next_node", "by": "agent", "departure": "wait_first"}
    }
    with pytest.raises(ConfigError, match="departure"):
        load_spec(raw)


def test_plans_cover_the_customers_only_when_requests_come_at_the_start():
    plan = {"plan_vehicle": np.array([-1, 0, -1, -1]), "plan_order": np.zeros(4)}
    planned = replace(line(probability=[1.0] * 4), extra=plan)
    env = fg.make(load_spec(data(initial_requests="mandatory")), instance=planned)
    env.reset(seed=0)  # customer 1 is known and planned; it also calls at 0
    np.testing.assert_array_equal(
        np.flatnonzero(np.asarray(env.problem.instance.extra["plan_vehicle"]) >= 0), [1]
    )
    with pytest.raises(ConfigError, match="not known at the start"):
        bind(load_spec(data()), planned)
