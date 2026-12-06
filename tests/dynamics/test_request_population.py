"""The request population: sites, whole records, the feasibility filter, batch and replay (M19a).

ADR 0030: requests at instance nodes (`location: {dist: nodes}`), whole customer records
(`sample: rows`), `infeasible: redraw`, `arrivals: {process: batch | replay}`, matrix networks with
dynamic requests, and custom samplers (`fg.register_request_sampler`, ADR 0032).
"""

import numpy as np
import pytest
from scipy import stats

import fleetgym as fg
from fleetgym.data import Instance
from fleetgym.data.schema import register_schema
from fleetgym.errors import ConfigError, InstanceError
from fleetgym.spec import load_spec
from fleetgym.spec.binding import bind, instance_from_source
from fleetgym.spec.models import FrozenModel
from fleetgym.spec.registries import REQUEST_SAMPLERS
from fleetgym.testing.env_checker import check_env
from fleetgym.testing.non_anticipativity import check_non_anticipativity
from fleetgym.testing.random_play import random_masked_rollout
from fleetgym.testing.validator import validate
from fleetgym.uncertainty.request_samplers import (
    REQUEST_SAMPLER_CLASSES,
    RequestSampler,
    release_windows,
)
from fleetgym.uncertainty.requests import sample_requests
from fleetgym.uncertainty.scenario import Scenario, episode_instance
from tests.families import instance_source

DECISIONS = {
    "requests": {"decide": "accept_reject", "by": "agent", "when": "on_release"},
    "routing": {"decide": "insertion", "by": {"rule": "cheapest_insertion"}},
}


def spec_data(request_class, **changes):
    data = {
        "extends": "DVRP-v1",
        "instance_source": instance_source("dvrp"),
        "dynamics": {
            "arrivals": {"process": "poisson", "rate": 0.2},
            "cutoff": 300,
            "max_requests": 80,
            "overflow": "reject",
            "initial_requests": "none",
            "request_class": request_class,
        },
        "decisions": DECISIONS,
        "objective": {"distance": 1.0, "rejected": 50.0},
    }
    for key, value in changes.items():
        data[key] = {**data[key], **value} if key == "dynamics" else value
    return data


def problem_of(data):
    spec = load_spec(data)
    return bind(spec, instance_from_source(spec, np.random.default_rng(0)))


def env_of(data, **kwargs):
    return fg.make(load_spec(data), **kwargs)


def dynamic_part(problem, values):
    static = problem.instance.n_depots
    release = values["request.release"]
    used = np.flatnonzero(np.isfinite(release[static:])) + static
    return used


# ------------------------------------------------------------------ nodes


def test_nodes_draws_customers_with_the_given_weights():
    problem = problem_of(spec_data({"location": {"dist": "nodes"}}))
    nodes = np.arange(problem.instance.n_depots, problem.instance.n_nodes)
    counts = np.zeros(problem.instance.n_nodes)
    for seed in range(40):
        values = sample_requests(problem, seed)
        used = dynamic_part(problem, values)
        sites = values["request.site"][used].astype(int)
        np.add.at(counts, sites, 1)
        coords = problem.instance.coords
        assert coords is not None
        np.testing.assert_array_equal(values["request.x"][used], coords[sites, 0])
    assert counts[: problem.instance.n_depots].sum() == 0
    _, p = stats.chisquare(counts[nodes])
    assert p > 0.001
    weights = np.zeros(nodes.size)
    weights[:3] = [1.0, 2.0, 1.0]
    weighted = problem_of(spec_data({"location": {"dist": "nodes", "weights": weights.tolist()}}))
    values = sample_requests(weighted, 1)
    sites = values["request.site"][dynamic_part(weighted, values)].astype(int)
    assert set(sites) <= set(nodes[:3].tolist())


def test_changing_the_location_leaves_the_other_draws_unchanged():
    demand = {"dist": "categorical", "values": [1, 2, 3], "probs": [0.2, 0.3, 0.5]}
    kde = problem_of(
        spec_data({"location": {"dist": "kde", "data": "from_instance"}, "demand": demand})
    )
    nodes = problem_of(spec_data({"location": {"dist": "nodes"}, "demand": demand}))
    a, b = sample_requests(kde, 7), sample_requests(nodes, 7)
    np.testing.assert_array_equal(a["request.release"], b["request.release"])
    np.testing.assert_array_equal(a["request.demand"], b["request.demand"])
    assert "request.site" not in a and "request.site" in b


def test_nodes_is_a_location_distribution_only():
    with pytest.raises(ConfigError, match="request locations"):
        env_of(spec_data({"location": {"dist": "nodes"}, "demand": {"dist": "nodes"}})).reset(
            seed=0
        )


# ------------------------------------------------------------------ rows


def rows_data(**params):
    return spec_data({"sample": "rows", **params})


def test_rows_copy_whole_customer_records():
    problem = problem_of(rows_data())
    inst = problem.instance
    assert inst.time_windows is not None
    counts = np.zeros(inst.n_nodes)
    for seed in range(40):
        values = sample_requests(problem, seed)
        used = dynamic_part(problem, values)
        sites = values["request.site"][used].astype(int)
        np.add.at(counts, sites, 1)
        np.testing.assert_array_equal(values["request.demand"][used], inst.demands[sites])
        np.testing.assert_array_equal(values["request.tw_open"][used], inst.time_windows[sites, 0])
        np.testing.assert_array_equal(values["request.tw_close"][used], inst.time_windows[sites, 1])
    _, p = stats.chisquare(counts[inst.n_depots :])
    assert p > 0.001


def test_rows_with_a_width_open_at_release():
    problem = problem_of(rows_data(time_window={"width": {"dist": "fixed", "value": 30}}))
    values = sample_requests(problem, 2)
    used = dynamic_part(problem, values)
    release = values["request.release"][used]
    np.testing.assert_array_equal(values["request.tw_open"][used], release)
    assert np.all(values["request.tw_close"][used] <= release + 30 + 1e-9)


def oracle_feasible(problem, base, site, release, open_, close):
    """Independent check on the base instance: depot -> site at release, within the window, back
    before the depot closes, demand within a capacity."""
    assert base.coords is not None and base.time_windows is not None
    there = float(np.hypot(*(base.coords[site] - base.coords[0])))
    speed = float(problem.spec.network.params.speed)  # pyright: ignore[reportAttributeAccessIssue]
    start = max(release + there / speed, open_)
    service = float(base.service_times[site]) if base.service_times is not None else 0.0
    capacity = max(vt.capacity or np.inf for vt in problem.vehicle_types)
    return (
        start <= close + 1e-6
        and start + service + there / speed <= float(base.time_windows[0, 1]) + 1e-6
        and float(base.demands[site]) <= capacity
    )


def test_the_feasibility_filter_keeps_only_serveable_requests():
    data = rows_data(infeasible="redraw")
    env = env_of(data)
    unfiltered = problem_of(rows_data())
    infeasible_without = 0
    for seed in range(6):
        env.reset(seed=seed)
        problem = env.problem
        values = env.scenario.values  # pyright: ignore[reportOptionalMemberAccess]
        used = dynamic_part(problem, values)
        for slot in used:
            site = int(values["request.site"][slot])
            assert oracle_feasible(
                problem,
                env.base_instance,
                site,
                float(values["request.release"][slot]),
                float(values["request.tw_open"][slot]),
                float(values["request.tw_close"][slot]),
            )
        raw = sample_requests(unfiltered, seed)
        for slot in dynamic_part(unfiltered, raw):
            infeasible_without += not oracle_feasible(
                unfiltered,
                unfiltered.instance,
                int(raw["request.site"][slot]),
                float(raw["request.release"][slot]),
                float(raw["request.tw_open"][slot]),
                float(raw["request.tw_close"][slot]),
            )
    assert infeasible_without > 0  # the filter has something to do on this data


def test_the_filter_gives_up_when_nothing_is_feasible():
    data = rows_data(infeasible="redraw")
    data["fleet"] = {"sizing": "fixed", "types": [{"name": "tiny", "capacity": 0.5, "count": 2}]}
    with pytest.raises(InstanceError, match="no feasible request"):
        env_of(data).reset(seed=0)


def test_independent_fields_come_from_different_customers():
    problem = problem_of(rows_data(fields="independent"))
    inst = problem.instance
    assert inst.time_windows is not None
    mixed = 0
    for seed in range(5):
        values = sample_requests(problem, seed)
        used = dynamic_part(problem, values)
        sites = values["request.site"][used].astype(int)
        assert set(values["request.demand"][used]) <= set(inst.demands[1:])
        assert set(values["request.tw_open"][used]) <= set(inst.time_windows[1:, 0])
        mixed += int(np.sum(values["request.tw_open"][used] != inst.time_windows[sites, 0]))
    assert mixed > 0


def test_dropped_requests_never_arrive_and_do_not_count_for_max_requests():
    every, dropping = env_of(rows_data()), env_of(rows_data(infeasible="drop"))
    for seed in range(5):
        every.reset(seed=seed)
        dropping.reset(seed=seed)
        assert every.scenario is not None
        assert dropping.scenario is not None
        a, b = every.scenario.values, dropping.scenario.values
        serveable = [
            float(a["request.release"][slot])
            for slot in dynamic_part(every.problem, a)
            if oracle_feasible(
                every.problem,
                every.base_instance,
                int(a["request.site"][slot]),
                *(float(a[f"request.{f}"][slot]) for f in ("release", "tw_open", "tw_close")),
            )
        ]
        kept = b["request.release"][dynamic_part(dropping.problem, b)]
        np.testing.assert_allclose(kept[: len(serveable)], serveable)  # same draws, minus the drops
    random_masked_rollout(dropping, np.random.default_rng(0), seed=0)
    check_non_anticipativity(dropping, seed=1)


def test_the_old_filter_key_names_the_new_one():
    with pytest.raises(ConfigError, match="infeasible: keep"):
        load_spec(rows_data(filter="feasible"))


def test_rows_replace_an_inherited_attribute_class(tmp_path):
    child = load_spec(
        {
            "extends": "DVRP-v1",
            "dynamics": {"max_requests": 10, "request_class": {"sample": "rows"}},
        }
    )
    assert child.dynamics is not None
    assert child.dynamics.request_class.name == "rows"


# ------------------------------------------------------------------ batch


def test_batch_arrivals_on_a_fixed_grid():
    problem = problem_of(
        spec_data(
            {"location": {"dist": "nodes"}},
            dynamics={"arrivals": {"process": "batch", "period": 60, "per_period": 4}},
        )
    )
    release = sample_requests(problem, 0)["request.release"]
    times = release[np.isfinite(release)][problem.instance.n_depots :]
    np.testing.assert_array_equal(
        times, np.repeat([0.0, 60.0, 120.0, 180.0, 240.0, 300.0], 4)
    )  # 300: the cutoff
    np.testing.assert_array_equal(sample_requests(problem, 9)["request.release"], release)


# ------------------------------------------------------------------ replay


def replay_instance(base: Instance, rows: dict) -> Instance:
    from dataclasses import replace

    return replace(base, distributions={**base.distributions, "requests": rows})


def replay_env(rows, **kwargs):
    data = spec_data({}, dynamics={"arrivals": {"process": "replay"}})
    del data["dynamics"]["request_class"]
    spec = load_spec(data)
    base = instance_from_source(spec, np.random.default_rng(0))
    return fg.make(spec, instance=replay_instance(base, rows), **kwargs), base


def test_replay_reproduces_the_table_exactly():
    rows = {"release": [50.0, 10.0, 30.0, 30.0], "site": [3, 5, 2, 2], "demand": [1, 2, 3, 4]}
    env, base = replay_env(rows)
    for seed in (0, 1):
        env.reset(seed=seed)
        values = env.scenario.values  # pyright: ignore[reportOptionalMemberAccess]
        used = dynamic_part(env.problem, values)
        np.testing.assert_array_equal(values["request.release"][used], [10.0, 30.0, 30.0, 50.0])
        np.testing.assert_array_equal(values["request.site"][used], [5, 2, 2, 3])
        np.testing.assert_array_equal(values["request.demand"][used], [2, 3, 4, 1])
        assert base.time_windows is not None
        np.testing.assert_array_equal(
            values["request.tw_open"][used], base.time_windows[[5, 2, 2, 3], 0]
        )


def test_two_requests_at_one_node_stay_two_requests():
    rows = {"release": [10.0, 10.0], "site": [4, 4]}
    env, _ = replay_env(rows)
    env.reset(seed=0)
    decided = 0
    while env.epoch is not None:
        assert env.epoch.kind == "requests"
        env.step(1 if env.action_masks()[1] else 0)
        decided += 1
    assert decided == 2
    released = [row["node"] for row in env.event_log.of_kind("request") if row["time"] > 0]
    assert len(released) == 2 and released[0] != released[1]
    report = validate(env.event_log, env.problem_spec, env.base_instance, scenario=env.scenario)
    assert report.ok, report


def test_replay_rejects_bad_tables_and_extra_attributes():
    with pytest.raises(ConfigError, match="customer nodes"):
        replay_env({"release": [1.0], "site": [0]})[0].reset(seed=0)
    with pytest.raises(ConfigError, match="unknown replay columns"):
        replay_env({"release": [1.0], "site": [2], "colour": [1]})[0].reset(seed=0)
    data = spec_data({"location": {"dist": "nodes"}}, dynamics={"arrivals": {"process": "replay"}})
    spec = load_spec(data)
    base = instance_from_source(spec, np.random.default_rng(0))
    env = fg.make(spec, instance=replay_instance(base, {"release": [1.0], "site": [2]}))
    with pytest.raises(ConfigError, match="takes the request attributes from the table"):
        env.reset(seed=0)


# ------------------------------------------------------------------ episodes


@pytest.mark.parametrize(
    "request_class",
    [{"location": {"dist": "nodes"}}, {"sample": "rows", "infeasible": "redraw"}],
    ids=["nodes", "rows"],
)
def test_sited_episodes_validate_and_are_non_anticipative(request_class):
    env = env_of(spec_data(request_class))
    for seed in range(3):
        random_masked_rollout(env, np.random.default_rng(seed), seed=seed)
        report = validate(env.event_log, env.problem_spec, env.base_instance, scenario=env.scenario)
        assert report.ok, report
    check_non_anticipativity(env, seed=1)


COSTS_SCHEMA = register_schema(
    {
        "schema": "tests/request-sites/1",
        "extends": "fleetgym/core/1",
        "node": {"outsourcing_costs": {}},
    }
).id


def matrix_instance() -> Instance:
    rng = np.random.default_rng(3)
    points = rng.uniform(0, 50, size=(8, 2))
    matrix = np.round(np.hypot(*(points[:, None, :] - points[None, :, :]).transpose(2, 0, 1)), 1)
    windows = np.column_stack([np.zeros(8), np.full(8, 400.0)])
    return Instance(
        name="matrix-day",
        source="test",
        demands=np.array([0, 3, 2, 4, 1, 2, 3, 2], dtype=float),
        capacity=20.0,
        n_vehicles=2,
        time_windows=windows,
        service_times=np.full(8, 5.0),
        distance_matrix=matrix,
        schema=COSTS_SCHEMA,
        extra={"outsourcing_costs": np.array([0, 9, 8, 7, 6, 5, 4, 3], dtype=float)},
    )


def matrix_data(location):
    data = spec_data({"location": location}, network={"type": "matrix"})
    data["fleet"] = {"sizing": "fixed"}
    del data["instance_source"]
    data["constraints"] = {
        "capacity": {},
        "time_windows": {"mode": "hard"},
        "outsourcing": {"cost": "per_request", "value": "from_instance"},
    }
    data["objective"] = {"distance": 1.0, "rejected": 50.0, "outsourcing": 1.0}
    return data


def test_matrix_networks_take_requests_at_nodes():
    env = fg.make(load_spec(matrix_data({"dist": "nodes"})), instance=matrix_instance())
    for seed in range(3):
        random_masked_rollout(env, np.random.default_rng(seed), seed=seed)
        report = validate(env.event_log, env.problem_spec, env.base_instance, scenario=env.scenario)
        assert report.ok, report
    episode = env.problem.instance
    sites = env.scenario["request.site"].astype(int)  # pyright: ignore[reportOptionalSubscript]
    base = matrix_instance()
    assert base.distance_matrix is not None and episode.distance_matrix is not None
    np.testing.assert_array_equal(
        episode.distance_matrix, base.distance_matrix[np.ix_(sites, sites)]
    )
    np.testing.assert_array_equal(
        episode.extra["outsourcing_costs"], base.extra["outsourcing_costs"][sites]
    )
    check_non_anticipativity(env, seed=2)


def test_point_locations_on_a_matrix_network_are_an_error():
    env = fg.make(
        load_spec(matrix_data({"dist": "uniform", "low": 0, "high": 50})),
        instance=matrix_instance(),
    )
    with pytest.raises(ConfigError, match="matrix network needs requests at instance nodes"):
        env.reset(seed=0)


def test_episode_instance_without_sites_is_unchanged():
    problem = problem_of(spec_data({"location": {"dist": "kde", "data": "from_instance"}}))
    values = sample_requests(problem, 0)
    scenario = Scenario(problem.spec_hash, problem.instance_hash, values)
    assert episode_instance(problem.instance, scenario).distance_matrix is None


# ------------------------------------------------------------------ custom samplers


class NearestParams(FrozenModel):
    demand: float


class Nearest(RequestSampler):
    """Every request at the customer nearest to the depot."""

    def sample(self, problem, times, streams, travel_times):
        inst = problem.instance
        assert inst.coords is not None
        d = np.hypot(*(inst.coords[inst.n_depots :] - inst.coords[0]).T)
        site = inst.n_depots + int(np.argmin(d))
        k = times.size
        return {
            "x": np.full(k, inst.coords[site, 0]),
            "y": np.full(k, inst.coords[site, 1]),
            "site": np.full(k, float(site)),
            "demand": np.full(k, self.params.demand),
            "service_time": np.zeros(k),
            **release_windows(problem, times, None),
        }


@pytest.fixture
def nearest():
    fg.register_request_sampler("tests.nearest", params=NearestParams)(Nearest)
    yield
    REQUEST_SAMPLERS.unregister("tests.nearest")
    REQUEST_SAMPLER_CLASSES.unregister("tests.nearest")


def test_a_custom_sampler_runs_and_passes_the_checks(nearest):
    data = spec_data({"sample": "tests.nearest", "demand": 2.0})
    spec = load_spec(data)
    assert spec.dynamics is not None and spec.dynamics.request_class.name == "tests.nearest"
    env = fg.make(spec)
    env.reset(seed=0)
    values = env.scenario.values  # pyright: ignore[reportOptionalMemberAccess]
    used = dynamic_part(env.problem, values)
    assert np.all(values["request.demand"][used] == 2.0)
    assert len(set(values["request.site"][used])) == 1
    check_env(spec, n_rollouts=2)
    check_non_anticipativity(fg.make(spec), seed=0)
    with pytest.raises(ConfigError, match="demand"):
        load_spec(spec_data({"sample": "tests.nearest"}))


def test_a_replay_table_survives_the_instance_file(tmp_path):
    from fleetgym.data import read_instance, write_instance

    _, base = replay_env({"release": [5.0], "site": [2]})
    table = {"release": [20.0, 5.0], "site": [3, 2], "demand": [1.0, 2.0]}
    path = write_instance(replay_instance(base, table), tmp_path / "day.json")
    back = read_instance(path)
    assert {k: list(v) for k, v in back.distributions["requests"].items()} == table
    assert back.content_hash() == replay_instance(base, table).content_hash()
