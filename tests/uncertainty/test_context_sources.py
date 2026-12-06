"""Context sources and correlated uncertainty (M20a, ADR 0031)."""

from dataclasses import replace

import numpy as np
import pytest

import fleetgym as fg
from fleetgym.errors import ConfigError, NotInScopeError
from fleetgym.spec import load_spec
from fleetgym.spec.binding import bind, instance_from_source
from fleetgym.testing.exact import enumerate_scenarios
from fleetgym.testing.non_anticipativity import check_non_anticipativity
from fleetgym.testing.random_play import random_masked_rollout
from fleetgym.testing.validator import validate
from fleetgym.uncertainty.sampling import sample_scenario
from tests.families import instance_source

COEF, NOISE = 3.0, 2.0
GLOBAL = {"scope": "global", "revealed": "a_priori"}
WEATHER = {"dist": "normal", "mean": 0.0, "std": 1.0, "scope": "global", "revealed": "a_priori"}


def demand(coef: float | list[float] | list[list[float]] = COEF, noise: float = NOISE, **extra):
    return {
        "dist": "affine_context",
        "context": "weather",
        "base": 20.0,
        "coef": coef,
        "noise": {"dist": "normal", "mean": 0.0, "std": noise},
        "lower": 0.0,
        "revealed": "on_arrival",
        **extra,
    }


def spec_data(weather=WEATHER, demand_spec=None):
    return {
        "extends": "SVRP-v1",
        "instance_source": instance_source("svrp"),
        "uncertainty": {"weather": weather, "demand": demand_spec or demand()},
    }


def problem_of(data):
    spec = load_spec(data)
    return bind(spec, instance_from_source(spec, np.random.default_rng(0)))


def test_demands_correlate_through_the_context():
    problem = problem_of(spec_data())
    draws = np.array([sample_scenario(problem, s)["demand"][1:3] for s in range(3000)])
    weather = np.array([sample_scenario(problem, s)["context.weather"][0] for s in range(200)])
    assert abs(np.mean(weather)) < 0.25 and abs(np.std(weather) - 1.0) < 0.15
    rho = np.corrcoef(draws[:, 0], draws[:, 1])[0, 1]
    expected = COEF**2 / (COEF**2 + NOISE**2)  # Var(coef w) / Var(coef w + noise)
    assert rho == pytest.approx(expected, abs=4 / np.sqrt(len(draws)))
    assert np.std(draws[:, 0]) == pytest.approx(np.hypot(COEF, NOISE), rel=0.08)


def test_a_vector_context_and_its_coefficients():
    weather = {**WEATHER, "size": 2}
    data = spec_data(weather, demand(coef=[2.0, -1.0], noise=0.5))
    s = sample_scenario(problem_of(data), 4)
    w = s["context.weather"]
    assert w.shape == (2,)
    signal = 20.0 + 2.0 * w[0] - 1.0 * w[1]
    assert np.all(np.abs(s["demand"][1:] - max(signal, 0.0)) < 0.5 * 6)


def test_the_context_changes_dependents_only_through_its_value():
    calm = problem_of(spec_data({**WEATHER, "std": 1.0}))
    wild = problem_of(spec_data({**WEATHER, "std": 5.0}))
    for seed in range(5):
        a, b = sample_scenario(calm, seed), sample_scenario(wild, seed)
        # the weather's own draw scales with its std; the demand's noise draws are the same
        assert b["context.weather"][0] == pytest.approx(5.0 * a["context.weather"][0])
        residual_a = a["demand"][1:] - (20.0 + COEF * a["context.weather"][0])
        residual_b = b["demand"][1:] - (20.0 + COEF * b["context.weather"][0])
        keep = (a["demand"][1:] > 0) & (b["demand"][1:] > 0)  # not clipped
        np.testing.assert_allclose(residual_a[keep], residual_b[keep])


def test_a_source_parameter_takes_the_context_value():
    rate = {"dist": "uniform", "low": 2.0, "high": 8.0, "scope": "global", "revealed": "a_priori"}
    data = {
        "extends": "SVRP-v1",
        "instance_source": instance_source("svrp"),
        "uncertainty": {
            "rate": rate,
            "demand": {"dist": "poisson", "mean": {"source": "rate"}, "revealed": "on_arrival"},
        },
    }
    problem = problem_of(data)
    ratios = []
    for seed in range(300):
        s = sample_scenario(problem, seed)
        ratios.append(np.mean(s["demand"][1:]) / s["context.rate"][0])
    assert np.mean(ratios) == pytest.approx(1.0, abs=0.05)


def test_episodes_validate_observe_the_context_and_forks_keep_it():
    env = fg.make(load_spec(spec_data()))
    assert env.observation_space["context"].shape == (1,)  # pyright: ignore[reportIndexIssue]
    for seed in range(3):
        obs, _ = env.reset(seed=seed)
        scenario = env.scenario
        assert scenario is not None
        np.testing.assert_allclose(obs["context"], scenario["context.weather"].astype(np.float32))
        random_masked_rollout(env, np.random.default_rng(seed), seed=seed)
        report = validate(env.event_log, env.problem_spec, env.base_instance, scenario=scenario)
        assert report.ok, report
    env.reset(seed=1)
    for _ in range(3):
        env.step(int(np.flatnonzero(env.action_masks())[0]))
    fork = env.fork(seed=99)
    assert fork.scenario is not None and env.scenario is not None
    np.testing.assert_array_equal(fork.scenario["context.weather"], env.scenario["context.weather"])
    check_non_anticipativity(env, seed=2)


def test_specs_without_context_have_no_context_key():
    env = fg.make(load_spec({"extends": "SVRP-v1", "instance_source": instance_source("svrp")}))
    assert "context" not in env.observation_space.spaces  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.parametrize(
    ("uncertainty", "message"),
    [
        ({"weather": {**WEATHER, "scope": None}}, "needs `scope: global`"),
        (
            {"demand": {"dist": "poisson", "mean": {"source": "x"}, "revealed": "on_arrival"}},
            "not a global source",
        ),
        ({"weather": {**WEATHER, "size": 2}, "demand": demand()}, "coefficient per value"),
        ({"weather": WEATHER, "demand": demand(lower=None)}, "give `lower`"),
        (
            {"demand": {"dist": "poisson", "mean": 1, "scope": "global", "revealed": "a_priori"}},
            "scope: node",
        ),
        (
            {
                "a": {**WEATHER, "mean": {"source": "b"}},
                "b": {**WEATHER, "mean": {"source": "a"}},
            },
            "cycle",
        ),
        ({"weather": {**WEATHER, "revealed": "on_arrival"}}, "uncertainty.weather.revealed"),
    ],
)
def test_context_errors(uncertainty, message):
    data = {
        "extends": "SVRP-v1",
        "instance_source": instance_source("svrp"),
        "uncertainty": uncertainty,
    }
    with pytest.raises(ConfigError, match=message):
        load_spec(data)


def test_exact_expectation_does_not_enumerate_context():
    spec = load_spec(spec_data())
    with pytest.raises(NotInScopeError, match="context"):
        next(enumerate_scenarios(spec, instance_from_source(spec, np.random.default_rng(0))))


def test_products_of_the_context_with_a_row_per_node_relative_to_the_base():
    """Demand i = base_i (1 + sum of a_i,mn w_m w_n over m <= n), without noise."""
    weather = {"dist": "uniform", "low": -1, "high": 1, "size": 3, **GLOBAL}
    base = instance_from_source(load_spec(spec_data()), np.random.default_rng(0))
    table = np.random.default_rng(1).normal(0, 0.1, size=(base.n_nodes, 6))
    dist = {
        "dist": "affine_context",
        "context": "weather",
        "base": "demand",
        "coef": table.tolist(),
        "terms": "products",
        "relative": True,
        "lower": 0.0,
    }
    inst = replace(base, distributions={**base.distributions, "demand": dist})
    data = spec_data(weather, {"revealed": "on_arrival"})
    scenario = sample_scenario(bind(load_spec(data), inst), 3)
    w = scenario["context.weather"]
    terms = [w[0] * w[0], w[0] * w[1], w[0] * w[2], w[1] * w[1], w[1] * w[2], w[2] * w[2]]
    expected = np.maximum(base.demands * (1 + table @ np.array(terms)), 0)
    np.testing.assert_allclose(scenario["demand"][1:], expected[1:])


def test_arc_effects_relative_to_the_travel_times():
    """Travel time of an arc = base (1 + a w + noise): the noise is scaled by the arc's base."""
    base = instance_from_source(load_spec(spec_data()), np.random.default_rng(0))
    assert base.coords is not None
    times = np.hypot(*(base.coords[:, None] - base.coords[None]).transpose(2, 0, 1))
    rows = np.full((times.size, 1), 0.3).tolist()
    dist = {
        "dist": "affine_context",
        "context": "weather",
        "base": "travel_time",
        "coef": rows,
        "noise": {"dist": "uniform", "low": -0.1, "high": 0.1},
        "relative": True,
        "lower": 0.0,
    }
    inst = replace(
        base,
        extra={**base.extra, "travel_time": times},
        distributions={**base.distributions, "travel_time": dist},
    )
    data = spec_data({"dist": "uniform", "low": -1, "high": 1, **GLOBAL})
    data["uncertainty"]["travel_time"] = {"revealed": "on_arrival"}
    scenario = sample_scenario(bind(load_spec(data), inst), 0)
    off = ~np.eye(base.n_nodes, dtype=bool)
    share = scenario["travel_time"].reshape(times.shape)[off] / times[off] - 1
    noise = share - 0.3 * scenario["context.weather"][0]
    assert np.all(np.abs(noise) <= 0.1 + 1e-9)
    assert noise.std() == pytest.approx(0.2 / np.sqrt(12), rel=0.1)


@pytest.mark.parametrize("coef", [[1.0, 2.0], 1.0, [[1.0, 2.0]]])
def test_products_need_one_coefficient_per_product(coef):
    weather = {"dist": "uniform", "low": -1, "high": 1, "size": 2, **GLOBAL}
    with pytest.raises(ConfigError, match="3 products"):
        load_spec(spec_data(weather, demand(coef, terms="products")))


def test_a_table_needs_one_row_per_node():
    data = spec_data(demand_spec=demand([[1.0], [2.0]]))
    with pytest.raises(ConfigError, match="has 2 rows; expected one for each of the"):
        sample_scenario(problem_of(data), 0)
