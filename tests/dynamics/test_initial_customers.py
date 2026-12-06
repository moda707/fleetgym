"""Only the first customers are known at the start (`initial_customers`, ADR 0030)."""

from dataclasses import replace

import numpy as np
import pytest

import fleetgym as fg
from fleetgym.errors import ConfigError
from fleetgym.spec import load_spec
from fleetgym.spec.binding import bind
from fleetgym.testing.non_anticipativity import check_non_anticipativity
from fleetgym.testing.random_play import random_masked_rollout
from fleetgym.testing.validator import validate
from fleetgym.uncertainty.requests import sample_requests
from tests.dynamics.test_per_customer import LINE, data


def some_known(k=1, **extra):
    return replace(LINE, extra={**LINE.extra, "initial_customers": k, **extra})


def spec(initial="instance", **dynamics):
    arrivals = {"process": "poisson", "rate": 0.2}
    raw = data(
        initial_requests=initial, arrivals=arrivals, cutoff=50, request_class={"sample": "rows"}
    )
    raw["dynamics"] |= {"max_requests": 40, **dynamics}
    return load_spec(raw)


def test_the_first_customers_are_known_and_every_customer_may_call():
    bound = bind(spec(), some_known(1))
    sites = set()
    for seed in range(30):
        values = sample_requests(bound, seed)
        release, site = values["request.release"], values["request.site"].astype(int)
        assert release.size == 1 + 1 + 40
        assert release[1] == 0
        assert site[1] == 1
        assert np.all(release[2:] > 0)
        sites |= set(site[2:][np.isfinite(release[2:])])
    assert sites == {1, 2, 3}


@pytest.mark.parametrize("initial", ["instance", "mandatory"])
def test_episodes_validate_and_are_non_anticipative(initial):
    plan = {"plan_vehicle": np.array([-1, 1, 0, -1]), "plan_order": np.zeros(4)}
    instance = some_known(2, **plan)
    env = fg.make(spec(initial), instance=instance)
    for seed in range(10):
        random_masked_rollout(env, np.random.default_rng(seed), seed=seed)
        report = validate(env.event_log, env.problem_spec, instance, scenario=env.scenario)
        assert report.ok, report
        accepted = [r["node"] for r in env.event_log.of_kind("accept") if r["time"] == 0]
        assert {1, 2} <= set(accepted)  # on their planned routes
    check_non_anticipativity(env, seed=1)


def test_contradictions_are_errors():
    with pytest.raises(ConfigError, match="contradicts"):
        bind(spec("none"), some_known(1))
    with pytest.raises(ConfigError, match="there are 3 customers"):
        bind(spec(), some_known(4))
    plan = {"plan_vehicle": np.array([-1, -1, 0, -1]), "plan_order": np.zeros(4)}
    with pytest.raises(ConfigError, match="not known at the start"):
        bind(spec(), some_known(1, **plan))
    with pytest.raises(ConfigError, match="needs requests of the day"):
        bind(load_spec({"extends": "CVRP-v1"}), some_known(1))
