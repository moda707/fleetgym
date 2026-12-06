"""Every pair of features runs validated, non-anticipative episodes or names its gap (M22d)."""

import numpy as np
import pytest

from fleetgym.envs.env import FleetGymEnv
from fleetgym.spec import load_spec
from fleetgym.spec.binding import instance_from_source
from fleetgym.testing.combinations import (
    EXCLUSIVE,
    classify,
    combination_instance,
    compose,
    pairs,
)
from fleetgym.testing.non_anticipativity import check_non_anticipativity
from fleetgym.testing.random_play import random_masked_rollout
from fleetgym.testing.validator import validate
from tests.families import instance_source

INSTANCE = instance_from_source(
    load_spec({"extends": "DVRP-v1", "instance_source": instance_source("dvrp")}),
    np.random.default_rng(0),
)


@pytest.mark.parametrize("pair", pairs(), ids=lambda p: "+".join(p))
def test_pair(pair):
    status, message = classify(pair, INSTANCE)
    if frozenset(pair) in EXCLUSIVE:
        assert status == "exclusive"
        return
    if status == "not built":
        assert message  # the gap is named (a NotInScopeError)
        return
    env = FleetGymEnv(compose(*pair), instance=combination_instance(INSTANCE))
    for seed in range(2):
        random_masked_rollout(env, np.random.default_rng(seed), seed=seed)
        report = validate(env.event_log, env.problem_spec, env.base_instance, scenario=env.scenario)
        assert report.ok, report
    check_non_anticipativity(env, seed=1, n_forks=2)
