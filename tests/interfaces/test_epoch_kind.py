"""``obs["epoch_kind"]``: one-hot kind of the current epoch (ADR 0028)."""

import numpy as np
import pytest

from fleetgym.interfaces.observations import EPOCH_KINDS
from tests.families import make_env


@pytest.mark.parametrize("env_id", ["CVRP-v1", "SVRP-v1", "DVRP-v1"])
def test_epoch_kind_matches_the_epoch(env_id):
    env = make_env(env_id)
    obs, info = env.reset(seed=0)
    rng = np.random.default_rng(0)
    seen = set()
    while True:
        kind = info["epoch_kind"]
        expected = np.zeros(len(EPOCH_KINDS), dtype=np.int8)
        if kind is not None:
            expected[EPOCH_KINDS.index(kind)] = 1
            seen.add(kind)
        np.testing.assert_array_equal(obs["epoch_kind"], expected)
        if kind is None:
            break
        obs, _, terminated, truncated, info = env.step(
            int(rng.choice(np.flatnonzero(env.action_masks())))
        )
        if terminated or truncated:
            assert not obs["epoch_kind"].any()
            break
    assert seen  # at least one decision was observed
