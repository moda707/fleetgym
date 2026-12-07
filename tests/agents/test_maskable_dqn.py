"""`MaskableDQN.state_value`: the return expected from a state."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("sb3_contrib")

import torch

from fleetgym.agents import MaskableDQN, MaskableDQNPolicy, make_sb3_vec
from fleetgym.data import Instance
from fleetgym.envs import make

pytestmark = pytest.mark.extras_sb3

LINE = Instance(
    name="line",
    source="test",
    demands=np.array([0.0, 1.0, 1.0]),
    coords=np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]),
    vehicle_types=({"capacity": 2.0},),
)
SPEC = {"extends": "CVRP-v1", "network": {"rounding": "none"}}


def test_state_value_is_the_best_valid_q_value():
    model = MaskableDQN(MaskableDQNPolicy, make_sb3_vec(SPEC, n_envs=1, seed=0, instance=LINE))
    obs, info = make(SPEC, instance=LINE).reset(seed=0)
    with torch.no_grad():
        q = model.q_net(model.policy.obs_to_tensor(obs)[0]).numpy()[0]
    value = model.state_value(obs)
    assert isinstance(value, float)
    assert value == pytest.approx(q[info["action_mask"]].max(), abs=1e-5)
    batch = {k: np.stack([v, v]) for k, v in obs.items()}
    assert model.state_value(batch) == pytest.approx([value, value], abs=1e-5)


def test_a_trained_value_is_the_cost_of_the_episode():
    """Any route through two customers on a line and back costs 4 (6 with two trips)."""
    model = MaskableDQN(
        MaskableDQNPolicy,
        make_sb3_vec(SPEC, n_envs=1, seed=0, instance=LINE),
        learning_rate=3e-3,
        learning_starts=100,
        gamma=1.0,
        train_freq=1,
        target_update_interval=50,
        seed=0,
    )
    model.learn(1_500)
    obs, _ = make(SPEC, instance=LINE).reset(seed=0)
    assert model.state_value(obs) == pytest.approx(-4.0, abs=0.4)
