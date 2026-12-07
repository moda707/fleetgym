"""`MaskableDQN.state_value`: the return expected from a state."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("sb3_contrib")

import torch
from sb3_contrib import MaskablePPO

import fleetgym as fg
from fleetgym.agents import MaskableDQN, MaskableDQNPolicy, make_sb3_vec, policy_settings
from fleetgym.data import Instance
from fleetgym.envs import make
from fleetgym.errors import ConfigError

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


@pytest.mark.parametrize("encoder", ["gat", "attention", "tests.own"])
def test_a_graph_network_is_trained_saved_and_used(encoder, tmp_path):
    """`policy_settings` gives DQN the encoder that was asked for, also one of your own."""
    from fleetgym.nn import GATEncoder, register
    from fleetgym.nn.policies import GraphFeaturesExtractor
    from fleetgym.nn.registry import MODULES

    class Own(GATEncoder):
        pass

    register("tests.own")(Own)
    try:
        policy, kwargs = policy_settings("maskable_dqn", encoder, embed_dim=16)
        seen = {"instance": LINE, "observation": "scaled_graph"}
        vec = make_sb3_vec(SPEC, n_envs=1, seed=0, **seen)
        model = MaskableDQN(
            policy, vec, policy_kwargs=kwargs, learning_starts=20, batch_size=8, seed=0
        )
        extractor = model.q_net.features_extractor
        assert isinstance(extractor, GraphFeaturesExtractor)
        assert type(extractor.encoder) is MODULES.get(encoder) and not extractor.normalize
        before = [p.detach().clone() for p in model.q_net.parameters()]
        model.learn(100)
        moved = [
            not torch.equal(a, b) for a, b in zip(before, model.q_net.parameters(), strict=True)
        ]
        assert all(moved)  # encoder and head are both trained
        obs, info = make(SPEC, **seen).reset(seed=0)
        model.save(tmp_path / "model")
        loaded = MaskableDQN.load(tmp_path / "model")
        assert loaded.state_value(obs) == pytest.approx(model.state_value(obs))
        assert info["action_mask"][int(loaded.predict(obs, deterministic=True)[0])]
    finally:
        MODULES.unregister("tests.own")


def test_a_vector_of_your_own_trains_an_mlp_and_not_a_graph_network():
    def features(info, epoch):
        vehicle = info.vehicle(epoch.vehicle)
        return [vehicle.load / vehicle.capacity, vehicle.node, *info.pending()]

    vec = make_sb3_vec(
        SPEC, seed=0, instance=LINE, observation=fg.vector_observation(features, size=5)
    )
    policy, kwargs = policy_settings("maskable_dqn", "mlp")
    MaskableDQN(policy, vec, policy_kwargs=kwargs, learning_starts=20, seed=0).learn(60)
    MaskablePPO("MultiInputPolicy", vec, n_steps=32, batch_size=16, seed=0).learn(32)
    policy, kwargs = policy_settings("maskable_dqn", "gat")
    with pytest.raises(ConfigError, match="needs an observation with nodes"):
        MaskableDQN(policy, vec, policy_kwargs=kwargs)
