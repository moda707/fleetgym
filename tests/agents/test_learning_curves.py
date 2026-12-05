"""Learning curves: validation losses equal the algorithms' own losses (ADR 0027)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sb3_contrib")

from sb3_contrib import MaskablePPO  # noqa: E402

import fleetgym as fg  # noqa: E402
from fleetgym.agents import (  # noqa: E402
    LearningCurves,
    MaskableDQN,
    MaskableDQNPolicy,
    make_sb3_vec,
    policy_settings,
    validation_episode,
)
from tests.families import instance_source  # noqa: E402

pytestmark = pytest.mark.extras_sb3

TINY = {"extends": "CVRP-v1", "instance_source": instance_source("tiny")}


def ppo() -> MaskablePPO:
    policy, kwargs = policy_settings("maskable_ppo", "mlp", embed_dim=16)
    return MaskablePPO(
        policy,
        make_sb3_vec(TINY, 2),
        n_steps=16,
        batch_size=16,
        gamma=0.9,
        gae_lambda=0.8,
        seed=0,
        policy_kwargs=kwargs,
    )


def dqn() -> MaskableDQN:
    return MaskableDQN(
        MaskableDQNPolicy,
        make_sb3_vec(TINY, 2),
        seed=0,
        gamma=0.9,
        learning_starts=20,
        buffer_size=500,
        batch_size=16,
    )


def transitions(model, seed: int):
    """Replay the deterministic policy by hand: observations, actions, rewards."""
    env = fg.make(TINY)
    obs, _ = env.reset(seed=seed)
    states, actions, rewards = [], [], []
    while True:
        if isinstance(model, MaskablePPO):
            action, _ = model.predict(obs, deterministic=True, action_masks=env.action_masks())
        else:
            action, _ = model.predict(obs, deterministic=True)
        states.append(obs)
        actions.append(int(action))
        obs, reward, terminated, truncated, _ = env.step(int(action))
        rewards.append(float(reward))
        if terminated or truncated:
            return states, actions, rewards


def test_ppo_validation_loss_is_the_value_loss_on_gae_returns():
    model = ppo()
    ret, loss, steps = validation_episode(model, fg.make(TINY), seed=3)
    states, _, rewards = transitions(model, 3)
    values = []
    for obs in states:
        tensor, _ = model.policy.obs_to_tensor(obs)
        values.append(float(model.policy.predict_values(tensor).detach()))
    advantage, returns = 0.0, []
    for t in reversed(range(len(rewards))):  # the episode ends with a terminal step
        following = values[t + 1] if t + 1 < len(rewards) else 0.0
        delta = rewards[t] + 0.9 * following - values[t]
        advantage = delta + 0.9 * 0.8 * advantage
        returns.insert(0, advantage + values[t])
    expected = np.mean((np.array(returns) - np.array(values)) ** 2)
    assert steps == len(rewards) and ret == pytest.approx(sum(rewards))
    assert loss == pytest.approx(expected, rel=1e-4)


def test_dqn_validation_loss_is_the_td_loss():
    model = dqn()
    ret, loss, steps = validation_episode(model, fg.make(TINY), seed=3)
    states, actions, rewards = transitions(model, 3)
    errors = []
    for t, obs in enumerate(states):
        tensor, _ = model.policy.obs_to_tensor(obs)
        q = float(model.q_net(tensor)[0, actions[t]].detach())
        target = rewards[t]
        if t + 1 < len(states):
            following, _ = model.policy.obs_to_tensor(states[t + 1])
            target += 0.9 * float(model.q_net_target(following).max().detach())
        error = abs(q - target)
        errors.append(0.5 * error**2 if error < 1 else error - 0.5)  # Huber, delta 1
    assert steps == len(rewards) and ret == pytest.approx(sum(rewards))
    assert loss == pytest.approx(np.mean(errors), rel=1e-4)


def test_validation_episode_rejects_other_algorithms():
    with pytest.raises(TypeError, match="no validation loss"):
        validation_episode(object(), fg.make(TINY), seed=0)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("make_model", [ppo, dqn], ids=["ppo", "dqn"])
def test_learning_curves_record_train_and_validation(make_model):
    model = make_model()
    curves = LearningCurves(fg.make(TINY), seeds=[1, 2], every=32)
    model.learn(96, callback=curves)
    data = curves.curves
    for key in ("return/train", "return/validation", "loss/train", "loss/validation"):
        assert data[key], key
        assert all(np.isfinite(v) for _, v in data[key])
    validation_steps = [step for step, _ in data["return/validation"]]
    assert validation_steps[0] == 0 and validation_steps[-1] == model.num_timesteps
    assert validation_steps == sorted(validation_steps)
    for key in ("loss/train", "return/validation"):
        steps = [step for step, _ in data[key]]
        assert steps == sorted(set(steps)), key  # one value per step
    assert data["loss/train"] == data[curves.train_loss_key]
    expected = "train/value_loss" if isinstance(model, MaskablePPO) else "train/loss"
    assert curves.train_loss_key == expected


def test_learning_curves_check_arguments():
    with pytest.raises(ValueError, match="every"):
        LearningCurves(fg.make(TINY), seeds=[1], every=0)
    with pytest.raises(ValueError, match="seed"):
        LearningCurves(fg.make(TINY), seeds=[])
