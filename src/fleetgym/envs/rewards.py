"""A reward for training that differs from the cost: the ``train_reward`` argument."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import gymnasium as gym

__all__ = ["RewardLike", "TrainReward"]

#: A factor, or a function ``f(reward, info)``.
RewardLike = float | Callable[[float, dict[str, Any]], float]


class TrainReward(gym.Wrapper[Any, Any, Any, Any]):
    """Replaces the reward during training. Costs in ``info`` and in evaluations stay real.

    Parameters
    ----------
    env
        The environment.
    reward
        A factor (``0.01``: rewards in hundreds), or a function ``f(reward, info)`` that returns the
        training reward. ``info["costs"]`` has the cost components of the step.
    """

    def __init__(self, env: gym.Env[Any, Any], reward: RewardLike) -> None:
        super().__init__(env)
        self._factor = None if callable(reward) else float(reward)
        self._function = reward if callable(reward) else None

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """The environment's step with the training reward."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self._function is not None:
            reward = self._function(float(reward), info)
        else:
            assert self._factor is not None
            reward = float(reward) * self._factor
        return obs, float(reward), terminated, truncated, info
