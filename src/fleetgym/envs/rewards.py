"""A reward for training that differs from the cost: the ``train_reward`` argument."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import gymnasium as gym

from fleetgym.sim.engine import Epoch
from fleetgym.sim.info_state import InformationState

__all__ = ["Potential", "RewardLike", "TrainReward"]


@dataclass(frozen=True)
class Potential:
    """Potential-based shaping: a training reward that depends on the state.

    The training reward is ``scale * reward + gamma * potential(next state) - potential(state)``.
    The potential after the last decision is 0. Shaping of this form does not change which policy
    is optimal.

    Parameters
    ----------
    potential
        ``potential(info, epoch)``: how good a state is, from what is known, like the functions of
        `fleetgym.vector_observation`.
    scale
        Factor of the environment's reward.
    gamma
        The discount factor of your algorithm.
    """

    potential: Callable[[InformationState, Epoch], float]
    scale: float = 1.0
    gamma: float = 1.0


#: A factor, a function ``f(reward, info)``, or a `Potential`.
RewardLike = float | Callable[[float, dict[str, Any]], float] | Potential


class TrainReward(gym.Wrapper[Any, Any, Any, Any]):
    """Replaces the reward during training. Costs in ``info`` and in evaluations stay real.

    Parameters
    ----------
    env
        The environment.
    reward
        A factor (``0.01``: rewards in hundreds), or a function ``f(reward, info)`` that returns the
        training reward. ``info["costs"]`` has the cost components of the step. For a reward that
        depends on the state: `Potential`.
    """

    def __init__(self, env: gym.Env[Any, Any], reward: RewardLike) -> None:
        super().__init__(env)
        self._shaping = reward if isinstance(reward, Potential) else None
        self._function = reward if callable(reward) else None
        self._factor = float(reward) if isinstance(reward, int | float) else 1.0
        self._last = 0.0

    def _potential(self) -> float:
        base: Any = self.env.unwrapped
        if self._shaping is None or base.epoch is None:
            return 0.0
        return float(self._shaping.potential(base.simulator.info, base.epoch))

    def reset(self, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        """Start an episode."""
        out = self.env.reset(**kwargs)
        self._last = self._potential()
        return out

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """The environment's step with the training reward."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self._shaping is not None:
            now = 0.0 if terminated else self._potential()
            value = self._shaping.scale * float(reward) + self._shaping.gamma * now - self._last
            self._last = now
        elif self._function is not None:
            value = self._function(float(reward), info)
        else:
            value = self._factor * float(reward)
        return obs, float(value), terminated, truncated, info
