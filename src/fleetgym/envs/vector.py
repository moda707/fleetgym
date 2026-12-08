"""`make_vec` for vectorized environments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any, Literal

import gymnasium as gym

from fleetgym.envs.factory import make
from fleetgym.envs.rewards import RewardLike, TrainReward
from fleetgym.spec import ProblemSpec

__all__ = ["make_vec"]


class _NoNone(gym.Wrapper[Any, Any, Any, Any]):
    """Vector envs store ``info`` values in typed arrays, which cannot hold ``None``."""

    @staticmethod
    def _filled(info: dict[str, Any]) -> dict[str, Any]:
        empty = {"vehicle": -1, "epoch_kind": ""}
        return {k: empty.get(k, v) if v is None else v for k, v in info.items()}

    def reset(self, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        return obs, self._filled(info)

    def step(self, action: Any) -> tuple[Any, Any, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward, terminated, truncated, self._filled(info)


def _member(
    env: str | Path | ProblemSpec | Mapping[str, Any],
    overrides: Sequence[str],
    train_reward: RewardLike | None,
    env_kwargs: dict[str, Any],
) -> gym.Env[Any, Any]:
    made: gym.Env[Any, Any] = make(env, overrides=overrides, **env_kwargs)
    return _NoNone(made if train_reward is None else TrainReward(made, train_reward))


def make_vec(
    env: str | Path | ProblemSpec | Mapping[str, Any],
    n_envs: int,
    *,
    mode: Literal["sync", "async"] = "sync",
    overrides: Sequence[str] = (),
    train_reward: RewardLike | None = None,
    **env_kwargs: Any,
) -> gym.vector.VectorEnv:
    """Create ``n_envs`` copies of an environment in a Gymnasium vector env.

    Seed the vector env with ``reset(seed=s)``: copy ``i`` then uses seed ``s + i``.

    When an episode ends, the same step starts the next one (Gymnasium's same-step autoreset): the
    returned observation is the first of the new episode, so every row of ``obs["action_mask"]`` has
    a valid action. The last observation of the old episode is in ``info["final_obs"]``. Where
    nobody decides, ``info["vehicle"]`` is -1 and ``info["epoch_kind"]`` is empty.

    ``train_reward`` changes the reward (`TrainReward`): a factor, or a function
    ``f(reward, info)``.
    """
    if n_envs < 1:
        raise ValueError(f"n_envs must be positive, got {n_envs}")
    factories = [partial(_member, env, overrides, train_reward, env_kwargs) for _ in range(n_envs)]
    same_step = gym.vector.AutoresetMode.SAME_STEP
    if mode == "async":
        return gym.vector.AsyncVectorEnv(factories, autoreset_mode=same_step)
    if mode == "sync":
        return gym.vector.SyncVectorEnv(factories, autoreset_mode=same_step)
    raise ValueError(f"mode must be 'sync' or 'async', got {mode!r}")
