"""Uniformly random valid play, for checkers and tests (no ``hypothesis`` needed)."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from fleetgym.envs.env import FleetGymEnv
from fleetgym.envs.ev_env import EVShortestPathEnv

__all__ = ["random_masked_rollout", "random_valid_action"]


def random_valid_action(env: FleetGymEnv | EVShortestPathEnv, rng: np.random.Generator) -> Any:
    """A uniformly random valid action: an index, or a 0/1 array for multi-binary dispatch.

    For discrete actions it draws exactly as ``int(rng.choice(np.flatnonzero(mask)))``.
    """
    mask = env.action_masks()
    if isinstance(env.action_space, gym.spaces.MultiBinary):
        pairs = mask.reshape(-1, 2)
        return np.array([rng.choice(np.flatnonzero(p)) for p in pairs], dtype=np.int8)
    return int(rng.choice(np.flatnonzero(mask)))


def random_masked_rollout(
    env: FleetGymEnv | EVShortestPathEnv,
    rng: np.random.Generator,
    *,
    seed: int = 0,
    max_steps: int = 10_000,
) -> float:
    """Play uniformly random valid actions until the episode ends; return the episode return.

    With ``initial_requests: mandatory``, `fleetgym.errors.InstanceError` is raised by the reset
    when the requests known at the start do not fit (random instances may be infeasible).

    Raises
    ------
    RuntimeError
        If the episode does not end within ``max_steps`` (a livelock).
    """
    env.reset(seed=seed)
    total = 0.0
    for _ in range(max_steps):
        _, reward, terminated, truncated, _ = env.step(random_valid_action(env, rng))
        total += float(reward)
        if terminated or truncated:
            return total
    raise RuntimeError(f"episode did not end within {max_steps} steps")
