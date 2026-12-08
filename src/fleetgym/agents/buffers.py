"""Replay buffer with multi-step returns for dictionary observations (SB3 has it for arrays)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from stable_baselines3.common.buffers import DictReplayBuffer
from stable_baselines3.common.type_aliases import DictReplayBufferSamples

__all__ = ["NStepDictReplayBuffer"]


class NStepDictReplayBuffer(DictReplayBuffer):
    """Transitions over ``n_steps`` decisions, cut at the end of the episode.

    A sample holds the discounted sum of the next ``n_steps`` rewards, the observation after them
    and the discount of its value.

    Parameters
    ----------
    n_steps
        Decisions per transition.
    gamma
        Discount factor.
    """

    def __init__(self, *args: Any, n_steps: int = 3, gamma: float = 1.0, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if n_steps < 1:
            raise ValueError(f"n_steps must be positive, got {n_steps}")
        self.n_steps, self.gamma = n_steps, gamma

    def _get_samples(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, batch_inds: np.ndarray, env: Any = None
    ) -> DictReplayBufferSamples:
        envs = np.random.randint(0, self.n_envs, size=batch_inds.shape)  # noqa: NPY002 - as SB3
        steps = (batch_inds[:, None] + np.arange(self.n_steps)) % self.buffer_size
        ends = (self.dones[steps, envs[:, None]] + self.timeouts[steps, envs[:, None]]) > 0
        ends |= steps == (self.pos - 1) % self.buffer_size  # the newest: what follows is old
        last = np.where(ends.any(axis=1), ends.argmax(axis=1), self.n_steps - 1)
        used = np.arange(self.n_steps) <= last[:, None]
        rewards = self._normalize_reward(self.rewards[steps, envs[:, None]], env)
        powers = self.gamma ** np.arange(self.n_steps, dtype=np.float32)
        returns = (rewards * powers * used).sum(axis=1, keepdims=True).astype(np.float32)
        final = steps[np.arange(len(steps)), last]
        dones = self.dones[final, envs] * (1 - self.timeouts[final, envs])
        now = {k: v[batch_inds, envs] for k, v in self.observations.items()}
        obs = self._normalize_obs(now, env)
        after = self._normalize_obs(
            {k: v[final, envs] for k, v in self.next_observations.items()}, env
        )
        assert isinstance(obs, dict)
        assert isinstance(after, dict)

        def tensors(arrays: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
            return {k: self.to_torch(v) for k, v in arrays.items()}

        return DictReplayBufferSamples(
            observations=tensors(obs),
            actions=self.to_torch(self.actions[batch_inds, envs]),
            next_observations=tensors(after),
            dones=self.to_torch(dones.reshape(-1, 1).astype(np.float32)),
            rewards=self.to_torch(returns),
            discounts=self.to_torch((self.gamma ** (last + 1.0)).reshape(-1, 1).astype(np.float32)),
        )
