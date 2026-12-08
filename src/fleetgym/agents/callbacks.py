"""Training callbacks: validation, cost logging and learning curves."""

from __future__ import annotations

import copy
import itertools
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3 import DQN
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import KVWriter
from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm
from stable_baselines3.common.policies import ActorCriticPolicy

from fleetgym.agents.sb3 import SB3Policy, trained_on
from fleetgym.data.instance import Instance
from fleetgym.data.instance_set import InstanceSet, read_instance_set
from fleetgym.envs.env import FleetGymEnv
from fleetgym.envs.factory import make

__all__ = ["CostComponentLogger", "LearningCurves", "ScenarioEval", "validation_episode"]


class ScenarioEval(BaseCallback):
    """Every ``every`` steps, play the model on validation days; keep the best network.

    The costs are the real ones, whatever ``train_reward`` is. After training, `restore_best` puts
    the best network back into the model. For reported results use `fleetgym.eval.evaluate` on test
    instances afterwards.

    Parameters
    ----------
    env
        The problem (ID, YAML path, spec), or an environment. The model's own observation is used.
    seeds
        Seeds of the validation days.
    every
        Steps between evaluations.
    instances
        Validation instances: each is played once per seed (default: the environment's own).
    folder
        Save ``best.zip`` (the best network), ``last.zip`` (to continue after an interruption) and
        ``history.json`` here at every evaluation.
    **env_kwargs
        Passed to `fleetgym.make` when ``env`` is not an environment.

    Attributes
    ----------
    history
        ``(step, mean cost)`` of every evaluation.
    best
        The best of them.
    """

    def __init__(
        self,
        env: Any,
        seeds: Sequence[int],
        every: int = 10_000,
        *,
        instances: InstanceSet | Sequence[Instance] | str | Path | None = None,
        folder: str | Path | None = None,
        **env_kwargs: Any,
    ) -> None:
        super().__init__()
        if every < 1:
            raise ValueError(f"every must be positive, got {every}")
        read = read_instance_set(instances) if isinstance(instances, str | Path) else instances
        if not isinstance(env, FleetGymEnv):
            if read is not None:
                env_kwargs["instances"] = read
            env = make(env, **env_kwargs)
        self.eval_env: FleetGymEnv = env
        self.instances = None if read is None else list(read)
        self.seeds = list(seeds)
        self.every = every
        self.folder = None if folder is None else Path(folder)
        if self.folder is not None:
            self.folder.mkdir(parents=True, exist_ok=True)
        self.history: list[tuple[int, float]] = []
        self.best: tuple[int, float] | None = None
        self._best_network: dict[str, torch.Tensor] = {}
        self._next = every
        self._envs: list[FleetGymEnv] = []

    def _on_training_start(self) -> None:
        self._next = self.num_timesteps + self.every
        trained_on(self.model)  # so that the saved models know their observation

    def _on_step(self) -> bool:
        # Several environments advance the count by more than 1: it may skip multiples of `every`.
        if self.num_timesteps >= self._next:
            while self._next <= self.num_timesteps:
                self._next += self.every
            self._evaluate()
        return True

    def _evaluate(self) -> None:
        days = list(itertools.product(self.instances or [None], self.seeds))
        if not self._envs:
            self._envs = [self.eval_env.clone() for _ in days]
        mean = float(np.mean(play_together(SB3Policy(self.model), self._envs, days)))
        self.history.append((self.num_timesteps, mean))
        self.logger.record("eval/mean_cost", mean)
        if self.best is None or mean < self.best[1]:
            self.best = self.history[-1]
            state = self.model.policy.state_dict()
            self._best_network = {k: v.detach().clone() for k, v in state.items()}
            if self.folder is not None:
                self.model.save(self.folder / "best.zip")
        if self.folder is not None:
            self.model.save(self.folder / "last.zip")
            (self.folder / "history.json").write_text(json.dumps(self.history) + "\n")

    def restore_best(self) -> None:
        """Put the best network of the evaluations back into the model.

        Raises
        ------
        RuntimeError
            If no evaluation has run (train for at least ``every`` steps).
        """
        if self.best is None:
            raise RuntimeError(f"no evaluation has run: train for at least {self.every} steps")
        self.model.policy.load_state_dict(self._best_network)


def play_together(
    policy: SB3Policy, envs: Sequence[FleetGymEnv], days: Sequence[tuple[Instance | None, int]]
) -> list[float]:
    """Cost of ``policy`` on each ``(instance, seed)``, all days played side by side.

    The network sees all running days in one batch, which is much faster than one day at a time.
    """
    costs = [0.0] * len(days)
    states: dict[int, Any] = {}
    for k, (instance, seed) in enumerate(days):
        options = None if instance is None else {"instance": instance}
        states[k] = envs[k].reset(seed=seed, options=options)
    players = {k: copy.copy(policy) for k in states}
    for k, player in players.items():
        player.reset(envs[k])
    while states:
        running = list(states)
        seen = [players[k].see(*states[k]) for k in running]
        masks = np.stack([np.asarray(states[k][1]["action_mask"]) for k in running])
        for k, action in zip(running, policy.choose(_stack(seen), masks), strict=True):
            obs, reward, terminated, truncated, info = envs[k].step(int(action))
            costs[k] -= float(reward)
            states[k] = (obs, info)
            if terminated or truncated:
                del states[k]
    return costs


class CostComponentLogger(BaseCallback):
    """Log the mean of each cost component per finished episode (``costs/<component>``)."""

    def __init__(self) -> None:
        super().__init__()
        self._totals: dict[int, dict[str, float]] = {}

    def _on_step(self) -> bool:
        infos: list[dict[str, Any]] = self.locals.get("infos", [])
        dones = self.locals.get("dones", np.zeros(len(infos), dtype=bool))
        for i, (info, done) in enumerate(zip(infos, dones, strict=False)):
            total = self._totals.setdefault(i, {})
            for component, amount in info.get("costs", {}).items():
                total[component] = total.get(component, 0.0) + float(amount)
            if done:
                for component, amount in total.items():
                    self.logger.record_mean(f"costs/{component}", amount)
                self._totals[i] = {}
        return True


class _Recorder(KVWriter):
    """Keep every value SB3 dumps, as ``key -> [(step, value), ...]``."""

    def __init__(self, curves: dict[str, list[tuple[int, float]]]) -> None:
        self.curves = curves

    def write(
        self, key_values: dict[str, Any], key_excluded: dict[str, tuple[str, ...]], step: int = 0
    ) -> None:
        for key, value in key_values.items():
            if isinstance(value, int | float | np.number) and not isinstance(value, bool):
                self.curves.setdefault(key, []).append((int(step), float(value)))

    def close(self) -> None:
        """Nothing to release."""


def _stack(observations: list[Any]) -> Any:
    if isinstance(observations[0], dict):
        return {key: np.stack([o[key] for o in observations]) for key in observations[0]}
    return np.stack(observations)


def _action_masks(env: gym.Env) -> np.ndarray | None:
    masks = getattr(env, "action_masks", None)
    return np.asarray(masks()) if callable(masks) else None


def validation_episode(model: BaseAlgorithm, env: gym.Env, seed: int) -> tuple[float, float, int]:
    """Play the model's deterministic policy for one episode; return ``(return, loss, steps)``.

    The return is the sum of the rewards of ``env``. The loss is the algorithm's own critic loss on
    the episode's transitions:

    * on-policy algorithms (PPO, MaskablePPO, A2C): the value loss, the mean squared error between
      ``V(s)`` and the GAE(lambda) returns computed with the model's ``gamma`` and ``gae_lambda``
      (SB3's ``train/value_loss`` without value clipping);
    * DQN and MaskableDQN: the TD loss, Huber between ``Q(s, a)`` and
      ``r + gamma * max_a' Q_target(s', a')`` (0 after the last step), SB3's ``train/loss``.

    Raises
    ------
    TypeError
        For other algorithms.
    """
    if not isinstance(model, OnPolicyAlgorithm | DQN):
        raise TypeError(f"no validation loss for {type(model).__name__}; use PPO- or DQN-type")
    obs, _ = env.reset(seed=seed)
    states, actions, rewards, ends = [], [], [], []
    last = obs
    while True:
        kwargs: dict[str, Any] = {"deterministic": True}
        masks = _action_masks(env)
        if masks is not None and isinstance(model, OnPolicyAlgorithm):
            kwargs["action_masks"] = masks
        action, _ = model.predict(obs, **kwargs)
        states.append(obs)
        actions.append(int(action))
        obs, reward, terminated, truncated, _ = env.step(int(action))
        rewards.append(float(reward))
        ends.append(terminated)
        if terminated or truncated:
            last = obs
            break
    policy = model.policy
    with torch.no_grad():
        batch, _ = policy.obs_to_tensor(_stack([*states, last]))
        r = torch.as_tensor(rewards, dtype=torch.float32, device=policy.device)
        done = torch.as_tensor(ends, dtype=torch.bool, device=policy.device)
        if isinstance(model, OnPolicyAlgorithm):
            critic = model.policy
            assert isinstance(critic, ActorCriticPolicy | MaskableActorCriticPolicy)
            values = critic.predict_values(batch).flatten()
            following = torch.where(done, torch.zeros_like(r), values[1:])
            deltas = r + model.gamma * following - values[:-1]
            advantages = torch.zeros_like(r)
            running = torch.zeros((), device=policy.device)
            for t in reversed(range(len(rewards))):
                keep = 0.0 if bool(done[t]) else 1.0
                running = deltas[t] + model.gamma * model.gae_lambda * keep * running
                advantages[t] = running
            loss = F.mse_loss(values[:-1], advantages + values[:-1])
        else:
            q = model.q_net(batch)
            chosen = q[:-1].gather(1, torch.as_tensor(actions, device=policy.device)[:, None])
            best = model.q_net_target(batch).max(dim=1).values[1:]
            best = torch.where(done | ~torch.isfinite(best), torch.zeros_like(best), best)
            loss = F.smooth_l1_loss(chosen.flatten(), r + model.gamma * best)
    return float(sum(rewards)), float(loss), len(rewards)


class LearningCurves(BaseCallback):
    """Record learning curves: SB3's training logs and periodic validation.

    ``curves`` maps a name to ``[(step, value), ...]``. It holds every value SB3 logs (for example
    ``rollout/ep_rew_mean``, ``train/loss``, ``train/value_loss``), and four standard curves:

    ``return/train``
        Mean episode return of the training episodes (SB3's ``rollout/ep_rew_mean``: the last 100
        episodes; needs `Monitor`-wrapped training environments, as `make_sb3_vec` and SB3's
        ``make_vec_env`` provide).
    ``return/validation``
        Mean return of the deterministic policy on the validation seeds.
    ``loss/train``
        The critic loss: ``train/value_loss`` for on-policy algorithms, ``train/loss`` for DQN.
    ``loss/validation``
        The same loss on the validation episodes (see `validation_episode`).

    Parameters
    ----------
    env
        The validation environment, built like the training environments (same wrappers, no
        `Monitor`). Use validation instances and seeds, never the test ones.
    seeds
        Validation scenario seeds (for example ``scenario_seeds(env_id, "validation", 16)``).
    every
        Training steps between validations; validation also runs at the start and the end.
    """

    def __init__(self, env: gym.Env, seeds: Sequence[int], every: int = 10_000) -> None:
        super().__init__()
        if every < 1:
            raise ValueError(f"every must be positive, got {every}")
        if not seeds:
            raise ValueError("LearningCurves needs at least one validation seed")
        self.eval_env = env
        self.seeds = list(seeds)
        self.every = every
        self.curves: dict[str, list[tuple[int, float]]] = {}
        self._next = 0
        self._recorder = _Recorder(self.curves)

    @property
    def train_loss_key(self) -> str:
        """The SB3 key of the training loss comparable to the validation loss."""
        return "train/value_loss" if isinstance(self.model, OnPolicyAlgorithm) else "train/loss"

    def _init_callback(self) -> None:
        if self._recorder not in self.model.logger.output_formats:
            self.model.logger.output_formats.append(self._recorder)

    def _on_training_start(self) -> None:
        self._next = self.num_timesteps
        self._validate()

    def _on_step(self) -> bool:
        if self.num_timesteps >= self._next:
            self._validate()
        return True

    def _on_training_end(self) -> None:
        step = self.num_timesteps
        pending = {  # losses of the last update, not dumped yet; one value per step
            key: value
            for key, value in self.model.logger.name_to_value.items()
            if not self.curves.get(key) or self.curves[key][-1][0] != step
        }
        self._recorder.write(pending, {}, step)
        last = self.curves.get("return/validation", [])
        if not last or last[-1][0] != step:
            self._validate()
        self._derive()

    def _validate(self) -> None:
        results = [validation_episode(self.model, self.eval_env, seed) for seed in self.seeds]
        step = self.num_timesteps
        mean_return = float(np.mean([r for r, _, _ in results]))
        mean_loss = float(np.mean([loss for _, loss, _ in results]))
        self.curves.setdefault("return/validation", []).append((step, mean_return))
        self.curves.setdefault("loss/validation", []).append((step, mean_loss))
        self.logger.record("validation/return", mean_return)
        self.logger.record("validation/loss", mean_loss)
        while self._next <= step:
            self._next += self.every

    def _derive(self) -> None:
        self.curves["return/train"] = list(self.curves.get("rollout/ep_rew_mean", []))
        self.curves["loss/train"] = list(self.curves.get(self.train_loss_key, []))
