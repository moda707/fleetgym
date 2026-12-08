"""SB3 adapters.

Vectorized environments, default hyperparameters, policy settings, and an adapter that lets a
trained model run through the evaluation harness.
"""

from __future__ import annotations

from collections.abc import Mapping
from importlib import resources
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from numpy.typing import NDArray
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from fleetgym.baselines.protocol import PolicyBase
from fleetgym.envs.env import FleetGymEnv
from fleetgym.envs.factory import make
from fleetgym.envs.rewards import RewardLike, TrainReward
from fleetgym.errors import ConfigError
from fleetgym.interfaces.observations import (
    ObservationBuilder,
    ObservationLike,
    context_size,
    make_observation,
)
from fleetgym.spec import ProblemSpec

__all__ = ["ALGORITHMS", "SB3Policy", "make_sb3_vec", "policy_settings", "sb3_defaults"]

ALGORITHMS = ("maskable_ppo", "maskable_dqn")


def make_sb3_vec(
    env: str | Path | ProblemSpec | Mapping[str, Any],
    n_envs: int = 1,
    *,
    seed: int = 0,
    subprocess: bool = False,
    train_reward: RewardLike | None = None,
    **env_kwargs: Any,
) -> VecEnv:
    """``n_envs`` monitored copies of an environment in an SB3 vector env (copy ``i``: seed + i).

    Parameters
    ----------
    env
        Environment ID, YAML path, spec or spec dictionary.
    n_envs
        Number of copies.
    seed
        Seed of the first copy.
    subprocess
        Run each copy in a process of its own.
    train_reward
        The reward of the training: a factor (``0.01``: rewards in hundreds) or a function
        ``f(reward, info)``. Evaluations report the real cost.
    **env_kwargs
        Passed to `fleetgym.make`: ``instances``, ``observation``, ``max_nodes``, ...
    """
    if n_envs < 1:
        raise ValueError(f"n_envs must be positive, got {n_envs}")

    def factory(rank: int) -> Any:
        def build() -> Monitor:
            made: Any = make(env, **env_kwargs)
            if train_reward is not None:
                made = TrainReward(made, train_reward)
            made.reset(seed=seed + rank)
            return Monitor(made)

        return build

    factories = [factory(i) for i in range(n_envs)]
    vec = SubprocVecEnv(factories) if subprocess else DummyVecEnv(factories)
    vec.seed(seed)
    return vec


def sb3_defaults(env_id: str, algo: Literal["maskable_ppo", "maskable_dqn"]) -> dict[str, Any]:
    """Default hyperparameters of ``algo`` for ``env_id`` (the ``default`` entry if none)."""
    if algo not in ALGORITHMS:
        raise ValueError(f"unknown algorithm {algo!r}; known: {', '.join(ALGORITHMS)}")
    path = resources.files("fleetgym.agents") / "hyperparams" / f"{algo}.yaml"
    table = yaml.safe_load(path.read_text(encoding="utf-8"))
    return dict(table.get(env_id, table["default"]))


def policy_settings(
    algo: Literal["maskable_ppo", "maskable_dqn"], policy: str, *, embed_dim: int = 64
) -> tuple[Any, dict[str, Any]]:
    """The SB3 policy class and ``policy_kwargs`` for ``algo`` and a policy name.

    ``policy`` is ``"gat"``, ``"attention"``, ``"mlp"`` or an encoder of your own
    (`fleetgym.nn.register`).
    """
    from fleetgym.nn.registry import MODULES

    if policy not in MODULES:
        raise ValueError(f"unknown policy {policy!r}; known: {', '.join(MODULES.names())}")
    if algo == "maskable_ppo":
        from fleetgym.nn.policies import MaskableGraphPolicy

        extractor = {"encoder": policy, "embed_dim": embed_dim}
        return MaskableGraphPolicy, {"features_extractor_kwargs": extractor}
    from fleetgym.agents.maskable_dqn import MaskableDQNPolicy, MaskableGraphDQNPolicy

    if policy == "mlp":
        return MaskableDQNPolicy, {"net_arch": [128, 128]}
    extractor = {"encoder": policy, "embed_dim": embed_dim}
    return MaskableGraphDQNPolicy, {"features_extractor_kwargs": extractor}


def trained_on(model: BaseAlgorithm) -> ObservationLike | None:
    """The observation of the model's training environment; remembered in the model itself."""
    known = getattr(model, "fleetgym_observation", None)
    vec = model.get_env()
    if known is None and vec is not None:
        try:
            known = vec.get_attr("observation", indices=[0])[0]
        except AttributeError:  # an environment of the user's own: use what it returns
            return None
        model.fleetgym_observation = known  # type: ignore[attr-defined]  # saved with the model
    return known


class SB3Policy(PolicyBase):
    """A trained SB3 model as a `Policy` (deterministic, masked actions).

    Parameters
    ----------
    model
        The model.
    name
        Name in tables.
    observation
        The observation it was trained on. Default: that of the model's training environment, so a
        trained policy can be compared with others in any environment of the problem. Models saved
        by `ScenarioEval`, and every `MaskableDQN`, remember it.
    """

    name = "sb3"

    def __init__(
        self,
        model: BaseAlgorithm,
        *,
        name: str | None = None,
        observation: ObservationLike | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        if name:
            self.name = name
        self.observation = observation if observation is not None else trained_on(model)
        self._builder: ObservationBuilder | None = None

    def reset(self, env: FleetGymEnv) -> None:
        """Bind to ``env``; build the policy's own observation if ``env`` has another one."""
        super().reset(env)
        self._builder = None
        if self.observation is not None and self.observation != getattr(env, "observation", None):
            spec = env.problem_spec
            self._builder = make_observation(
                self.observation,
                spec.decisions,
                env.max_nodes,
                env.max_vehicles,
                env.interface.n_actions,
                context=context_size(spec),
            )
        trained = getattr(self.model.action_space, "n", None)
        slots = getattr(env.action_space, "n", None)
        if trained is not None and slots is not None and trained != slots:
            raise ConfigError(
                f"the policy was trained with {trained} actions and this environment has {slots}: "
                "use the same `decisions` and the same `max_nodes` (the largest instance you will "
                "test on); `compare_policies(problems=...)` compares agents with different actions"
            )

    def see(self, obs: dict[str, NDArray[Any]], info: dict[str, Any]) -> dict[str, NDArray[Any]]:
        """The observation the model was trained on, for the bound environment's current state."""
        if self._builder is None:
            return obs
        return self.env.observe_with(self._builder)

    def choose(self, obs: dict[str, NDArray[Any]], mask: NDArray[Any]) -> Any:
        """The model's deterministic action for one observation, or one per row of a batch."""
        kwargs: dict[str, Any] = {"deterministic": True}
        if hasattr(self.model.policy, "_get_action_dist_from_latent"):
            kwargs["action_masks"] = mask
        return self.model.predict(obs, **kwargs)[0]

    def act(self, obs: dict[str, NDArray[Any]], info: dict[str, Any]) -> int:
        """The model's deterministic action under the current mask."""
        return int(self.choose(self.see(obs, info), np.asarray(info["action_mask"])))
