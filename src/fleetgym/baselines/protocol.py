"""The `Policy` protocol shared by baselines and learned agents (design §18).

A policy is bound to an environment with `reset` (at the start of an episode, or at any state for
rollouts) and then chooses actions with ``act(obs, info)``. ``anticipative`` marks policies that
read the true future (only the perfect-information benchmark); their results are labeled and never
compared as if they were achievable.
"""

from __future__ import annotations

import inspect
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, SupportsFloat, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from fleetgym.envs.env import FleetGymEnv
from fleetgym.envs.ev_env import EVShortestPathEnv
from fleetgym.sim.decisions import SetPlan

__all__ = [
    "Episode",
    "Policy",
    "PolicyBase",
    "as_policy",
    "run_episode",
    "step_action",
    "valid_actions",
]


@runtime_checkable
class Policy(Protocol):
    """What the evaluation harness needs from a policy."""

    name: str
    anticipative: bool

    def reset(self, env: Any) -> None:
        """Bind to ``env`` (at the start of an episode or at any later state).

        ``env`` is a `FleetGymEnv`, or an `EVShortestPathEnv` for the EV policies of
        `fleetgym.baselines.ev`.
        """

    def act(self, obs: dict[str, NDArray[Any]], info: dict[str, Any]) -> int | SetPlan:
        """The action for the current epoch, or a whole plan (`SetPlan`, planned routing)."""
        ...


class PolicyBase:
    """Convenience base class: stores the bound environment."""

    name = "policy"
    anticipative = False

    def __init__(self) -> None:
        self._env: FleetGymEnv | None = None

    @property
    def env(self) -> FleetGymEnv:
        """The bound environment."""
        if self._env is None:
            raise RuntimeError(f"{self.name}: call reset(env) first")
        return self._env

    def reset(self, env: FleetGymEnv) -> None:
        """Bind to ``env``."""
        self._env = env


class _Rule(PolicyBase):
    """A function ``rule(obs, info)`` as a policy."""

    def __init__(self, rule: Callable[[Any, dict[str, Any]], Any]) -> None:
        super().__init__()
        self.rule = rule
        self.name = getattr(rule, "__name__", "rule")

    def act(self, obs: dict[str, NDArray[Any]], info: dict[str, Any]) -> Any:
        return self.rule(obs, info)


def as_policy(policy: Any) -> Policy:
    """``policy`` itself, the policy a factory makes, or a function ``rule(obs, info)`` wrapped.

    Raises
    ------
    TypeError
        If ``policy`` is none of them.
    """
    if not isinstance(policy, type) and isinstance(policy, Policy):
        return policy
    if not isinstance(policy, type) and callable(policy):
        required = [
            p
            for p in inspect.signature(policy).parameters.values()
            if p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        if len(required) == 2:
            return _Rule(policy)
    made = policy() if callable(policy) else policy
    if not isinstance(made, Policy):
        raise TypeError(
            f"{policy!r} is not a policy: give an object with `act(obs, info)`, a function that "
            "makes one, or a function `rule(obs, info)` that returns an action"
        )
    return made


def valid_actions(info: dict[str, Any]) -> NDArray[np.int64]:
    """Indices of the valid actions in ``info["action_mask"]``."""
    return np.flatnonzero(info["action_mask"]).astype(np.int64)


@dataclass
class Episode:
    """Outcome of one episode.

    Attributes
    ----------
    cost
        Total weighted cost (minus the episode return).
    costs
        Total cost by component.
    steps
        Number of decisions.
    decision_seconds
        Wall-clock time of each `Policy.act` call.
    """

    seed: int
    cost: float
    costs: dict[str, float]
    steps: int
    decision_seconds: list[float] = field(default_factory=list)


def step_action(
    env: FleetGymEnv | EVShortestPathEnv, action: int | SetPlan
) -> tuple[dict[str, NDArray[Any]], SupportsFloat, bool, bool, dict[str, Any]]:
    """`env.step(action)`, or `env.step_plan(action)` for a whole plan."""
    if isinstance(action, SetPlan):
        if not isinstance(env, FleetGymEnv):
            raise TypeError("plans are submitted to routing environments")
        return env.step_plan(action)
    return env.step(action)


def run_episode(
    env: FleetGymEnv | EVShortestPathEnv,
    policy: Policy,
    *,
    seed: int,
    options: dict[str, Any] | None = None,
    max_steps: int = 1_000_000,
) -> Episode:
    """Play one episode of ``policy`` on ``env`` from ``env.reset(seed=seed, options=options)``.

    Raises
    ------
    RuntimeError
        If the episode does not end within ``max_steps``.
    """
    obs, info = env.reset(seed=seed, options=options)
    policy.reset(env)
    total = 0.0
    times: list[float] = []
    for step in range(max_steps):
        start = time.perf_counter()
        action = policy.act(obs, info)
        times.append(time.perf_counter() - start)
        obs, reward, terminated, truncated, info = step_action(env, action)
        total += float(reward)
        if terminated or truncated:
            return Episode(
                seed=seed,
                cost=-total,
                costs=dict(env.simulator.state.total_costs),
                steps=step + 1,
                decision_seconds=times,
            )
    raise RuntimeError(f"{policy.name}: the episode did not end within {max_steps} steps")
