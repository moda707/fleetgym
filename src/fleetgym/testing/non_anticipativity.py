"""Check that what the agent sees never depends on unrevealed data (design §22).

At every decision epoch of an episode, `check_non_anticipativity` forks the environment
(`FleetGymEnv.fork`), which keeps the state and every revealed value but redraws everything still
hidden. The observation, the action mask and the agent-facing ``info`` fields must be identical in
the original and in each fork; if they are not, some unrevealed value leaked into them. With
planned routing, the routing rule's insertion of the request being decided must be identical too,
and with a request rule its decisions on the pending requests (a rule that reads hidden values is
caught even when the mask does not show it).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from fleetgym.baselines.protocol import Policy, step_action
from fleetgym.envs.env import FleetGymEnv
from fleetgym.errors import FleetGymError
from fleetgym.sim.planned import PlannedRoutingSimulator
from fleetgym.testing.random_play import random_valid_action

__all__ = ["AnticipationError", "check_non_anticipativity", "check_policy_non_anticipative"]

_INFO_KEYS = ("vehicle", "epoch_kind", "time", "action_mask")


class AnticipationError(FleetGymError):
    """An observation, mask or info field depends on information not yet revealed."""


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    x, y = np.asarray(a), np.asarray(b)
    if x.dtype.kind == "f" and y.dtype.kind == "f":
        return bool(np.array_equal(x, y, equal_nan=True))
    return bool(np.array_equal(x, y))


def check_non_anticipativity(
    env: FleetGymEnv, *, seed: int = 0, n_forks: int = 3, max_steps: int = 10_000
) -> int:
    """Play a random masked episode and compare it with forks at every epoch.

    Returns
    -------
    int
        The number of epochs checked.

    Raises
    ------
    AnticipationError
        At the first epoch where a fork sees something different.
    """
    rng = np.random.default_rng(seed)
    obs, info = env.reset(seed=seed)
    for step in range(max_steps):
        for k in range(n_forks):
            fork = env.fork(seed=1_000_003 * (step + 1) + k)
            fork_obs = fork._observation()  # pyright: ignore[reportPrivateUsage]
            fork_info = fork._info({})  # pyright: ignore[reportPrivateUsage]
            if not _same(obs, fork_obs):
                raise AnticipationError(f"the observation at epoch {step} depends on hidden data")
            for key in _INFO_KEYS:
                if not _same(info[key], fork_info[key]):
                    raise AnticipationError(f"info[{key!r}] at epoch {step} depends on hidden data")
            if _insertion(env) != _insertion(fork):
                raise AnticipationError(
                    f"the routing rule's insertion at epoch {step} depends on hidden data"
                )
            if _request_rule_decisions(env) != _request_rule_decisions(fork):
                raise AnticipationError(
                    f"the request rule's decisions at epoch {step} depend on hidden data"
                )
        action = random_valid_action(env, rng)
        obs, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            return step + 1
    raise RuntimeError(f"episode did not end within {max_steps} steps")


def _insertion(env: FleetGymEnv) -> object:
    """The routing rule's insertion of the request decided now (planned routing only)."""
    epoch = env._epoch  # pyright: ignore[reportPrivateUsage]
    sim = env.simulator
    if not isinstance(sim, PlannedRoutingSimulator) or epoch is None or epoch.node is None:
        return None
    if sim.routing_rule is None:  # plan choice: the candidates are in the observation
        return None
    if epoch.kind != "requests":
        return None
    return sim.insertion(epoch.node)


def _request_rule_decisions(env: FleetGymEnv) -> object:
    """The request rule's decision on every pending request (with a request rule only)."""
    sim = env.simulator
    rule = sim.request_rule
    if rule is None:
        return None
    pending = np.flatnonzero(sim.state.pending_mask())
    return tuple(bool(rule.accept(sim.info, int(n))) for n in pending)


def check_policy_non_anticipative(
    env: FleetGymEnv,
    make_policy: Callable[[], Policy],
    *,
    seed: int = 0,
    n_forks: int = 2,
    max_steps: int = 10_000,
) -> int:
    """Check that a policy's decisions depend only on revealed information.

    At every epoch of an episode played by ``make_policy()``, a fresh policy bound to each fork
    (`FleetGymEnv.fork`, which redraws everything hidden) must choose the same action. The fresh
    policy starts in the middle of the episode, so this works for policies without memory only: one
    that plans once and then follows its plan over several decisions cannot pass.

    Returns
    -------
    int
        The number of epochs checked.

    Raises
    ------
    AnticipationError
        At the first epoch where a fork's decision differs.
    """
    policy = make_policy()
    obs, info = env.reset(seed=seed)
    policy.reset(env)
    for step in range(max_steps):
        snapshot = env.get_state()
        action = policy.act(obs, info)
        env.set_state(snapshot)
        for k in range(n_forks):
            fork = env.fork(seed=7_919 * (step + 1) + k)
            twin = make_policy()
            twin.reset(fork)
            fork_action = twin.act(fork._observation(), fork._info({}))  # pyright: ignore[reportPrivateUsage]
            if fork_action != action:
                raise AnticipationError(
                    f"{policy.name} chose {action} but {fork_action} on a fork at epoch {step}"
                )
        policy.reset(env)
        obs, _, terminated, truncated, info = step_action(env, action)
        if terminated or truncated:
            return step + 1
    raise RuntimeError(f"episode did not end within {max_steps} steps")
