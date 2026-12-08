"""Run a policy on a fixed scenario set, validating every episode (design §23)."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fleetgym.baselines.protocol import Episode, Policy, as_policy, run_episode
from fleetgym.data.instance import Instance
from fleetgym.data.instance_set import InstanceSet, read_instance_set
from fleetgym.envs.env import FleetGymEnv
from fleetgym.envs.ev_env import EVShortestPathEnv
from fleetgym.envs.factory import make_any
from fleetgym.errors import ValidationFailure
from fleetgym.eval.metrics import Summary, summarize
from fleetgym.spec import ProblemSpec
from fleetgym.spec.registries import COST_COMPONENTS
from fleetgym.testing.validator import validate

__all__ = ["Evaluation", "evaluate"]


@dataclass
class Evaluation:
    """Episodes and summary of one policy on one scenario set."""

    env_id: str
    spec_hash: str
    policy: str
    anticipative: bool
    seeds: list[int]
    episodes: list[Episode] = field(default_factory=list)
    unvalidated_costs: list[str] = field(default_factory=list)

    @property
    def summary(self) -> Summary:
        """Summary metrics."""
        return summarize(self.episodes)

    @property
    def costs(self) -> list[float]:
        """Episode costs, in seed order."""
        return [e.cost for e in self.episodes]


def evaluate(
    env: str | Path | ProblemSpec | Mapping[str, Any] | FleetGymEnv | EVShortestPathEnv,
    policy: Policy | Callable[[], Policy] | Callable[[Any, dict[str, Any]], Any],
    seeds: Sequence[int],
    *,
    instances: InstanceSet | Sequence[Instance] | str | Path | None = None,
    validate_episodes: bool = True,
    **env_kwargs: Any,
) -> Evaluation:
    """Play ``policy`` on every seed of ``seeds``, or on every seed of every instance.

    Parameters
    ----------
    env
        Environment, ID, YAML path, spec or spec dict.
    policy
        A policy, a factory called once, or a function ``rule(obs, info)`` that returns an action.
    seeds
        Episode seeds: the random values of the day.
    instances
        Test instances (a list, an instance set or its folder): each is played once per seed, in
        order, so ``costs`` has ``len(instances) * len(seeds)`` entries.
    validate_episodes
        Re-check each episode with the independent validator (raises `ValidationFailure`).
    """
    tests: list[Instance | None] = [None]
    if instances is not None:
        read = read_instance_set(instances) if isinstance(instances, str | Path) else instances
        tests = list(read)
        if not isinstance(env, FleetGymEnv | EVShortestPathEnv):
            env_kwargs["instances"] = read
    environment = (
        env if isinstance(env, FleetGymEnv | EVShortestPathEnv) else make_any(env, **env_kwargs)
    )
    chosen = as_policy(policy)
    spec = environment.problem_spec
    result = Evaluation(
        env_id=spec.id or "",
        spec_hash=spec.content_hash(),
        policy=chosen.name,
        anticipative=chosen.anticipative,
        seeds=list(seeds),
        unvalidated_costs=[
            c
            for c in spec.objective.components()
            if COST_COMPONENTS.get(c).custom and COST_COMPONENTS.get(c).validator is None
        ],
    )
    for instance, seed in itertools.product(tests, seeds):
        options = None if instance is None else {"instance": instance}
        episode = run_episode(environment, chosen, seed=seed, options=options)
        if validate_episodes:
            report = validate(
                environment.event_log,
                spec,
                environment.base_instance,
                scenario=environment.scenario,
            )
            if not report.ok:
                where = f"{environment.base_instance.name}, seed {seed}"
                raise ValidationFailure(
                    f"{chosen.name} on {where}: invalid episode: {report.violations[:3]}"
                )
        result.episodes.append(episode)
    return result
