"""Plan generators: candidate plans for `plan_choice` (ADR 0028, 0029, 0032).

At a request epoch with ``routing.decide: plan_choice``, the generator named in
``routing.generator`` proposes up to K fleet plans that include the request; the agent picks one
(action ``i`` for candidate ``i - 1``) or keeps the current plans and rejects the request (action
0). Each candidate is checked like a submitted plan (`PlannedRoutingSimulator.check_plan`); a
generator that proposes an invalid one raises `PluginError`.

Custom generators subclass `PlanGenerator` and register with `register_plan_generator`. They see
what the decision maker knows; `check_non_anticipativity` compares the observation, which holds
the candidates, between an episode and its forks.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from fleetgym.errors import ConfigError
from fleetgym.plugins import Registry
from fleetgym.sim.routing_rules import Anchor, RouteRules, plan_feasible
from fleetgym.spec.models import FrozenModel, NoParams, PlanGeneratorRef, PluginEntry
from fleetgym.spec.registries import PLAN_GENERATORS

if TYPE_CHECKING:
    from fleetgym.sim.info_state import InformationState

__all__ = [
    "PLAN_GENERATOR_CLASSES",
    "CheapestInsertions",
    "PlanGenerator",
    "Routes",
    "make_plan_generator",
    "register_plan_generator",
]

#: A fleet plan: per vehicle, its stops after its committed part.
Routes = tuple[tuple[int, ...], ...]


class PlanGenerator(ABC):
    """Proposes candidate fleet plans that include a released request.

    Parameters
    ----------
    params
        The generator's parameters from ``routing.generator``.
    """

    name: str

    def __init__(self, params: FrozenModel) -> None:
        self.params: Any = params

    @abstractmethod
    def propose(
        self,
        info: InformationState,
        rules: RouteRules,
        anchors: Sequence[Anchor],
        plans: Sequence[Sequence[int]],
        node: int,
        vehicles: Sequence[int],
        k: int,
        rng: np.random.Generator,
    ) -> list[Routes]:
        """Up to ``k`` fleet plans with ``node``, best first.

        ``plans`` are the current tentative plans (every accepted request must stay in each
        candidate), ``vehicles`` those that may take stops, ``rng`` a stream for randomized
        generators (identical in an episode and its forks at the same epoch).
        """


#: Implementations of the generators named in ``routing.generator``.
PLAN_GENERATOR_CLASSES: Registry[type[PlanGenerator]] = Registry("plan generator implementation")


def register_plan_generator(
    name: str, *, params: type[FrozenModel] = NoParams, description: str = ""
) -> Callable[[type[PlanGenerator]], type[PlanGenerator]]:
    """Register a custom plan generator: its spec parameter model and its class.

    Examples
    --------
    >>> @register_plan_generator("my_append")  # doctest: +SKIP
    ... class Append(PlanGenerator):
    ...     def propose(self, info, rules, anchors, plans, node, vehicles, k, rng):
    ...         out = []
    ...         for v in vehicles[:k]:
    ...             routes = [list(p) for p in plans]
    ...             routes[v].append(node)
    ...             if plan_feasible(rules, anchors[v], routes[v]):
    ...                 out.append(tuple(tuple(r) for r in routes))
    ...         return out
    """

    def decorator(cls: type[PlanGenerator]) -> type[PlanGenerator]:
        if name in PLAN_GENERATORS:
            raise ConfigError(f"plan generator {name!r} is already registered")
        PLAN_GENERATORS.register(name, PluginEntry(params, description=description))
        PLAN_GENERATOR_CLASSES.register(name, cls)
        return cls

    return decorator


def make_plan_generator(ref: PlanGeneratorRef) -> PlanGenerator:
    """The generator named by ``routing.generator``, built with its parameters."""
    generator = PLAN_GENERATOR_CLASSES.get(ref.name)(ref.params)
    generator.name = ref.name
    return generator


@PLAN_GENERATOR_CLASSES.register("cheapest_insertions")
class CheapestInsertions(PlanGenerator):
    """The ``k`` cheapest feasible insertions of the request into the current plans.

    Ranked by added distance, ties by vehicle then position; the other vehicles' plans stay as
    they are.
    """

    def propose(
        self,
        info: InformationState,
        rules: RouteRules,
        anchors: Sequence[Anchor],
        plans: Sequence[Sequence[int]],
        node: int,
        vehicles: Sequence[int],
        k: int,
        rng: np.random.Generator,
    ) -> list[Routes]:
        """Every feasible insertion, cheapest first, at most ``k``."""
        d = rules.distances
        options: list[tuple[float, int, int]] = []
        for v in vehicles:
            plan = list(plans[v])
            stops = [anchors[v].node, *plan, 0]
            for pos in range(len(plan) + 1):
                if plan_feasible(rules, anchors[v], [*plan[:pos], node, *plan[pos:]]):
                    prev, nxt = stops[pos], stops[pos + 1]
                    cost = float(d[prev, node] + d[node, nxt] - d[prev, nxt])
                    options.append((cost, v, pos))
        options.sort()
        out: list[Routes] = []
        for _, v, pos in options[:k]:
            routes = [tuple(p) for p in plans]
            routes[v] = (*plans[v][:pos], node, *plans[v][pos:])
            out.append(tuple(routes))
        return out
