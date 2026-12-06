"""Custom decision layers: decisions of another kind, combined with the routing (ADR 0043).

FleetGym's own decisions are routing decisions. Some problems add a selection that the routing
depends on: which parcels a vehicle loads, which customers are outsourced. Such a decision is a
**layer**, written by the user and listed in ``decisions.layers``. A layer with ``when:
vehicle_free`` is asked just before each routing decision of a vehicle, one with ``when:
start_of_day`` once, before any vehicle moves. While the layer is `DecisionLayer.due`, its decision
maker (the agent, or a `LayerRule`) picks one of its options at a time; then the routing goes on,
limited by `DecisionLayer.restrict`.

Layers and rules see the information state only.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from fleetgym.errors import ConfigError
from fleetgym.plugins import Registry
from fleetgym.spec.binding import BoundProblem
from fleetgym.spec.models import FrozenModel, LayerParams, NoParams, PluginEntry
from fleetgym.spec.registries import DECISION_LAYERS, LAYER_RULES

if TYPE_CHECKING:
    from fleetgym.sim.decisions import OutsourceRequest, Reject
    from fleetgym.sim.info_state import InformationState

__all__ = [
    "DECISION_LAYER_CLASSES",
    "LAYER_RULE_CLASSES",
    "DecisionLayer",
    "LayerRule",
    "make_layers",
    "register_decision_layer",
    "register_layer_rule",
]


class DecisionLayer(ABC):
    """Base class of decision layers.

    ``state`` is what `init_state` returned: plain data (dicts, lists, arrays), changed in place by
    `apply`. Clones, forks and saved states copy it. ``vehicle`` is the vehicle about to decide, or
    ``None`` with ``when: start_of_day``.

    Parameters
    ----------
    problem
        The bound problem (``problem.instance``, ``problem.value(...)``).
    params
        The layer's validated parameters from the spec, with ``by`` and ``when``.
    """

    name: ClassVar[str]

    def __init__(self, problem: BoundProblem, params: LayerParams) -> None:
        self.problem = problem
        self.params: Any = params

    def init_state(self, info: InformationState) -> Any:
        """The layer's state at the start of the episode."""
        return {}

    @abstractmethod
    def due(self, state: Any, info: InformationState, vehicle: int | None) -> bool:
        """Whether there is something to decide now. Asked again after every decision."""

    @abstractmethod
    def options(self, state: Any, info: InformationState, vehicle: int | None) -> NDArray[np.bool_]:
        """The valid actions: one entry per node. Entry 0 is the depot, free to mean "done"."""

    @abstractmethod
    def apply(
        self, state: Any, info: InformationState, vehicle: int | None, action: int
    ) -> Iterable[Reject | OutsourceRequest] | None:
        """Record ``action`` in ``state``.

        May return `Reject` or `OutsourceRequest` decisions on pending requests: FleetGym closes
        those requests and charges ``rejected`` or ``outsourcing``.
        """

    def restrict(
        self, state: Any, info: InformationState, vehicle: int, nodes: NDArray[np.bool_]
    ) -> NDArray[np.bool_]:
        """The routing actions that remain for ``vehicle`` (default: all).

        ``nodes`` has one entry per node: the customers it can feasibly visit, and entry 0 for the
        depot (go back, or end the day there). Entries can only be removed.
        """
        return nodes

    def allow_wait(self, state: Any, info: InformationState, vehicle: int) -> bool:
        """Whether ``vehicle`` may wait now (default: yes); see `Constraint.allow_wait`."""
        return True

    def observe(
        self, state: Any, info: InformationState, vehicle: int | None
    ) -> NDArray[np.floating[Any]] | None:
        """One number per node for the agent, in ``obs["layers"]`` (default: zeros)."""
        return None


class LayerRule(ABC):
    """Decides a layer in place of the agent: ``by: {rule: <name>, **params}``.

    Parameters
    ----------
    params
        The rule's parameters from the spec.
    """

    name: str

    def __init__(self, params: FrozenModel) -> None:
        self.params: Any = params

    @abstractmethod
    def choose(
        self,
        state: Any,
        info: InformationState,
        vehicle: int | None,
        options: NDArray[np.bool_],
    ) -> int:
        """One of the valid ``options`` of the layer whose state is ``state``."""


DECISION_LAYER_CLASSES: Registry[type[DecisionLayer]] = Registry("decision layer implementation")
LAYER_RULE_CLASSES: Registry[type[LayerRule]] = Registry("layer rule implementation")

#: Names that mean another kind of decision epoch.
_RESERVED = ("routing", "requests", "recourse")


def register_decision_layer(
    name: str, *, params: type[LayerParams] = LayerParams, description: str = ""
) -> Callable[[type[DecisionLayer]], type[DecisionLayer]]:
    """Register a decision layer, used in YAML as ``decisions.layers.<name>``.

    ``params`` subclasses `LayerParams` to add parameters to ``by`` and ``when``. ``name`` is also
    the kind of the layer's decision epochs (``info["epoch_kind"]``).

    Examples
    --------
    >>> @register_decision_layer("loading")  # doctest: +SKIP
    ... class Loading(DecisionLayer): ...
    """
    if name in _RESERVED:
        raise ConfigError(f"a decision layer cannot be called {name!r}")
    if not issubclass(params, LayerParams):
        raise ConfigError(f"the parameters of layer {name!r} must subclass LayerParams")

    def decorator(cls: type[DecisionLayer]) -> type[DecisionLayer]:
        if name in DECISION_LAYERS:
            raise ConfigError(f"decision layer {name!r} is already registered")
        DECISION_LAYERS.register(name, PluginEntry(params, description=description))
        DECISION_LAYER_CLASSES.register(name, cls)
        cls.name = name
        return cls

    return decorator


def register_layer_rule(
    name: str, *, params: type[FrozenModel] = NoParams, description: str = ""
) -> Callable[[type[LayerRule]], type[LayerRule]]:
    """Register a rule that can decide a layer: ``by: {rule: <name>}``."""

    def decorator(cls: type[LayerRule]) -> type[LayerRule]:
        if name in LAYER_RULES:
            raise ConfigError(f"layer rule {name!r} is already registered")
        LAYER_RULES.register(name, PluginEntry(params, description=description))
        LAYER_RULE_CLASSES.register(name, cls)
        return cls

    return decorator


def make_layers(problem: BoundProblem) -> tuple[list[DecisionLayer], dict[str, LayerRule]]:
    """The spec's layers in order, and the rule of each layer the agent does not decide."""
    layers: list[DecisionLayer] = []
    rules: dict[str, LayerRule] = {}
    for name, params in problem.spec.decisions.layers.items.items():
        assert isinstance(params, LayerParams)
        layers.append(DECISION_LAYER_CLASSES.get(name)(problem, params))
        if params.by != "agent":
            rule = LAYER_RULE_CLASSES.get(params.by.name)(params.by.params)
            rule.name = params.by.name
            rules[name] = rule
    return layers, rules
