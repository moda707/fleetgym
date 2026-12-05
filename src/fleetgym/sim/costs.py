"""Custom cost components (ADR 0032).

Built-in components (``distance``, ``lateness``, ...) are charged by the simulator itself and
recomputed by the validator. A custom component subclasses `CostComponent` and registers with
`register_cost_component`; when the objective names it, the simulator calls it once per new
event-log row (``cost`` rows excluded) and charges what it returns. The validator recomputes it
with the registered ``validator`` function, or, without one, takes the logged amount and reports
the component as unvalidated.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar

from fleetgym.errors import ConfigError
from fleetgym.plugins import Registry
from fleetgym.spec.models import FrozenModel, NoParams, PluginEntry
from fleetgym.spec.registries import COST_COMPONENTS

if TYPE_CHECKING:
    from fleetgym.data import Instance
    from fleetgym.sim.info_state import InformationState

__all__ = ["COST_CLASSES", "CostComponent", "make_cost_components", "register_cost_component"]


class CostComponent(ABC):
    """A cost charged from realized events.

    Parameters
    ----------
    params
        The component's parameters (the model given at registration, with its defaults).
    """

    name: ClassVar[str]

    def __init__(self, params: FrozenModel) -> None:
        self.params: Any = params

    @abstractmethod
    def cost(self, row: Mapping[str, Any], info: InformationState) -> float:
        """The cost realized by one event-log row (``info`` is the state after the row)."""


#: Implementations of custom cost components.
COST_CLASSES: Registry[type[CostComponent]] = Registry("cost component implementation")


def register_cost_component(
    name: str,
    *,
    params: type[FrozenModel] = NoParams,
    description: str = "",
    validator: Callable[[Sequence[Mapping[str, Any]], Instance], float] | None = None,
) -> Callable[[type[CostComponent]], type[CostComponent]]:
    """Register a custom cost component.

    Parameters
    ----------
    validator
        Recomputes the episode's total from the event-log rows and the instance, independently of
        the component's class (it must not use the simulator). Without it, report cards mark the
        component as unvalidated.

    Examples
    --------
    >>> @register_cost_component("my_stops")  # doctest: +SKIP
    ... class Stops(CostComponent):
    ...     def cost(self, row, info):
    ...         return 1.0 if row["kind"] == "service_start" else 0.0
    """

    def decorator(cls: type[CostComponent]) -> type[CostComponent]:
        if name in COST_COMPONENTS:
            raise ConfigError(f"cost component {name!r} is already registered")
        entry = PluginEntry(params, description=description, custom=True, validator=validator)
        COST_COMPONENTS.register(name, entry)
        COST_CLASSES.register(name, cls)
        cls.name = name
        return cls

    return decorator


def make_cost_components(names: Sequence[str]) -> list[tuple[str, CostComponent]]:
    """The custom components among ``names`` with their names, built with parameter defaults.

    The registered name is returned with each component: one class may be registered under
    several names.
    """
    out: list[tuple[str, CostComponent]] = []
    for name in names:
        if name in COST_CLASSES:
            try:
                params = COST_COMPONENTS.get(name).params()
            except ValueError as exc:
                raise ConfigError(
                    f"objective: cost component {name!r} needs parameters, which specs cannot give"
                ) from exc
            out.append((name, COST_CLASSES.get(name)(params)))
    return out
