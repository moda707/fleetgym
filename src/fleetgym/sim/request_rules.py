"""Request rules: who decides on released requests when the agent does not (ADR 0028, 0032).

A rule named in ``decisions.requests.by: {rule: <name>, **params}`` decides on each request
when it is released. With ``decide: accept_reject`` and agent routing (``next_node``), an
accepted request becomes pending (the agent may serve it), a rejected one is closed and costs one
``rejected``. Custom rules subclass `RequestRule` and register with `register_request_rule`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from fleetgym.errors import ConfigError
from fleetgym.plugins import Registry
from fleetgym.spec.models import FrozenModel, NoParams, PluginEntry, RequestRuleRef
from fleetgym.spec.registries import REQUEST_RULES

if TYPE_CHECKING:
    from fleetgym.sim.info_state import InformationState

__all__ = ["REQUEST_RULE_CLASSES", "RequestRule", "make_request_rule", "register_request_rule"]


class RequestRule(ABC):
    """Decides on a released request from what the decision maker knows.

    `check_non_anticipativity` evaluates the rule on the pending requests of the episode and of
    its forks, so a rule that reaches hidden values is caught.

    Parameters
    ----------
    params
        The rule's parameters from the spec.
    """

    name: str

    def __init__(self, params: FrozenModel) -> None:
        self.params: Any = params

    @abstractmethod
    def accept(self, info: InformationState, node: int) -> bool:
        """Whether to accept request ``node`` (released now)."""


#: Implementations of the rules named in ``decisions.requests.by``.
REQUEST_RULE_CLASSES: Registry[type[RequestRule]] = Registry("request rule implementation")


def register_request_rule(
    name: str, *, params: type[FrozenModel] = NoParams, description: str = ""
) -> Callable[[type[RequestRule]], type[RequestRule]]:
    """Register a custom request rule: its spec parameter model and its class.

    Examples
    --------
    >>> class NearParams(FrozenModel):
    ...     radius: float
    >>> @register_request_rule("my_near_depot", params=NearParams)  # doctest: +SKIP
    ... class NearDepot(RequestRule):
    ...     def accept(self, info, node):
    ...         return info.distances[0, node] <= self.params.radius
    """

    def decorator(cls: type[RequestRule]) -> type[RequestRule]:
        if name in REQUEST_RULES:
            raise ConfigError(f"request rule {name!r} is already registered")
        REQUEST_RULES.register(name, PluginEntry(params, description=description))
        REQUEST_RULE_CLASSES.register(name, cls)
        return cls

    return decorator


def make_request_rule(ref: RequestRuleRef) -> RequestRule:
    """The rule named by ``decisions.requests.by``, built with its parameters."""
    rule = REQUEST_RULE_CLASSES.get(ref.name)(ref.params)
    rule.name = ref.name
    return rule
