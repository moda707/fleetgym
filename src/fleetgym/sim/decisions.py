"""Interface-agnostic primitive decisions.

Action interfaces translate Gymnasium actions into these primitives; the simulator understands only
primitives, so it never depends on an interface. ``Accept``, ``Reject``, ``OutsourceRequest`` and
``Assign`` decide on a request at a request epoch (planned routing, ADR 0014).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

__all__ = [
    "Accept",
    "Assign",
    "Decision",
    "Dispatch",
    "DispatchRequests",
    "EndRoute",
    "LayerChoice",
    "OutsourceRequest",
    "RecourseChoice",
    "Reject",
    "SetPlan",
    "Wait",
]


@dataclass(frozen=True)
class Dispatch:
    """Send ``vehicle`` to ``node`` (the depot ends its route on arrival).

    ``via_depot``: it reloads at the depot on the way. ``node`` is reserved for it at once.
    """

    vehicle: int
    node: int
    via_depot: bool = False


@dataclass(frozen=True)
class EndRoute:
    """End ``vehicle``'s day at the depot.

    A vehicle that never left is retired (it stays unused); a vehicle at the depot after a
    preventive restock ends its route there.
    """

    vehicle: int


@dataclass(frozen=True)
class RecourseChoice:
    """Resolve the failure of ``vehicle`` at a recourse epoch.

    Capacity failures: ``return_to_depot`` or ``outsource``. Time-window failures: ``skip``,
    ``serve_late`` or ``outsource``.
    """

    vehicle: int
    action: Literal["return_to_depot", "outsource", "split", "skip", "serve_late"]


@dataclass(frozen=True)
class Accept:
    """Accept request ``node``; the routing rule inserts it into the best vehicle's plan."""

    node: int


@dataclass(frozen=True)
class Assign:
    """Accept request ``node`` and insert it into ``vehicle``'s plan."""

    node: int
    vehicle: int


@dataclass(frozen=True)
class Reject:
    """Reject request ``node`` (cost component ``rejected``)."""

    node: int


@dataclass(frozen=True)
class OutsourceRequest:
    """Hand request ``node`` to a third party (cost component ``outsourcing``)."""

    node: int


@dataclass(frozen=True)
class Wait:
    """``vehicle`` waits where it is until the next event (or its latest safe departure)."""

    vehicle: int


@dataclass(frozen=True)
class LayerChoice:
    """Option ``action`` of decision layer ``layer``, for ``vehicle``."""

    layer: str
    vehicle: int
    action: int


@dataclass(frozen=True)
class DispatchRequests:
    """Dispatch ``nodes`` now; the builder routes them on new vehicles (``dispatch``)."""

    nodes: tuple[int, ...]


@dataclass(frozen=True)
class SetPlan:
    """Replace every vehicle's tentative plan (ADR 0029).

    ``routes[v]`` is vehicle ``v``'s stops after its committed part, in order. At a request epoch
    the request under decision is accepted if it appears in ``routes`` and rejected otherwise.
    """

    routes: tuple[tuple[int, ...], ...]


Decision = (
    Dispatch
    | EndRoute
    | RecourseChoice
    | Wait
    | Accept
    | Assign
    | Reject
    | OutsourceRequest
    | SetPlan
    | DispatchRequests
    | LayerChoice
)
