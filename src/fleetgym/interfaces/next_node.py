"""The `next_node` action interface.

The agent picks the next node for the vehicle of the current epoch. Action ``i`` is node ``i``;
slots beyond the instance's nodes are padding and always masked. Choosing the depot returns to it
from a customer, ends the route of a vehicle waiting at the depot after a restock, or retires a
vehicle that has not left the depot (only allowed for fixed and limited fleets, or when nothing
else is feasible).

At a recourse epoch (``agent_decides``), the vehicle is at the failing customer ``i``: action 0
(the depot) means ``return_to_depot`` (restock and come back), and action ``i`` (stay) means
``outsource`` the rest. The mask allows only the rule's options.

With dynamic requests there is one more action, ``max_nodes``: **wait** until the next
event, or for the fixed time ``routing.wait``. Choosing the depot from a customer returns there to
reload (the route goes on, unless ``fleet.multi_trip: false``); choosing the depot at the depot ends
the vehicle's route.

**Your own routing decision** inherits from `NextNode`. Override `size` (how many
actions) and `stops` (what each means); masking, waiting and execution stay. Register it with
`register_routing_decision` and name it in the spec, ``routing: {decide: <name>}``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from fleetgym.errors import ConfigError, InfeasibleActionError
from fleetgym.interfaces.base import INTERFACE_CLASSES, ActionInterface
from fleetgym.plugins import PluginError, Registry
from fleetgym.sim.decisions import Decision, Dispatch, EndRoute, RecourseChoice, Wait
from fleetgym.sim.engine import Epoch, Simulator
from fleetgym.sim.info_state import DEPOT, InformationState
from fleetgym.spec.models import FrozenModel, NoParams, PluginEntry
from fleetgym.spec.registries import ROUTING_DECISIONS

__all__ = ["ROUTING_DECISION_CLASSES", "NextNode", "register_routing_decision"]


def _vehicle(epoch: Epoch) -> int:
    if epoch.vehicle is None:
        raise InfeasibleActionError("next_node needs a vehicle epoch, not a request epoch")
    return epoch.vehicle


class NextNode(ActionInterface):
    """``Discrete(max_nodes)`` (``+ 1`` with the wait action): the next node of the vehicle."""

    name = "next_node"

    def __init__(
        self,
        max_nodes: int,
        max_vehicles: int = 0,
        *,
        wait: bool = False,
        params: FrozenModel | None = None,
    ) -> None:
        super().__init__(max_nodes, max_vehicles, wait=wait)
        self.params: Any = params if params is not None else NoParams()
        self._meaning: tuple[Epoch, NDArray[np.int16]] | None = None

    # What a decision of your own changes.

    def size(self) -> int:
        """Number of actions, without the wait action: one per node slot (0 is the depot)."""
        return self.max_nodes

    def stops(self, action: int, info: InformationState, vehicle: int) -> tuple[int, ...] | None:
        """What ``action`` means for ``vehicle`` now: ``(action,)``, the next node.

        A decision of your own may return ``(node,)`` (go there; ``(0,)`` at the depot ends the
        day), ``(0, customer)`` (reload at the depot, then go there; the customer is reserved at
        once) or ``None`` (not offered now). FleetGym checks the feasibility of what you return.
        """
        return (action,)

    # What FleetGym does with them.

    @property
    def action_space(self) -> gym.spaces.Discrete:
        """``Discrete(size)``, or ``Discrete(size + 1)`` with the wait action."""
        return gym.spaces.Discrete(self.n_actions)

    @property
    def n_actions(self) -> int:
        """`size`, plus one with the wait action."""
        return self.size() + int(self.wait)

    @property
    def _is_own(self) -> bool:
        return type(self) is not NextNode

    def _stops(self, action: int, sim: Simulator, vehicle: int) -> tuple[int, ...] | None:
        stops = self.stops(action, sim.info, vehicle)
        if stops is None:
            return None
        if not isinstance(stops, tuple | list):
            raise PluginError(
                f"routing decision {self.name!r}: `stops` must return a tuple such as (node,), got "
                f"{stops!r} for action {action}"
            )
        stops = tuple(int(s) for s in stops)
        one = len(stops) == 1
        two = len(stops) == 2 and stops[0] == DEPOT and stops[1] != DEPOT
        if not (one or two) or not all(0 <= s < self.max_nodes for s in stops):
            raise PluginError(
                f"routing decision {self.name!r}: action {action} must mean (node,), "
                f"(0, customer) or None, got {stops}"
            )
        return stops

    def mask(self, sim: Simulator, epoch: Epoch) -> NDArray[np.bool_]:
        """The feasible actions, then the wait action if offered."""
        vehicle = _vehicle(epoch)
        direct = sim.mask(vehicle)
        out = np.zeros(self.n_actions, dtype=bool)
        if self._is_own:
            via = sim.via_depot_mask(vehicle)
            self._meaning = None
            for action, (node, through) in enumerate(self.action_nodes(sim, epoch).tolist()):
                if 0 <= node < direct.size:
                    out[action] = (via if through else direct)[node]
        else:
            out[: direct.size] = direct
        if self.wait:
            out[-1] = epoch.kind == "routing" and sim.can_wait(vehicle)
        if self._is_own and not out.any():
            raise PluginError(
                f"routing decision {self.name!r} leaves vehicle {vehicle} no action at node "
                f"{sim.state.vehicles[vehicle].node}; feasible next nodes: "
                f"{np.flatnonzero(direct).tolist()}"
            )
        return out

    def action_nodes(self, sim: Simulator, epoch: Epoch | None) -> NDArray[np.int16]:
        """Per action: the node it leads to (-1: none, as for waiting) and whether via the depot.

        Shape ``(n_actions, 2)``. Networks use it to score an action by its node, whatever the
        order of the actions is.
        """
        if epoch is not None and self._meaning is not None and self._meaning[0] is epoch:
            return self._meaning[1].copy()  # `mask` has just asked for every action
        out = np.zeros((self.n_actions, 2), dtype=np.int16)
        out[:, 0] = -1
        if epoch is not None and epoch.vehicle is not None:
            for action in range(self.size()):
                stops = self._stops(action, sim, epoch.vehicle)
                if stops is not None:
                    out[action] = (stops[-1], len(stops) == 2)
            self._meaning = (epoch, out.copy())
        return out

    def decode(self, action: Any, sim: Simulator, epoch: Epoch) -> Decision:
        """The `Dispatch`, `EndRoute`, `Wait` or `RecourseChoice` an action stands for."""
        choice = int(action)
        vehicle = _vehicle(epoch)
        if self.wait and choice == self.size():
            return Wait(vehicle)
        stops = self._stops(choice, sim, vehicle) if 0 <= choice < self.size() else None
        if stops is None:
            raise InfeasibleActionError(f"action {choice} is not offered now")
        node = stops[-1]
        if node >= sim.problem.instance.n_nodes:
            raise InfeasibleActionError(f"action {choice} is a padding slot, not a node")
        if epoch.kind == "recourse":
            if node in (DEPOT, epoch.node):
                return RecourseChoice(vehicle, sim.recourse_choice(vehicle, depot=node == DEPOT))
            raise InfeasibleActionError(
                f"at a recourse epoch the action is 0 or {epoch.node} (the failing customer)"
            )
        if stops == (DEPOT,) and sim.state.vehicles[vehicle].node == DEPOT:
            return EndRoute(vehicle)
        return Dispatch(vehicle, node, via_depot=len(stops) == 2)

    def repair(self, action: Any, mask: NDArray[np.bool_], sim: Simulator, epoch: Epoch) -> int:
        """The feasible node closest to the chosen node (or to the vehicle, for padding slots).

        Ties go to the lowest node index; waiting is chosen only when no node is feasible.
        """
        node = int(action)
        if 0 <= node < mask.size and mask[node]:
            return node
        if self._is_own:
            return int(np.flatnonzero(mask)[0])
        distances = sim.info.distances
        allowed = np.flatnonzero(mask)
        feasible = allowed[allowed < distances.shape[1]]  # the wait slot is not a node
        if feasible.size == 0:
            return int(allowed[0])
        origin = (
            node
            if 0 <= node < sim.problem.instance.n_nodes
            else sim.state.vehicles[_vehicle(epoch)].node
        )
        order = np.lexsort((feasible, distances[origin, feasible]))
        return int(feasible[order[0]])

    def explain(self, action: Any, mask: NDArray[np.bool_], sim: Simulator, epoch: Epoch) -> str:
        """Padding slot, recourse epoch, why the vehicle cannot end, or the violated constraint."""
        node = int(action)
        n = sim.problem.instance.n_nodes
        if self.wait and node == self.size():
            return sim.why_cannot_wait(_vehicle(epoch))
        if self._is_own:
            return super().explain(action, mask, sim, epoch)
        if node >= n:
            return f"action {node} is a padding slot (the instance has {n} nodes)"
        if epoch.kind == "recourse":
            return (
                f"at a recourse epoch the valid actions are {np.flatnonzero(mask).tolist()}"
                " (0: return to the depot; the failing customer: outsource)"
            )
        vehicle = _vehicle(epoch)
        if node == DEPOT and sim.state.vehicles[vehicle].node == DEPOT:
            return sim.why_cannot_end(vehicle)
        return sim._explain(vehicle, node)  # pyright: ignore[reportPrivateUsage]


INTERFACE_CLASSES.register("next_node", NextNode)

#: Decisions of the users' own, named in ``decisions.routing.decide``.
ROUTING_DECISION_CLASSES: Registry[type[NextNode]] = Registry("routing decision class")


def register_routing_decision(
    name: str, *, params: type[FrozenModel] = NoParams, description: str = ""
) -> Callable[[type[NextNode]], type[NextNode]]:
    """Register a routing decision of your own: ``routing: {decide: <name>}``.

    Examples
    --------
    >>> @register_routing_decision("direct_or_via_depot")  # doctest: +SKIP
    ... class DirectOrViaDepot(NextNode): ...
    """

    def decorator(cls: type[NextNode]) -> type[NextNode]:
        if name in ROUTING_DECISIONS:
            raise ConfigError(f"routing decision {name!r} is already registered")
        ROUTING_DECISIONS.register(name, PluginEntry(params, description=description))
        ROUTING_DECISION_CLASSES.register(name, cls)
        cls.name = name
        return cls

    return decorator
