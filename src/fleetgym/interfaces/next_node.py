"""The `next_node` action interface.

The agent picks the next node for the vehicle of the current epoch. Action ``i`` is node ``i``;
slots beyond the instance's nodes are padding and always masked. Choosing the depot returns to it
from a customer, ends the route of a vehicle waiting at the depot after a restock, or retires a
vehicle that has not left the depot (only allowed for fixed and limited fleets, or when nothing
else is feasible).

At a recourse epoch (``agent_decides``), the vehicle is at the failing customer ``i``: action 0
(the depot) means ``return_to_depot`` (restock and come back), and action ``i`` (stay) means
``outsource`` the rest. The mask allows only the rule's options.

With dynamic requests (ADR 0015) there is one more action, ``max_nodes``: **wait** until the next
event, or for the fixed time ``routing.wait``. Choosing the depot from a customer returns there to
reload (the route goes on, unless ``fleet.multi_trip: false``); choosing the depot at the depot ends
the vehicle's route.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from fleetgym.errors import InfeasibleActionError
from fleetgym.interfaces.base import INTERFACE_CLASSES, ActionInterface
from fleetgym.sim.decisions import Decision, Dispatch, EndRoute, RecourseChoice, Wait
from fleetgym.sim.engine import Epoch, Simulator
from fleetgym.sim.info_state import DEPOT

__all__ = ["NextNode"]


def _vehicle(epoch: Epoch) -> int:
    if epoch.vehicle is None:
        raise InfeasibleActionError("next_node needs a vehicle epoch, not a request epoch")
    return epoch.vehicle


@INTERFACE_CLASSES.register("next_node")
class NextNode(ActionInterface):
    """``Discrete(max_nodes)`` (``+ 1`` with the wait action): the next node of the vehicle."""

    name = "next_node"

    @property
    def action_space(self) -> gym.spaces.Discrete:
        """``Discrete(max_nodes)``, or ``Discrete(max_nodes + 1)`` with the wait action."""
        return gym.spaces.Discrete(self.n_actions)

    @property
    def n_actions(self) -> int:
        """``max_nodes``, plus one with the wait action."""
        return self.max_nodes + int(self.wait)

    def mask(self, sim: Simulator, epoch: Epoch) -> NDArray[np.bool_]:
        """The simulator's node mask, padded to ``max_nodes``, then the wait action if offered."""
        vehicle = _vehicle(epoch)
        node_mask = sim.mask(vehicle)
        out = np.zeros(self.n_actions, dtype=bool)
        out[: node_mask.size] = node_mask
        if self.wait:
            out[self.max_nodes] = epoch.kind == "routing" and sim.can_wait(vehicle)
        return out

    def decode(self, action: Any, sim: Simulator, epoch: Epoch) -> Decision:
        """Node index to `Dispatch`, or `EndRoute` for the depot when the vehicle has not left."""
        node = int(action)
        if self.wait and node == self.max_nodes:
            return Wait(_vehicle(epoch))
        if not 0 <= node < sim.problem.instance.n_nodes:
            raise InfeasibleActionError(f"action {node} is a padding slot, not a node")
        vehicle = _vehicle(epoch)
        v = sim.state.vehicles[vehicle]
        if epoch.kind == "recourse":
            if node in (DEPOT, epoch.node):
                return RecourseChoice(vehicle, sim.recourse_choice(vehicle, depot=node == DEPOT))
            raise InfeasibleActionError(
                f"at a recourse epoch the action is 0 or {epoch.node} (the failing customer)"
            )
        if node == DEPOT and v.node == DEPOT:
            return EndRoute(vehicle)
        return Dispatch(vehicle, node)

    def repair(self, action: Any, mask: NDArray[np.bool_], sim: Simulator, epoch: Epoch) -> int:
        """The feasible node closest to the chosen node (or to the vehicle, for padding slots).

        Ties go to the lowest node index; waiting is chosen only when no node is feasible.
        """
        node = int(action)
        if 0 <= node < mask.size and mask[node]:
            return node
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
        if self.wait and node == self.max_nodes:
            return sim.why_cannot_wait(_vehicle(epoch))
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
