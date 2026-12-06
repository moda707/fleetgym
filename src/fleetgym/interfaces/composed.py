"""Request decisions and `next_node` routing by the same agent (ADR 0028, M18b).

One ``Discrete(n)`` action space serves both epoch kinds; ``n`` is the larger part's size and
the mask disables the rest. At a **request** epoch (``obs["epoch_kind"]`` says which):

* ``accept_reject+next_node``: ``0`` rejects the request, ``1`` accepts it (any vehicle may then
  serve it), ``2`` (outsource) is always masked;
* ``assign+next_node``: action ``v`` assigns it to vehicle ``v`` (only ``v`` may serve it; masked
  for vehicles that ended their day), action ``max_vehicles`` rejects it.

Accept and assign are always allowed: with agent routing there is no plan to test an insertion
against; an accepted request that is never served costs ``unserved``. At a **routing** or
**recourse** epoch the actions are those of `NextNode` (with the wait action).
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from fleetgym.errors import InfeasibleActionError
from fleetgym.interfaces.accept_reject import ACCEPT, REJECT
from fleetgym.interfaces.base import ActionInterface
from fleetgym.interfaces.next_node import NextNode
from fleetgym.sim.decisions import Accept, Assign, Decision, Reject
from fleetgym.sim.engine import Epoch, Simulator
from fleetgym.sim.state import VehicleStatus

__all__ = ["RequestsAndNextNode"]


class RequestsAndNextNode(ActionInterface):
    """Request epochs (``accept_reject`` or ``assign``) and routing epochs (``next_node``).

    Parameters
    ----------
    decide
        ``accept_reject`` or ``assign``.
    """

    name = "requests+next_node"

    def __init__(self, decide: str, max_nodes: int, max_vehicles: int) -> None:
        super().__init__(max_nodes, max_vehicles, wait=True)
        if decide not in ("accept_reject", "assign"):
            raise ValueError(f"unknown request decision {decide!r}")
        self.decide = decide
        self.routing = NextNode(max_nodes, max_vehicles, wait=True)
        self.request_actions = 3 if decide == "accept_reject" else max_vehicles + 1

    @property
    def action_space(self) -> gym.spaces.Discrete:
        """``Discrete(n_actions)``."""
        return gym.spaces.Discrete(self.n_actions)

    @property
    def n_actions(self) -> int:
        """The larger of the request part's and the routing part's sizes."""
        return max(self.request_actions, self.routing.n_actions)

    def mask(self, sim: Simulator, epoch: Epoch) -> NDArray[np.bool_]:
        """The current epoch kind's mask, padded with ``False``."""
        mask = np.zeros(self.n_actions, dtype=bool)
        if epoch.kind != "requests":
            mask[: self.routing.n_actions] = self.routing.mask(sim, epoch)
            return mask
        if self.decide == "accept_reject":
            mask[REJECT] = mask[ACCEPT] = True
            return mask
        for v in sim.state.vehicles[: self.max_vehicles]:
            mask[v.index] = v.status != VehicleStatus.DONE
        mask[self.max_vehicles] = True  # reject
        return mask

    def decode(self, action: Any, sim: Simulator, epoch: Epoch) -> Decision:
        """A request decision at request epochs, a `NextNode` decision otherwise."""
        choice = int(action)
        if epoch.kind != "requests":
            if not 0 <= choice < self.routing.n_actions:
                raise InfeasibleActionError(f"action {choice} is not a routing action")
            return self.routing.decode(choice, sim, epoch)
        node = epoch.node
        assert node is not None
        if self.decide == "accept_reject":
            if choice == REJECT:
                return Reject(node)
            if choice == ACCEPT:
                return Accept(node)
            raise InfeasibleActionError(f"action {choice} is not reject (0) or accept (1)")
        if choice == self.max_vehicles:
            return Reject(node)
        if not 0 <= choice < self.max_vehicles:
            raise InfeasibleActionError(f"action {choice} is outside 0..{self.max_vehicles}")
        return Assign(node, choice)

    def repair(self, action: Any, mask: NDArray[np.bool_], sim: Simulator, epoch: Epoch) -> int:
        """At request epochs an invalid action rejects; at routing epochs `NextNode.repair`."""
        choice = int(action)
        if 0 <= choice < mask.size and mask[choice]:
            return choice
        if epoch.kind == "requests":
            return REJECT if self.decide == "accept_reject" else self.max_vehicles
        routing_mask = mask[: self.routing.n_actions]
        inside = choice if choice < self.routing.n_actions else self.routing.n_actions
        return int(self.routing.repair(inside, routing_mask, sim, epoch))

    def explain(self, action: Any, mask: NDArray[np.bool_], sim: Simulator, epoch: Epoch) -> str:
        """Why ``action`` is not valid at this epoch."""
        choice = int(action)
        if epoch.kind == "requests":
            return (
                f"at a request epoch the valid actions are {np.flatnonzero(mask).tolist()} "
                f"({self.decide}+next_node: see `fleetgym.interfaces.composed`)"
            )
        if choice >= self.routing.n_actions:
            return f"action {choice} is a request action; this is a {epoch.kind} epoch"
        return self.routing.explain(choice, mask[: self.routing.n_actions], sim, epoch)
