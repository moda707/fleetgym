"""Nearest-neighbor policy (design §18, myopic rule).

* Vehicle epochs (``next_node``): the nearest valid customer (ties: lowest index); without one,
  wait if waiting is offered, else return to the depot (or the first valid action).
* Recourse epochs: return to the depot if allowed, else outsource.
* Request epochs: accept if feasible (``accept_reject``), or the vehicle with the cheapest insertion
  (``assign``); otherwise reject.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from fleetgym.baselines.protocol import PolicyBase, valid_actions
from fleetgym.envs.env import FleetGymEnv
from fleetgym.errors import InfeasibleActionError
from fleetgym.interfaces.next_node import NextNode
from fleetgym.sim.info_state import DEPOT
from fleetgym.sim.planned import PlannedRoutingSimulator

__all__ = ["NearestNeighbor", "node_actions", "request_decision"]


def request_decision(policy: PolicyBase, info: dict[str, Any]) -> int:
    """Greedy request decision: accept or the cheapest vehicle if feasible, else reject.

    When the agent also routes, there is no plan to test an insertion against: every request is
    accepted, or assigned to the vehicle with the fewest open requests.
    """
    env = policy.env
    mask = info["action_mask"]
    interface = env.problem_spec.decisions.interface
    if interface in ("accept_reject", "accept_reject+next_node"):
        return 1 if mask[1] else 0
    sim = env.simulator
    if interface == "assign+next_node":
        open_requests = sim.state.assigned_to[sim.state.pending_mask()]
        vehicles = [v.index for v in sim.state.vehicles if mask[v.index]]
        if not vehicles:
            return env.interface.max_vehicles  # reject
        return min(vehicles, key=lambda v: (int(np.sum(open_requests == v)), v))
    assert isinstance(sim, PlannedRoutingSimulator)
    epoch = env.epoch
    assert epoch is not None
    assert epoch.node is not None
    best = sim.insertion(epoch.node)
    reject = mask.size - 1
    return (
        best.vehicle
        if best is not None and best.vehicle < reject and mask[best.vehicle]
        else reject
    )


def node_actions(env: FleetGymEnv, info: dict[str, Any]) -> tuple[NDArray[np.bool_], list[int]]:
    """A routing decision of the user's own in terms of nodes.

    Returns a mask as with ``next_node`` (one entry per node slot, then waiting) and the action that
    leads to each entry: directly if there is such an action, else through the depot.
    """
    interface, epoch = env.interface, env.epoch
    assert isinstance(interface, NextNode)
    assert epoch is not None
    assert epoch.vehicle is not None
    nodes = interface.max_nodes
    table = [-1] * (nodes + 1)
    direct = [False] * (nodes + 1)
    for action in valid_actions(info).tolist():
        if interface.wait and action == interface.size():
            table[nodes] = action
            continue
        stops = interface.stops(action, env.simulator.info, epoch.vehicle)
        if stops is not None and not direct[stops[-1]]:
            if len(stops) == 1 or table[stops[-1]] < 0:
                table[stops[-1]] = action
            direct[stops[-1]] = len(stops) == 1
    return np.array(table) >= 0, table


class NearestNeighbor(PolicyBase):
    """Go to the nearest valid customer.

    With a routing decision of your own (``routing.decide: <name>``), the action that leads there.
    """

    name = "nearest"

    def act(self, obs: dict[str, NDArray[Any]], info: dict[str, Any]) -> int:
        """The action of `choose`."""
        epoch = self.env.epoch
        own = self.env.problem_spec.decisions.routing.custom is not None
        if not own or epoch is None or epoch.kind != "routing":
            return self.choose(obs, info)
        mask, actions = node_actions(self.env, info)
        return actions[self.choose(obs, {**info, "action_mask": mask})]

    def choose(self, obs: dict[str, NDArray[Any]], info: dict[str, Any]) -> int:
        """The nearest valid customer, else wait or the depot."""
        env = self.env
        epoch = env.epoch
        mask = info["action_mask"]
        if epoch is None:
            return int(valid_actions(info)[0])
        if epoch.kind == "requests":
            return request_decision(self, info)
        if epoch.kind == "recourse":
            return DEPOT if mask[DEPOT] else int(valid_actions(info)[0])
        if epoch.kind != "routing":
            raise InfeasibleActionError(
                f"{self.name} does not decide the {epoch.kind} layer: decide it in your own "
                f"policy, or with a rule (`decisions.layers.{epoch.kind}.by: {{rule: ...}}`)"
            )
        sim = env.simulator
        assert epoch.vehicle is not None
        here = sim.state.vehicles[epoch.vehicle].node
        n = sim.problem.instance.n_nodes
        customers = np.flatnonzero(mask[1:n]) + 1
        if customers.size:
            distances = sim.info.distances[here, customers]
            return int(customers[np.lexsort((customers, distances))[0]])
        wait = env.interface.max_nodes
        if env.interface.wait and mask[wait]:
            return wait
        return DEPOT if mask[DEPOT] else int(valid_actions(info)[0])
