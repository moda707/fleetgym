"""The `dispatch` action interface (ADR 0028, M18e).

``MultiBinary(max_nodes)``: entry ``i`` is 1 to dispatch request ``i`` now, 0 to let it wait.
The mask follows sb3-contrib's convention for multi-binary actions: two entries per slot,
``mask[2 i]`` (0 allowed) and ``mask[2 i + 1]`` (1 allowed). A must-go request allows only 1;
a slot that is not a dispatchable request allows only 0.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from fleetgym.errors import InfeasibleActionError
from fleetgym.interfaces.base import ActionInterface
from fleetgym.sim.decisions import Decision, DispatchRequests
from fleetgym.sim.dispatch import DispatchSimulator
from fleetgym.sim.engine import Epoch, Simulator

__all__ = ["DispatchInterface"]


def _dispatching(sim: Simulator) -> DispatchSimulator:
    if not isinstance(sim, DispatchSimulator):
        raise InfeasibleActionError("dispatch actions need the dispatch simulator")
    return sim


class DispatchInterface(ActionInterface):
    """``MultiBinary(max_nodes)``: which pending requests leave now."""

    name = "dispatch"

    @property
    def action_space(self) -> gym.spaces.MultiBinary:
        """``MultiBinary(max_nodes)``."""
        return gym.spaces.MultiBinary(self.max_nodes)

    @property
    def n_actions(self) -> int:
        """Two mask entries per slot (0 allowed, 1 allowed)."""
        return 2 * self.max_nodes

    def mask(self, sim: Simulator, epoch: Epoch) -> NDArray[np.bool_]:
        """Per slot: wait allowed unless must-go; dispatch allowed if dispatchable."""
        can, must = _dispatching(sim).dispatch_options()
        pairs = np.zeros((self.max_nodes, 2), dtype=bool)
        pairs[:, 0] = True
        pairs[: can.size, 0] = ~must
        pairs[: can.size, 1] = can
        return pairs.reshape(-1)

    def valid(self, action: NDArray[np.int8], mask: NDArray[np.bool_]) -> bool:
        """Whether every entry of ``action`` is allowed by ``mask``."""
        pairs = mask.reshape(-1, 2)
        return bool(pairs[np.arange(self.max_nodes), action].all())

    def decode(self, action: Any, sim: Simulator, epoch: Epoch) -> Decision:
        """The requests marked 1."""
        chosen = np.asarray(action).reshape(-1)
        return DispatchRequests(tuple(int(i) for i in np.flatnonzero(chosen)))

    def repair(self, action: Any, mask: NDArray[np.bool_], sim: Simulator, epoch: Epoch) -> Any:
        """Must-go requests are dispatched; entries that are not allowed become 0."""
        chosen = np.asarray(action, dtype=np.int8).reshape(-1).copy()
        pairs = mask.reshape(-1, 2)
        chosen[~pairs[:, 1]] = 0
        chosen[~pairs[:, 0]] = 1
        return chosen

    def explain(self, action: Any, mask: NDArray[np.bool_], sim: Simulator, epoch: Epoch) -> str:
        """The entries that break the mask."""
        chosen = np.asarray(action).reshape(-1)
        pairs = mask.reshape(-1, 2)
        bad = np.flatnonzero(~pairs[np.arange(self.max_nodes), chosen])
        must = np.flatnonzero(~pairs[:, 0])
        return (
            f"dispatch entries {bad.tolist()} are not allowed (must-go requests: {must.tolist()}; "
            "only pending requests a direct trip can still serve may leave)"
        )
