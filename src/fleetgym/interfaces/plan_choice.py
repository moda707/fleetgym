"""The `plan_choice` action interface (ADR 0028, 0029; the route-based MDP's action).

At each request epoch the plan generator proposes up to K fleet plans that include the request.
``Discrete(K + 1)``: action ``0`` keeps the current plans and rejects the request (always
allowed); action ``i`` (``1 <= i <= K``) adopts candidate ``i - 1`` and accepts the request,
masked when fewer than ``i`` candidates were proposed. The observation carries the candidates
(``candidate_stops``, ``candidate_costs``, ``candidate_valid``).
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from fleetgym.errors import InfeasibleActionError
from fleetgym.interfaces.base import ActionInterface
from fleetgym.sim.decisions import Decision, SetPlan
from fleetgym.sim.engine import Epoch, Simulator

__all__ = ["KEEP", "PlanChoice"]

#: Keep the current plans (and reject the request).
KEEP = 0


class PlanChoice(ActionInterface):
    """``Discrete(K + 1)``: keep the plans, or adopt one of K candidates."""

    name = "plan_choice"

    def __init__(self, max_nodes: int, max_vehicles: int, candidates: int) -> None:
        super().__init__(max_nodes, max_vehicles)
        self.candidates = candidates

    @property
    def action_space(self) -> gym.spaces.Discrete:
        """``Discrete(K + 1)``."""
        return gym.spaces.Discrete(self.n_actions)

    @property
    def n_actions(self) -> int:
        """K + 1."""
        return self.candidates + 1

    def mask(self, sim: Simulator, epoch: Epoch) -> NDArray[np.bool_]:
        """Keep always; candidate ``i`` if proposed."""
        mask = np.zeros(self.n_actions, dtype=bool)
        mask[KEEP] = True
        mask[1 : 1 + len(sim.state.candidates)] = True
        return mask

    def decode(self, action: Any, sim: Simulator, epoch: Epoch) -> Decision:
        """``0``: the current plans; ``i``: candidate ``i - 1``."""
        if epoch.kind != "requests":
            raise InfeasibleActionError("plan choices are made at request epochs")
        choice = int(action)
        if choice == KEEP:
            return SetPlan(tuple(tuple(v.plan) for v in sim.state.vehicles))
        candidates = sim.state.candidates
        if not 1 <= choice <= len(candidates):
            raise InfeasibleActionError(
                f"action {choice} is not a proposed candidate (proposed: {len(candidates)})"
            )
        return SetPlan(candidates[choice - 1])

    def repair(self, action: Any, mask: NDArray[np.bool_], sim: Simulator, epoch: Epoch) -> int:
        """An invalid choice keeps the current plans."""
        choice = int(action)
        return choice if 0 <= choice < mask.size and mask[choice] else KEEP
