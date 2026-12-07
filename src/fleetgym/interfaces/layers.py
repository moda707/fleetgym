"""Decision layers and routing in one action space (ADR 0043).

At an epoch of a layer (``info["epoch_kind"]`` is its name), action ``i`` is the layer's option
``i``: one per node, with 0 free to mean "done". At every other epoch the actions are those of the
routing interface. One ``Discrete(n)`` serves both, and the mask disables the rest.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from fleetgym.interfaces.base import ActionInterface
from fleetgym.sim.decisions import Decision, LayerChoice
from fleetgym.sim.engine import Epoch, Simulator

__all__ = ["LayeredInterface"]


class LayeredInterface(ActionInterface):
    """``inner`` (an interface that routes with ``next_node``), plus the epochs of ``layers``."""

    name = "layers+next_node"

    def __init__(self, inner: ActionInterface, layers: tuple[str, ...]) -> None:
        super().__init__(inner.max_nodes, inner.max_vehicles, wait=inner.wait)
        self.inner = inner
        self.layers = layers

    @property
    def action_space(self) -> gym.spaces.Discrete:
        """``Discrete(n_actions)``."""
        return gym.spaces.Discrete(self.n_actions)

    @property
    def n_actions(self) -> int:
        """As many as ``inner`` has: at least one per node."""
        return self.inner.n_actions

    def mask(self, sim: Simulator, epoch: Epoch) -> NDArray[np.bool_]:
        """The layer's options, or the routing mask."""
        if epoch.kind not in self.layers:
            return self.inner.mask(sim, epoch)
        assert epoch.vehicle is not None
        options = sim.layer_options(epoch.kind, epoch.vehicle)
        mask = np.zeros(self.n_actions, dtype=bool)
        mask[: options.size] = options
        return mask

    def decode(self, action: Any, sim: Simulator, epoch: Epoch) -> Decision:
        """A `LayerChoice`, or the routing decision."""
        if epoch.kind not in self.layers:
            return self.inner.decode(action, sim, epoch)
        assert epoch.vehicle is not None
        return LayerChoice(epoch.kind, epoch.vehicle, int(action))

    def repair(self, action: Any, mask: NDArray[np.bool_], sim: Simulator, epoch: Epoch) -> Any:
        """At a layer's epoch the first valid option (usually "done")."""
        if epoch.kind not in self.layers:
            return self.inner.repair(action, mask, sim, epoch)
        choice = int(action)
        return choice if 0 <= choice < mask.size and mask[choice] else int(np.flatnonzero(mask)[0])

    def explain(self, action: Any, mask: NDArray[np.bool_], sim: Simulator, epoch: Epoch) -> str:
        """Why ``action`` is not valid now."""
        if epoch.kind not in self.layers:
            return self.inner.explain(action, mask, sim, epoch)
        return (
            f"{int(action)} is not an option of the {epoch.kind} layer now "
            f"(options: {np.flatnonzero(mask).tolist()})"
        )
