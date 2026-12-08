"""Observation adapter: padded observation dictionaries to a dense `GraphBatch`.

The observation builder ``scaled_graph`` gives every quantity one scale, the same for customers and
vehicles, and its values are used as they are. The raw values of ``padded_graph`` are normalized per
sample: each node feature is divided by ``1 +`` its largest absolute value over the sample's valid
nodes, and vehicle and global features are squashed. That bounds them, but a vehicle's position is
then not comparable with a customer's: train on ``scaled_graph``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

__all__ = ["GLOBAL_KEYS", "GraphBatch", "to_graph_batch"]

#: Observation entries appended to the global features when present.
GLOBAL_KEYS = ("epoch_kind", "context")


@dataclass
class GraphBatch:
    """A batch of padded graphs.

    Attributes
    ----------
    nodes
        ``(B, N, F)`` node features, then one column per decision layer.
    node_valid
        ``(B, N)`` booleans: real (and released) nodes.
    vehicle
        ``(B, Fv)`` features of the deciding vehicle.
    globals
        ``(B, G)`` global features, then the epoch kind and the context (`GLOBAL_KEYS`).
    action_mask
        ``(B, A)`` booleans: valid actions.
    vehicles
        ``(B, V, Fv)`` features of every vehicle.
    vehicle_valid
        ``(B, V)`` booleans: vehicles that exist.
    action_nodes
        With a routing decision of your own, ``(B, A, 2)`` integers: the node each action leads to
        (-1: none) and whether it goes through the depot first.
    """

    nodes: torch.Tensor
    node_valid: torch.Tensor
    vehicle: torch.Tensor
    globals: torch.Tensor
    action_mask: torch.Tensor
    vehicles: torch.Tensor | None = None
    vehicle_valid: torch.Tensor | None = None
    action_nodes: torch.Tensor | None = None

    @property
    def n_nodes(self) -> int:
        """Node slots ``N``."""
        return int(self.nodes.shape[1])


def _normalize(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    weights = valid.unsqueeze(-1).to(x.dtype)
    scale = 1.0 + (x.abs() * weights).amax(dim=1, keepdim=True)
    return x / scale * weights


def to_graph_batch(obs: Mapping[str, Any], *, normalize: bool = True) -> GraphBatch:
    """Build a `GraphBatch` from an observation dictionary (arrays or tensors, batched or not).

    Use ``normalize=False`` for ``scaled_graph``, whose values are scaled already.
    """
    obs = {k: torch.as_tensor(v) for k, v in obs.items()}
    nodes = obs["nodes"].float()
    if nodes.dim() == 2:
        obs = {k: v.unsqueeze(0) for k, v in obs.items()}
        nodes = obs["nodes"].float()
    valid = obs["node_valid"].reshape(nodes.shape[:2]) > 0.5
    vehicle = obs["vehicle"].float()
    if "layers" in obs:
        nodes = torch.cat([nodes, obs["layers"].float()], dim=-1)
    extra = [obs[key].float().flatten(1) for key in GLOBAL_KEYS if key in obs]
    globals_ = torch.cat([obs["globals"].float(), *extra], dim=-1)
    vehicles = fleet = None
    if "vehicles" in obs:
        vehicles = obs["vehicles"].float()
        fleet = obs["vehicle_valid"].reshape(vehicles.shape[:2]) > 0.5
        if normalize:
            vehicles = _normalize(vehicles, fleet)
    if normalize:
        nodes = _normalize(nodes, valid)
        vehicle = vehicle / (1.0 + vehicle.abs())
        globals_ = globals_ / (1.0 + globals_.abs())
    return GraphBatch(
        nodes=nodes,
        node_valid=valid,
        vehicle=vehicle,
        globals=globals_,
        action_mask=obs["action_mask"].reshape(nodes.shape[0], -1) > 0.5,
        vehicles=vehicles,
        vehicle_valid=fleet,
        action_nodes=obs["action_nodes"].long() if "action_nodes" in obs else None,
    )
