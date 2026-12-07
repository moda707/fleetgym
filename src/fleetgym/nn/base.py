"""Abstract module hierarchy (design §20): encoders, decoders, embeddings.

Subclass `Encoder` (``GraphBatch -> Embeddings``) or `Decoder`
(``Embeddings, GraphBatch -> logits``), register it with `fleetgym.nn.register`, and check it with
`fleetgym.testing.check_module`.
Decoders must return ``-inf`` for masked actions.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import nn

from fleetgym.nn.adapters import GraphBatch

__all__ = ["Decoder", "Embeddings", "Encoder", "FleetGymModule", "masked_mean"]


@dataclass
class Embeddings:
    """Encoder output: ``node`` ``(B, N, D)`` and ``context`` ``(B, D)``."""

    node: torch.Tensor
    context: torch.Tensor


def masked_mean(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean of ``x`` ``(B, N, D)`` over valid nodes (``(B, N)`` booleans)."""
    weights = valid.unsqueeze(-1).to(x.dtype)
    return (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


class FleetGymModule(nn.Module, ABC):
    """Base of FleetGym modules.

    ``equivariant`` declares whether node outputs are permutation equivariant over customers, and
    ``fixed_size`` whether the module only accepts its configured number of node slots (then
    `check_module` skips the padding check).
    """

    equivariant: ClassVar[bool] = True
    fixed_size: ClassVar[bool] = False


class Encoder(FleetGymModule):
    """``GraphBatch -> Embeddings``.

    Parameters
    ----------
    node_features, vehicle_features, global_features
        Input sizes.
    embed_dim
        Embedding size ``D``.

    `embed_nodes` lets every node attend to the vehicles and `pack` adds their mean to the context,
    so a network sees the whole fleet. Both expect vehicles with ``vehicle_features`` columns.
    """

    def __init__(
        self, node_features: int, vehicle_features: int, global_features: int, embed_dim: int
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.node_in = nn.Linear(node_features, embed_dim)
        self.fleet_in = nn.Linear(vehicle_features, embed_dim)
        self.context_in = nn.Linear(embed_dim + vehicle_features + global_features, embed_dim)

    def embed_nodes(self, g: GraphBatch) -> torch.Tensor:
        """Initial node embeddings, each with a view of the fleet (zero at invalid nodes)."""
        h = self.node_in(g.nodes)
        if g.vehicles is not None and g.vehicle_valid is not None:
            fleet = self.fleet_in(g.vehicles) * g.vehicle_valid.unsqueeze(-1)
            # Attention over no vehicle at all is undefined: then look at the (zero) empty slots.
            seen = g.vehicle_valid | ~g.vehicle_valid.any(dim=1, keepdim=True)
            mask = seen.unsqueeze(1).expand(-1, h.shape[1], -1)
            h = h + nn.functional.scaled_dot_product_attention(h, fleet, fleet, attn_mask=mask)
        return h * g.node_valid.unsqueeze(-1)

    def fleet_context(self, g: GraphBatch) -> torch.Tensor | float:
        """Mean embedding of the vehicles ``(B, D)`` (0 without a fleet)."""
        if g.vehicles is None or g.vehicle_valid is None:
            return 0.0
        return masked_mean(torch.relu(self.fleet_in(g.vehicles)), g.vehicle_valid)

    def pack(self, h: torch.Tensor, g: GraphBatch) -> Embeddings:
        """Embeddings with a context from the node mean, the vehicle and global features."""
        h = h * g.node_valid.unsqueeze(-1)
        pooled = masked_mean(h, g.node_valid)
        context = self.context_in(torch.cat([pooled, g.vehicle, g.globals], dim=-1))
        context = torch.tanh(context + self.fleet_context(g))
        return Embeddings(node=h, context=context)

    @abstractmethod
    def forward(self, g: GraphBatch) -> Embeddings:
        """Encode the batch."""


class Decoder(FleetGymModule):
    """``Embeddings, GraphBatch -> logits (B, A)``, ``-inf`` at masked actions."""

    @abstractmethod
    def forward(self, emb: Embeddings, g: GraphBatch) -> torch.Tensor:
        """Action logits."""
