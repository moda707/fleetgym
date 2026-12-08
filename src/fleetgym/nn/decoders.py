"""Built-in decoders: a pointer for policies and a value head for Q-learning.

Node actions get ``C * tanh(q . k_i / sqrt(D))`` (Kool et al. 2019, ``C = 10``) with the query from
the context; extra actions beyond the node slots (wait, no-op) get a logit from the context. Masked
actions get ``-inf``.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from fleetgym.nn.adapters import GraphBatch
from fleetgym.nn.base import Decoder, Embeddings
from fleetgym.nn.registry import register

__all__ = ["ActionScores", "NodeValues", "PointerDecoder"]


@register("pointer")
class PointerDecoder(Decoder):
    """Pointer attention over node embeddings, plus logits for extra actions.

    Parameters
    ----------
    embed_dim
        Embedding size.
    n_extra
        Actions after the node slots (for example 1 for the wait action).
    clip
        Logit clipping constant ``C``.
    per_node
        Actions per node: 1 for ``next_node``, 2 for a decision such as "directly or through the
        depot". The first action of every node comes first, then the second.
    """

    def __init__(
        self, embed_dim: int, n_extra: int = 0, clip: float = 10.0, per_node: int = 1
    ) -> None:
        super().__init__()
        self.per_node = per_node
        self.query = nn.Linear(embed_dim, embed_dim, bias=False)
        self.key = nn.Linear(embed_dim, embed_dim * per_node, bias=False)
        self.extra = nn.Linear(embed_dim, n_extra) if n_extra else None
        self.clip = clip
        self.scale = 1.0 / math.sqrt(embed_dim)

    def logits(self, emb: Embeddings) -> torch.Tensor:
        """Unmasked logits ``(B, per_node * N + n_extra)``."""
        b, n, d = emb.node.shape
        q = self.query(emb.context).reshape(b, 1, 1, d)
        k = self.key(emb.node).reshape(b, n, self.per_node, d)
        scores = (q * k).sum(-1).transpose(1, 2).flatten(1)  # (B, per_node * N)
        node = self.clip * torch.tanh(scores * self.scale)
        if self.extra is None:
            return node
        return torch.cat([node, self.clip * torch.tanh(self.extra(emb.context))], dim=-1)

    def forward(self, emb: Embeddings, g: GraphBatch) -> torch.Tensor:
        """Masked logits."""
        logits = self.logits(emb)
        return logits.masked_fill(~g.action_mask, float("-inf"))


class NodeValues(nn.Module):
    """Q-values: one per node and action from the node and the context, the others from the context.

    Parameters
    ----------
    embed_dim
        Embedding size.
    n_extra
        Actions that belong to no node (for example the wait action).
    per_node
        Actions per node, in the order of `PointerDecoder`.
    """

    def __init__(self, embed_dim: int, n_extra: int = 0, per_node: int = 1) -> None:
        super().__init__()
        self.node = nn.Sequential(
            nn.Linear(2 * embed_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, per_node)
        )
        self.extra = (
            nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, n_extra))
            if n_extra
            else None
        )

    def forward(self, emb: Embeddings) -> torch.Tensor:
        """Unmasked values ``(B, per_node * N + n_extra)``."""
        context = emb.context.unsqueeze(1).expand(-1, emb.node.shape[1], -1)
        values = self.node(torch.cat([emb.node, context], dim=-1)).transpose(1, 2).flatten(1)
        if self.extra is None:
            return values
        return torch.cat([values, self.extra(emb.context)], dim=-1)


class ActionScores(nn.Module):
    """One number per action from the node it leads to, for any set of actions.

    The score of an action depends on the vector of its node, the vector of the state and whether it
    goes through the depot first. Actions that lead to no node (waiting) have a vector of their own.

    Parameters
    ----------
    embed_dim
        Embedding size.
    """

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.kinds = nn.Embedding(3, embed_dim)  # directly, through the depot, to no node
        self.net = nn.Sequential(
            nn.Linear(2 * embed_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, 1)
        )

    def forward(self, emb: Embeddings, actions: torch.Tensor) -> torch.Tensor:
        """Scores ``(B, A)`` for ``actions`` ``(B, A, 2)`` (`GraphBatch.action_nodes`)."""
        node, via = actions[..., 0], actions[..., 1]
        somewhere = node >= 0
        index = node.clamp_min(0).unsqueeze(-1).expand(-1, -1, emb.node.shape[-1])
        target = emb.node.gather(1, index) * somewhere.unsqueeze(-1)
        kind = torch.where(somewhere, via, torch.full_like(via, 2))
        context = emb.context.unsqueeze(1).expand(-1, node.shape[1], -1)
        return self.net(torch.cat([target + self.kinds(kind), context], dim=-1)).squeeze(-1)
