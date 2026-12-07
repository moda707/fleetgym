"""A state representation of your own, in two parts: what the agent sees, and how a network reads it."""

import gymnasium as gym
import numpy as np
import torch
from torch import nn

import fleetgym as fg
import fleetgym.nn as fnn

PENDING, DEPOT = 6, 7  # columns of the node features


@fg.register_observation("with_rivals")
class WithRivals(fg.ScaledGraphObservation):
    """The scaled observation and one more column: how many other vehicles are closer to the node."""

    @property
    def space(self):
        """One more node column."""
        spaces = dict(super().space.spaces)
        low, high = spaces["nodes"].low, spaces["nodes"].high
        spaces["nodes"] = gym.spaces.Box(
            np.hstack([low, low[:, :1]]), np.hstack([high, high[:, :1]]), dtype=np.float32
        )
        return gym.spaces.Dict(spaces)

    def build(self, info, epoch, action_mask):
        """Read ``info`` only: it holds what is known now."""
        obs = super().build(info, epoch, action_mask)
        closer = np.zeros((self.max_nodes, 1), dtype=np.float32)
        if epoch is not None and epoch.vehicle is not None:
            mine = info.distances[info.vehicle(epoch.vehicle).node]
            for v in range(info.n_vehicles):
                if v != epoch.vehicle:
                    closer[: info.n_nodes, 0] += info.distances[info.vehicle(v).node] < mine
        obs["nodes"] = np.hstack([obs["nodes"], closer * obs["node_valid"][:, None]])
        return obs


class Attention(nn.Module):
    """Att(F, C): each row of F as a weighted mean of the rows of C (the paper's Figure 1)."""

    def __init__(self, query_features, context_features, size):
        super().__init__()
        self.q = nn.Linear(query_features, size, bias=False)
        self.k = nn.Linear(context_features, size, bias=False)
        self.v = nn.Linear(context_features, size, bias=False)

    def forward(self, query, context, seen):
        """``seen`` ``(B, rows of C)``: the rows that exist."""
        mask = seen.unsqueeze(1).expand(-1, query.shape[1], -1)
        return nn.functional.scaled_dot_product_attention(
            self.q(query), self.k(context), self.v(context), attn_mask=mask
        )


@fnn.register("vrpsd_attention")
class VRPSDAttention(fnn.Encoder):
    """A simplified version of the attention network in arXiv 2607.16875, Section 4.1.3.

    Written from the text of the paper (Dastpak, Errico and Jabali). It is not the authors' code, and
    its results are not those of their method.

    Nodes seen among nodes and vehicles, the deciding vehicle seen among the fleet, then the whole graph.
    """

    def __init__(self, node_features, vehicle_features, global_features, embed_dim=128, **_):
        super().__init__(node_features, vehicle_features, global_features, embed_dim)
        e = embed_dim // 2
        self.node_node = Attention(node_features, node_features, e)
        self.node_fleet = Attention(node_features, vehicle_features, e)
        self.vehicle_fleet = Attention(vehicle_features, vehicle_features, e)
        self.graph = Attention(e + global_features, 2 * e, e)
        self.observation = nn.Linear(2 * e + global_features, embed_dim)

    def forward(self, g):
        """One vector per node, and one for the state as the deciding vehicle sees it."""
        # Customers that nobody can serve now are hidden, as in the paper; the depot never is.
        open_ = g.node_valid & ((g.nodes[..., PENDING] > 0) | (g.nodes[..., DEPOT] > 0))
        open_ = open_ | ~open_.any(dim=1, keepdim=True)  # attention over nothing is undefined
        fleet = g.vehicle_valid
        # Node Embedder: H^NV = [Att(F^N, F^N) | Att(F^N, F^V)]
        nodes = torch.cat(
            [self.node_node(g.nodes, g.nodes, open_), self.node_fleet(g.nodes, g.vehicles, fleet)],
            dim=-1,
        )
        nodes = nodes * g.node_valid.unsqueeze(-1)
        # Vehicle Embedder: Att(F^v, F^V), then the time (and FleetGym's other global values)
        vehicle = self.vehicle_fleet(g.vehicle.unsqueeze(1), g.vehicles, fleet).squeeze(1)
        vehicle_time = torch.cat([vehicle, g.globals], dim=-1)
        # Graph Embedder: Att(H^{v,t}, H^NV); the observation is [H^G | H^{v,t}]
        graph = self.graph(vehicle_time.unsqueeze(1), nodes, open_).squeeze(1)
        state = self.observation(torch.cat([graph, vehicle_time], dim=-1))
        return fnn.Embeddings(node=nodes, context=state)
