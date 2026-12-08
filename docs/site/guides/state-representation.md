# Your own state representation

The YAML file defines the **problem**: the fleet, what is random and when it becomes known, the decisions, the
constraints and the cost. How an agent looks at the state is part of the **method**. It is not in the YAML. You choose
it when you set up the agent, in two parts:

```text
problem (YAML)  ->  what is known  ->  observation        ->  encoder            ->  action
                                       make(observation=)     policy_settings()
```

```python
env = make_sb3_vec("my_problem.yaml", n_envs=8, observation="scaled_graph")
policy, policy_kwargs = policy_settings("maskable_dqn", "gat", embed_dim=128)
model = MaskableDQN(policy, env, policy_kwargs=policy_kwargs, gamma=1.0)
```

Agents with different representations play the same problem: the spec and its hash stay the same, and they can be
compared on the same days.

## The observation

`observation` is an argument of `fg.make`, `fg.make_vec`, `fg.make_multi`, `make_sb3_vec` and `evaluate`:

| `observation=` | The agent receives | Network |
| --- | --- | --- |
| `"padded_graph"` (default) | one row per customer and vehicle with raw values, padded to a fixed size | any; also for hand-written policies |
| `"scaled_graph"` | the same in units for networks, plus two distances per customer | graph networks |
| `fg.vector_observation(function, size)` | a vector that you compute | MLP |
| a class of yours | what you write | yours |

**A hand-made vector** is a function of what is known. `info` is described in {doc}`../reference/state`, and
`epoch.vehicle` is the vehicle that decides:

```python
def my_state(info, epoch):
    vehicle = info.vehicle(epoch.vehicle)
    return [vehicle.load / vehicle.capacity, info.time / 480, info.pending().sum() / 20]

env = fg.make("SVRP-v1", observation=fg.vector_observation(my_state, size=3))
```

The agent gets it as `obs["state"]`, next to `obs["action_mask"]`.

**`scaled_graph`** divides distances, loads and times by one unit each, the same for customers and vehicles, so a
network can compare them. Coordinates are relative to the depot. Two more columns hold each customer's distance to the
deciding vehicle and to the depot. The units come from the instance unless you give them:

```python
env = fg.make("DVRP-v1", observation={"name": "scaled_graph", "distance": 50})
```

With requests of the day you must give `distance`, because the farthest customer is not known in the morning. Give the
units as well if your instances differ in size. Otherwise each instance has its own, and the same cost looks different to
the network.

**A class of your own**: subclass `fg.ScaledGraphObservation` to add columns, or `fg.ObservationBuilder` to start from
nothing. Write `space` and `build(info, epoch, action_mask)`, and keep `action_mask` in the result. Pass the class itself,
or give it a name with `@fg.register_observation("my_name")`.

An observation reads `info` only, so your agent cannot see the future. Print it once and check the numbers by hand before you
train on it.

**The columns of `scaled_graph`** (`padded_graph` has the first 10, 6 and 4, in raw values):

| Entry | Columns |
| --- | --- |
| `nodes` | x, y (from the depot), open demand, window opens, window closes (from now), service time, open, depot, demand known, request to decide, distance to the deciding vehicle, distance to the depot |
| `vehicle` (the one that decides) | x, y, free capacity, time, time on the route, at the depot, capacity |
| `vehicles` | status / 4, x, y, free capacity, time (from now), used, capacity |
| `globals` | time, open customers / node slots, used vehicles / vehicle slots, customers served / all customers (with requests of the day: / all request slots) |

## The encoder

An encoder is a PyTorch module from a `GraphBatch` to `Embeddings`.

| `GraphBatch` | Shape | Holds |
| --- | --- | --- |
| `nodes`, `node_valid` | `(B, N, F)`, `(B, N)` | the node columns, then one column per decision layer; which nodes exist |
| `vehicles`, `vehicle_valid` | `(B, V, Fv)`, `(B, V)` | every vehicle; which vehicles exist |
| `vehicle` | `(B, Fv)` | the deciding vehicle |
| `globals` | `(B, G)` | time and totals, then the kind of epoch, then the context sources |
| `action_mask` | `(B, A)` | the valid actions |

| `Embeddings` | Shape | Holds |
| --- | --- | --- |
| `node` | `(B, N, D)` | one vector per node |
| `context` | `(B, D)` | one vector for the state |

FleetGym puts the head on top: a Q-value (DQN) or a score (PPO) for each action of a node, from its vector and the
context. With a routing decision of your own, the environment also tells the network which node each action leads to
(`action_nodes`), so any set of actions works, in any order: the five nearest customers, or every customer directly and through
the depot.

`fnn.Encoder` gives you two helpers: `embed_nodes(g)`, first vectors that already hold a view of the fleet, and
`pack(h, g)`, which builds the context. A small encoder:

```python
import torch
from torch import nn

import fleetgym.nn as fnn
from fleetgym.testing.module_checker import check_module


@fnn.register("my_encoder")
class MyEncoder(fnn.Encoder):
    def __init__(self, node_features, vehicle_features, global_features, embed_dim=64, **_):
        super().__init__(node_features, vehicle_features, global_features, embed_dim)
        self.mix = nn.Linear(embed_dim, embed_dim)

    def forward(self, g):
        h = self.embed_nodes(g)                       # zero at padding slots
        h = h + torch.relu(self.mix(h)) * g.node_valid.unsqueeze(-1)
        return self.pack(h, g)                        # node embeddings and a context


check_module(MyEncoder(10, 6, 4, 32))                 # raises ModuleCheckError if broken
```

`check_module` checks shapes, masks, that the order of the customers does not matter, and that padding changes
nothing. Then use the encoder by name, with either algorithm:

```python
policy, policy_kwargs = policy_settings("maskable_dqn", "my_encoder", embed_dim=64)
```

On the command line:
`fleetgym train my.yaml --observation scaled_graph --algo maskable_dqn --policy my_encoder --plugins plugins.py`.

## The templates

An observation with one more column, and an attention network, simplified from the description in Dastpak, Errico and
Jabali (arXiv 2607.16875). It is not the authors' code:

```{literalinclude} ../../../examples/26_state_representation/plugins.py
:language: python
```

## A complete example

The same DQN on the same problem with three representations:

```{literalinclude} ../../../examples/26_state_representation/state_representation.py
:language: python
```
