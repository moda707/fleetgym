# %% [markdown]
# # Your own state representation
#
# A spec defines the **problem**: the fleet, what is random and when it becomes known, the decisions, the
# constraints and the cost. How an agent looks at the state is part of the **method**, so it is not in the spec.
# You choose it when you set up the agent, in two parts:
#
# 1. the **observation**, the numbers the agent receives: `fg.make(spec, observation=...)`;
# 2. the **encoder**, the network that reads them: `policy_settings(algorithm, encoder)`.
#
# This example trains one algorithm (DQN) on one problem with three representations: padded raw features, a
# hand-made vector, and a small attention network. The network is a simplified version of the one that Dastpak,
# Errico and Jabali (arXiv 2607.16875) describe for such a problem. It is not their code, and the results here are not
# those of their method.

# %%
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.env_util import make_vec_env

sys.path.insert(0, str(Path(__file__).parent) if "__file__" in globals() else ".")

import plugins

import fleetgym as fg
from fleetgym.agents import MaskableDQN, SB3Policy, policy_settings
from fleetgym.baselines import NearestNeighbor, run_episode
from fleetgym.data import Instance
from fleetgym.testing.module_checker import check_module

torch.set_num_threads(1)

# %% [markdown]
# ## The problem
#
# Two vehicles serve 10 customers whose demands become known on arrival. A vehicle takes what fits, and the
# rest stays open for either vehicle. The customers are at new places every day.

# %%
SPEC = {
    "extends": "SVRP-v1",
    "network": {"rounding": "none"},
    "fleet": {"sizing": "fixed", "multi_trip": True, "end_route": "when_nothing_reachable"},
    "uncertainty": {
        "demand": {"dist": "poisson", "mean": "from_instance", "revealed": "on_arrival"}
    },
    "recourse": {"capacity_failure": {"serve": "what_fits", "remainder": "open"}},
    "objective": {"distance": 1.0, "unserved": 1000.0},
}


def new_day(rng):
    """Ten customers in a 100 x 100 square, the depot in the middle."""
    return Instance(
        name="day",
        source="examples/26",
        demands=np.concatenate([[0.0], rng.integers(2, 9, size=10)]),
        coords=np.vstack([[50.0, 50.0], rng.uniform(0, 100, size=(10, 2))]),
        vehicle_types=({"capacity": 20.0, "count": 2},),
    )


class NewDays(gym.Wrapper):
    """Every episode is a new day. Rewards are in hundreds, a good size for a network."""

    def reset(self, *, seed=None, options=None):
        """Draw the customers, then start the day."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        return self.env.reset(seed=seed, options={"instance": new_day(self.rng)})

    def step(self, action):
        """The environment's step with a smaller reward."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward / 100, terminated, truncated, info


# %% [markdown]
# ## Part 1: the observation
#
# | `observation=` | The agent receives |
# | --- | --- |
# | `"padded_graph"` (default) | one row per customer with raw values, padded to a fixed size |
# | `"scaled_graph"` | the same in units for networks, plus the distances to the vehicle and the depot |
# | `fg.vector_observation(function, size)` | a vector that you compute |
# | a class of yours | anything: `WithRivals` in `plugins.py` adds a column to `scaled_graph` |
#
# A hand-made vector is a function of `info`, which holds what is known now. Here: the deciding vehicle, the
# other one, and the open demand in each of 3 x 3 zones.


# %%
def zones(info, epoch):
    """The vehicles, then the open demand per zone."""
    coords = info.problem.instance.coords
    open_demand = np.where(info.pending(), info.open_demands, 0.0)
    cell = np.minimum(coords // 34, 2).astype(int)
    grid = np.zeros((3, 3))
    np.add.at(grid, (cell[:, 0], cell[:, 1]), open_demand)
    mine = epoch.vehicle
    fleet = [info.vehicle(v) for v in (mine, 1 - mine)]
    vehicles = [[*coords[v.node] / 100, v.load / v.capacity] for v in fleet]
    return np.concatenate([*vehicles, grid.ravel() / 20])


shape = new_day(np.random.default_rng(0))
hand_made = fg.vector_observation(zones, size=15)
for observation in ("padded_graph", "scaled_graph", plugins.WithRivals, hand_made):
    env = fg.make(SPEC, instance=shape, observation=observation)
    obs, info = env.reset(seed=0)
    seen = obs["nodes"][1] if "nodes" in obs else obs["state"]
    print(f"{env.observations.name:13}", np.round(seen, 2))

# %% [markdown]
# The problem is the same each time: the spec and its hash do not depend on the observation.

# %% [markdown]
# ## Part 2: the encoder
#
# An encoder receives a `GraphBatch` (`nodes`, `vehicles`, `vehicle`, `globals` and which of them exist) and
# returns `Embeddings`: `node`, one vector per node, and `context`, one vector for the state. FleetGym puts the
# head on top: for DQN, a value per node and action. `VRPSDAttention` in `plugins.py` is an example.
#
# `check_module` finds the usual mistakes: padding that changes the result, or an order of customers that does.

# %%
check_module(plugins.VRPSDAttention(10, 6, 4, 32))
print("the encoder passes the checks")

# %% [markdown]
# ## Train the same algorithm on each
#
# `policy_settings` takes the name of any registered encoder. An MLP reads all numbers as one long vector, so with
# padded features it has to learn every customer slot separately, and the zones do not tell it which customer is
# where. Attention treats the customers as a set. These runs are short, to show the mechanics. Train much longer
# for results.


# %%
def train(observation, encoder, steps=15_000):
    """DQN with one representation; everything else is fixed."""
    policy, policy_kwargs = policy_settings("maskable_dqn", encoder, embed_dim=64)
    days = make_vec_env(
        lambda: NewDays(fg.make(SPEC, instance=shape, observation=observation)), n_envs=4, seed=0
    )
    model = MaskableDQN(
        policy,
        days,
        policy_kwargs=policy_kwargs,
        learning_rate=1e-3,
        learning_starts=1_000,
        batch_size=64,
        gamma=1.0,
        train_freq=1,
        target_update_interval=1_000,
        exploration_fraction=0.5,
        seed=0,
    )
    return model.learn(steps)


def mean_cost(policy, observation="padded_graph", n_days=100):
    """Mean cost on the same test days for every policy."""
    rng, costs = np.random.default_rng(12345), []
    for seed in range(n_days):
        env = fg.make(SPEC, instance=new_day(rng), observation=observation)
        costs.append(run_episode(env, policy, seed=seed).cost)
    return np.mean(costs)


print(f"{'nearest customer':42}{mean_cost(NearestNeighbor()):.0f}")
for name, observation, encoder in (
    ("padded features, MLP", "padded_graph", "mlp"),
    ("hand-made vector, MLP", hand_made, "mlp"),
    ("with_rivals, attention", plugins.WithRivals, "vrpsd_attention"),
):
    policy = SB3Policy(train(observation, encoder))
    print(f"{'DQN, ' + name:42}{mean_cost(policy, observation):.0f}")

# %% [markdown]
# ## Write your own
#
# - A vector: write a function like `zones` and give it to `fg.vector_observation`.
# - Another column per customer: subclass `fg.ScaledGraphObservation`, as `WithRivals` does.
# - Another network: subclass `fnn.Encoder` and register it, as `VRPSDAttention` does.
# - Something else entirely, such as an image: subclass `fg.ObservationBuilder` and use any network of your RL
#   library.
#
# The encoders work with PPO too: `policy_settings("maskable_ppo", "vrpsd_attention")`. On the command line:
# `fleetgym train my.yaml --observation with_rivals --policy vrpsd_attention --plugins plugins.py`.
