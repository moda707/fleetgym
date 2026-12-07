# %% [markdown]
# # A trained routing policy as a cost oracle
#
# Some problems have a decision *before* the routing. With **outsourcing**, a company first chooses which
# customers its own vehicle serves and which go to a third party, then routes its vehicle under random
# demands. That first decision is not a routing decision, so it is not part of FleetGym. But it needs one
# thing FleetGym can give: **what does it cost to route a given set of customers?**
#
# 1. Train a routing policy with FleetGym, on many different sets of customers.
# 2. Use it outside as an oracle: the value of the first state estimates the routing cost of a set.
# 3. Let any search choose the set. Here it is an iterated local search (ILS).
#
# The training never sees the outsourcing, and the search never simulates a route. Needs `fleetgym[sb3]`.

# %%
import itertools
import time

import gymnasium as gym
import numpy as np
from stable_baselines3.common.env_util import make_vec_env

import fleetgym as fg
from fleetgym.agents import MaskableDQN, MaskableDQNPolicy
from fleetgym.data import Instance

# %% [markdown]
# ## 1. The routing problem
#
# Ten known customers; each day only some of them need a visit. Demands are Poisson and become known on
# arrival. One vehicle of capacity 10 may go back to the depot to reload whenever it wants. An
# **instance** is one set of customers.

# %%
N, CAPACITY = 10, 10.0
rng = np.random.default_rng(7)
SITES = np.vstack([[50.0, 50.0], rng.uniform(0, 100, size=(N, 2))])
MEAN_DEMAND = np.concatenate([[0.0], rng.integers(1, 6, size=N)])


def instance_of(customers) -> Instance:
    """The routing instance of a set of customers (numbers 1 to N)."""
    nodes = [0, *sorted(customers)]
    return Instance(
        name="-".join(map(str, nodes)),
        source="examples/24",
        demands=MEAN_DEMAND[nodes],
        coords=SITES[nodes],
        vehicle_types=({"capacity": CAPACITY, "count": 1},),
    )


ROUTING = {
    "extends": "SVRP-v1",
    "network": {"rounding": "none"},
    "fleet": {"sizing": "fixed", "multi_trip": True, "end_route": "when_nothing_reachable"},
    "uncertainty": {
        "demand": {"dist": "poisson", "mean": "from_instance", "revealed": "on_arrival"}
    },
    "decisions": {"routing": {"decide": "next_node", "by": "agent", "when": "vehicle_free"}},
    "objective": {"distance": 1.0, "unserved": 1000.0},
}

# %% [markdown]
# The network needs inputs of a fixed size for sets of any size. This wrapper gives every customer its
# own place in the state and its own action, whether or not it is in today's set. Each episode draws a
# new random set, so the policy learns to route all of them.


# %%
class AnySet(gym.Env):
    """Routes a random set of customers, or the one given in ``options["customers"]``."""

    def __init__(self):
        self.env = fg.make(ROUTING, instance=instance_of(range(1, N + 1)))
        self.action_space = gym.spaces.Discrete(N + 1)  # a customer, or 0: the depot
        self.observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Box(0, 1, (2 * N + 2,), np.float32),
                "action_mask": gym.spaces.Box(0, 1, (N + 1,), np.int8),
            }
        )

    def view(self, obs):
        """Who still needs a visit, where the vehicle is, its free capacity; and the valid actions."""
        waiting, position = np.zeros(N + 1), np.zeros(N + 1)
        waiting[self.numbers] = obs["nodes"][: len(self.numbers), 6]
        position[self.numbers[self.env.simulator.info.vehicle(0).node]] = 1
        mask = np.zeros(N + 1, dtype=np.int8)
        mask[self.numbers] = obs["action_mask"][: len(self.numbers)]
        free = obs["vehicle"][2] / CAPACITY
        state = np.concatenate([waiting[1:], position, [free]]).astype(np.float32)
        return {"state": state, "action_mask": mask}

    def reset(self, *, seed=None, options=None):
        """A new day."""
        super().reset(seed=seed)
        customers = (options or {}).get("customers")
        if customers is None:
            size = self.np_random.integers(1, N + 1)
            customers = self.np_random.choice(N, size=size, replace=False) + 1
        self.numbers = np.array([0, *sorted(customers)])  # the customer number of each node
        demand_seed = int(self.np_random.integers(2**31))
        options = {"instance": instance_of(customers)}
        obs, info = self.env.reset(seed=demand_seed, options=options)
        return self.view(obs), info

    def step(self, action):
        """Drive to a customer or the depot; the reward is in hundreds."""
        node = int(np.flatnonzero(self.numbers == action)[0])
        obs, reward, terminated, truncated, info = self.env.step(node)
        return self.view(obs), float(reward) / 100, terminated, truncated, info


# %% [markdown]
# ## 2. Train the routing policy
#
# About half a minute. `gamma=1.0` matters here: the value of a state is then the expected cost of the
# rest of the day, without discounting.

# %%
model = MaskableDQN(
    MaskableDQNPolicy,
    make_vec_env(AnySet, n_envs=4, seed=0),
    learning_rate=1e-3,
    buffer_size=50_000,
    learning_starts=1_000,
    batch_size=128,
    gamma=1.0,
    train_freq=1,
    target_update_interval=500,
    exploration_fraction=0.4,
    policy_kwargs={"net_arch": [128, 128]},
    seed=0,
)
model.learn(20_000)

# %% [markdown]
# ## 3. The oracle
#
# `model.state_value(obs)` is the return the network expects from a state on. At the first state of a day
# that is minus the routing cost of the whole set. No route is simulated.

# %%
env = AnySet()


def routing_cost(customers) -> float:
    """The oracle: the expected distance to route ``customers``, estimated by the DQN."""
    if not customers:
        return 0.0
    obs, _ = env.reset(seed=0, options={"customers": customers})
    return -100 * model.state_value(obs)


def simulated_cost(customers, days=200) -> float:
    """The same cost, measured: the mean distance of the policy over many days."""
    total = 0.0
    for seed in range(days if customers else 0):
        obs, _ = env.reset(seed=seed, options={"customers": customers})
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, _, _ = env.step(int(action))
            total -= 100 * reward
    return total / days


# %% [markdown]
# Check the oracle before you trust it: compare it with simulation on random sets.

# %%
draws = np.random.default_rng(1)
sets = [
    frozenset((draws.choice(N, draws.integers(1, N + 1), replace=False) + 1).tolist())
    for _ in range(20)
]
start = time.perf_counter()
estimates = np.array([routing_cost(s) for s in sets])
oracle_time = time.perf_counter() - start
start = time.perf_counter()
measured = np.array([simulated_cost(s, days=100) for s in sets])
simulation_time = time.perf_counter() - start
print(f"correlation {np.corrcoef(estimates, measured)[0, 1]:.3f}")
print(f"mean cost: oracle {estimates.mean():.0f}, simulation {measured.mean():.0f}")
print(f"the oracle is {simulation_time / oracle_time:.0f} times faster than 100 simulated days")

# %% [markdown]
# ## 4. Outside FleetGym: which customers to outsource
#
# The search below knows nothing about vehicles or demands. It only asks the oracle. A third party takes
# any customer for 40.

# %%
PRICE = 40.0
CUSTOMERS = frozenset(range(1, N + 1))
asked: dict[frozenset, float] = {}


def total_cost(routed) -> float:
    """Routing (from the oracle, remembered) plus outsourcing."""
    if routed not in asked:
        asked[routed] = routing_cost(routed)
    return asked[routed] + PRICE * len(CUSTOMERS - routed)


def improve(routed):
    """Move single customers in or out while that helps."""
    better = True
    while better:
        best = min((routed ^ {c} for c in CUSTOMERS), key=total_cost)
        better = total_cost(best) < total_cost(routed)
        routed = best if better else routed
    return routed


def iterated_local_search(iterations=10, seed=0):
    """Improve, shake three customers, improve again; keep the best set."""
    shake = np.random.default_rng(seed)
    best = improve(CUSTOMERS)
    for _ in range(iterations):
        moved = frozenset((shake.choice(N, 3, replace=False) + 1).tolist())
        best = min(best, improve(best ^ moved), key=total_cost)
    return best


chosen = iterated_local_search()
print(f"routed {sorted(chosen)}, outsourced {sorted(CUSTOMERS - chosen)}")
print(f"sets priced by the oracle: {len(asked)} of {2**N}")

# %% [markdown]
# With ten customers every set can be priced, which tells how good the search is. And the result is
# confirmed by simulating the routing policy on the chosen set.

# %%
every_set = (frozenset(s) for k in range(N + 1) for s in itertools.combinations(CUSTOMERS, k))
best = min(every_set, key=total_cost)
print(f"the search found the best set for the oracle: {total_cost(chosen) == total_cost(best)}")
for name, routed in (("route everyone", CUSTOMERS), ("after the search", chosen)):
    outsourcing = PRICE * len(CUSTOMERS - routed)
    distance = simulated_cost(routed)
    print(
        f"{name:>16}: distance {distance:.0f} + outsourcing {outsourcing:.0f}"
        f" = {distance + outsourcing:.0f} (oracle: {total_cost(routed):.0f})"
    )

# %% [markdown]
# The same oracle fits any method that needs the routing cost of a set: a local search, branch and bound,
# districting, pricing a new customer. Two things to keep in mind:
#
# - The oracle prices *your policy*, not the best possible routing.
# - It is only reliable for sets like those it was trained on. Train on the sizes and places you will
#   ask about, and check it by simulation as above.
