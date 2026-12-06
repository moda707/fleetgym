# %% [markdown]
# # VRP with a highly variable customer basis and stochastic demands (VRP-VCSD)
#
# **Paper.** M. Dastpak, F. Errico and O. Jabali, *Off-line approximate dynamic programming for the
# vehicle routing problem with a highly variable customer basis and stochastic demands*,
# arXiv:2109.10200. This example reproduces the paper's **problem setting** in FleetGym (not its
# method or results), with the preset `dastpak2022-vcsd`.
#
# **Problem.** Every morning a new set of customers requests a pickup (the paper's motivation is
# donor collection). Each customer has a known expected demand; the actual demand is revealed on
# the first visit. A homogeneous fleet of `m` vehicles with capacity `Q` starts at the depot.
# Deliveries can be split: a vehicle serves what fits and the rest stays open, for the same or
# another vehicle. A vehicle may go back to the depot to empty itself whenever it wants (and must,
# when it is full), and every vehicle must be back by the duration limit `L`. The objective is to
# maximize the expected served demand.
#
# | Paper (Section 3.1, Appendix B.1.1) | FleetGym |
# | --- | --- |
# | a new customer set each day | an instance set; each episode draws one instance |
# | m, Q, L, expected demands, demand distribution | the instance (`instances.py`) |
# | split service: the rest stays open | `recourse: {serve: what_fits, remainder: open}` |
# | reload any time, a full vehicle must | `fleet.multi_trip: true` |
# | end the day only when nothing is reachable | `fleet.end_route: when_nothing_reachable` |
# | duration limit L | `route_duration: {mode: hard}` (value from the instance) |
# | maximize served demand, rewarded on delivery | `objective: {served_demand: -1}` |
# | one vehicle decides at a time (decentralized) | `decisions.routing.when: vehicle_free` |

# %%
import inspect
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE))  # this folder's instances.py

import instances  # noqa: E402
import numpy as np  # noqa: E402

import fleetgym as fg  # noqa: E402
from fleetgym.baselines import NearestNeighbor, PolicyBase, RandomPolicy, run_episode  # noqa: E402
from fleetgym.eval import evaluate, scenario_seeds  # noqa: E402
from fleetgym.testing.validator import validate  # noqa: E402

preset = fg.load_preset("dastpak2022-vcsd")
print(preset.name, "| grid:", dict(preset.grid), "| notes:", *preset.notes, sep="\n  ")

# %% [markdown]
# ## The instances
#
# `instances.py` draws them as the paper's Appendix B.1.1 describes and writes one set per grid
# point (density x capacity), in the folders the preset expects. The seed is recorded in each set.

# %%
print(inspect.getsource(instances.vcsd_instance))
sets = instances.write_vcsd("instances", n_instances=8, seed=0)
print(len(sets), "instance sets:", ", ".join(sets))

# %% [markdown]
# ## One day, step by step
#
# The action is the next node of the vehicle that must decide; node 0 is the depot (a reload during
# the day). A full vehicle has only the depot in its mask. The reward is the demand delivered since
# the previous decision.

# %%
env = fg.make_preset("dastpak2022-vcsd", instances="instances")  # moderate density, Q = 50
obs, info = env.reset(seed=0)
instance = env.base_instance
print(
    instance.n_customers,
    "customers; m =",
    instance.vehicle_types[0]["count"],
    "; L =",
    instance.extra["max_route_duration"],
)
rng = np.random.default_rng(0)
served = 0.0
while True:
    action = int(rng.choice(np.flatnonzero(env.action_masks())))
    obs, reward, terminated, truncated, info = env.step(action)
    served += reward
    if terminated or truncated:
        break
log = env.event_log
print(
    f"served {served:.0f}; splits {len(log.of_kind('failure'))}; reloads {len(log.of_kind('restock'))}"
)
print("valid:", validate(log, env.problem_spec, env.base_instance, scenario=env.scenario).ok)

# %% [markdown]
# ## The paper's 15 instances, with two baselines
#
# Each grid point is the same model on another instance set.

# %%
for point in preset.points():
    env = fg.make_preset("dastpak2022-vcsd", instances="instances", **point)
    served = {
        policy.name: np.mean(
            [run_episode(env, policy, seed=s).costs.get("served_demand", 0.0) for s in range(5)]
        )
        for policy in (RandomPolicy(), NearestNeighbor())
    }
    print(
        f"{point['density']:>9} Q={point['capacity']:2d}: "
        + "  ".join(f"{k} {v:6.1f}" for k, v in served.items())
    )

# %% [markdown]
# ## Write your own policy
#
# A policy is a class with a `name`, an `anticipative` flag (`False` unless it reads the future)
# and two methods: `reset(env)`, called once per episode, and `act(obs, info)`, which returns the
# action. `PolicyBase` provides `reset` and `self.env`. Everything a non-anticipative policy needs
# is in `obs` and `info`:
#
# | Where | What |
# | --- | --- |
# | `info["action_mask"]` | the valid actions; action `i` is node `i`, node 0 is the depot |
# | `info["vehicle"]` | the vehicle that decides now (one at a time) |
# | `obs["nodes"][i, 0:2]` | the coordinates of node `i` |
# | `obs["nodes"][i, 2]` | the demand of customer `i`: expected before its first visit, realized after (what is left, for a customer that was only partly served) |
# | `obs["nodes"][i, 6]` | 1 while customer `i` is open |
# | `obs["nodes"][i, 8]` | 1 once its demand is realized |
# | `obs["vehicle"]` | the deciding vehicle: x, y, free capacity, time, time since it left the depot, at-depot flag |
#
# After ten decisions of the nearest-neighbor policy, the customers visited so far show their
# realized demand instead of the expected one; the others still show the expected demand.

# %%
env = fg.make_preset("dastpak2022-vcsd", instances="instances")
obs, info = env.reset(seed=0)
nearest = NearestNeighbor()
nearest.reset(env)
for _ in range(10):
    obs, reward, terminated, truncated, info = env.step(nearest.act(obs, info))
expected = env.base_instance.demands
for i in range(1, env.base_instance.n_nodes):
    if obs["nodes"][i, 8]:  # realized
        state = "open" if obs["nodes"][i, 6] else "served"
        print(
            f"customer {i:2d}: expected {expected[i]:3.0f}, realized {obs['nodes'][i, 2]:3.0f}, {state}"
        )

# %% [markdown]
# The first policy goes to the valid customer with the largest demand, expected or realized
# (nearest first among equal demands). When no customer is valid (the vehicle is full, or no
# customer can be served within the duration limit), the only valid action is the depot.


# %%
class LargestDemand(PolicyBase):
    """Visit the valid customer with the largest known or expected demand."""

    name = "largest_demand"

    def act(self, obs, info):
        """Largest demand among the valid customers; the depot if there is none."""
        mask = info["action_mask"]
        customers = np.flatnonzero(mask[1:]) + 1  # node 0 is the depot
        if customers.size == 0:
            return int(np.flatnonzero(mask)[0])  # the depot
        demand = obs["nodes"][customers, 2]
        here = obs["vehicle"][0:2]
        distance = np.linalg.norm(obs["nodes"][customers, 0:2] - here, axis=1)
        return int(customers[np.lexsort((distance, -demand))[0]])  # largest demand, then nearest


# %% [markdown]
# A variation weighs the demand against the detour: the most demand per unit of distance.


# %%
class DemandPerDistance(LargestDemand):
    """Visit the valid customer with the most demand per unit of distance."""

    name = "demand_per_distance"

    def act(self, obs, info):
        """Most demand per unit of distance; the depot if no customer is valid."""
        mask = info["action_mask"]
        customers = np.flatnonzero(mask[1:]) + 1
        if customers.size == 0:
            return int(np.flatnonzero(mask)[0])
        demand = obs["nodes"][customers, 2]
        here = obs["vehicle"][0:2]
        distance = np.linalg.norm(obs["nodes"][customers, 0:2] - here, axis=1)
        return int(customers[np.argmax(demand / np.maximum(distance, 1e-9))])


# %% [markdown]
# `evaluate` plays each policy on the same scenarios (seeds), checks every episode with the
# independent validator and summarizes the cost. The cost is minus the served demand.

# %%
seeds = scenario_seeds("vrp-vcsd", "test", 20)
for policy in (RandomPolicy(), NearestNeighbor(), LargestDemand(), DemandPerDistance()):
    result = evaluate(env, policy, seeds)
    print(f"{policy.name:>20}: served {-result.summary.mean_cost:6.1f}")

# %% [markdown]
# ## Train an agent on a fixed-size state
#
# As in the paper, the vehicles decide one at a time: every step is the decision of the vehicle in
# `info["vehicle"]`, and one policy decides for all of them. The paper solves the problem with
# off-line approximate dynamic programming; here two generic deep RL algorithms, MaskablePPO
# (on-policy actor-critic, from `sb3-contrib`) and MaskableDQN (off-policy Q-learning, from
# FleetGym), learn from a state of fixed size. This section needs `fleetgym[sb3]` and
# `fleetgym[viz]` (for the learning curves); example `06_train_agent` explains both algorithms.
#
# The number of customers changes from day to day. The state reserves `MAX_CUSTOMERS` slots, the
# most a day can have (15 active zones with at most 3 customers each at moderate density), and
# fills the unused slots with zeros. The environment pads its observations and actions to
# `max_nodes = MAX_CUSTOMERS + 1` slots (the depot is slot 0), and masks the padding actions.
#
# Training, validation and test days are kept apart: three instance sets, drawn as the paper
# describes. The validation days measure the learning curves; the test days are used only once,
# for the final comparison.

# %%
from pathlib import Path  # noqa: E402

import gymnasium as gym  # noqa: E402

from fleetgym.data import write_instance_set  # noqa: E402

DENSITY, Q = "moderate", 50
COUNTS, _, M, L = instances.DENSITIES[DENSITY]  # customers per zone, fleet size, duration limit
MAX_CUSTOMERS = len(instances.ACTIVE_ZONES) * max(COUNTS)
MAX_NODES = MAX_CUSTOMERS + 1


def write_days(split: str, n_days: int, seed: int) -> None:
    """``n_days`` days at moderate density and Q = 50, in the folder the preset expects."""
    rng = np.random.default_rng(seed)
    days = [instances.vcsd_instance(rng, DENSITY, Q, f"{split}-{k}") for k in range(n_days)]
    folder = Path("instances") / split / f"{DENSITY}-q{Q}"
    write_instance_set(days, folder, name=split, overwrite=True)


write_days("train", 200, seed=1)
write_days("validation", 20, seed=3)
write_days("test", 20, seed=2)


def make_vcsd(split: str):
    """The environment with ``MAX_NODES`` slots on the days of ``split``."""
    return fg.make_preset(
        "dastpak2022-vcsd", instances=Path("instances") / split, density=DENSITY, capacity=Q,
        env_kwargs={"max_nodes": MAX_NODES},
    )  # fmt: skip


print(f"at most {MAX_CUSTOMERS} customers, {M} vehicles, Q = {Q}, L = {L}")

# %% [markdown]
# The state is one vector, built from the observation alone (so it never sees the future). Every
# value is scaled to about [0, 1]. The wrapper's observation is the state and the action mask,
# `{"state": ..., "action_mask": ...}`: MaskableDQN reads the mask from the observation, and
# MaskablePPO from `action_masks()`.
#
# | Block | Size | Features |
# | --- | --- | --- |
# | customers | `MAX_CUSTOMERS` x 7 | x, y, demand left to collect / Q (expected before the visit), demand realized, open, distance from the deciding vehicle / L, distance to the depot / L; zeros for unused slots |
# | deciding vehicle | 5 | x, y, free capacity / Q, time left / L, at the depot |
# | fleet | `M` x 4 | x, y, free capacity / Q, has left the depot |

# %%
CUSTOMER_FEATURES = 7
STATE_SIZE = MAX_CUSTOMERS * CUSTOMER_FEATURES + 5 + M * 4


def encode(obs: dict) -> np.ndarray:
    """The fixed-size state of an observation (padded with zeros)."""
    nodes = obs["nodes"][1:MAX_NODES]  # customer slots, after the depot
    used = obs["node_valid"][1:MAX_NODES, None]
    here, depot = obs["vehicle"][0:2], obs["nodes"][0, 0:2]
    customers = np.column_stack(
        [
            nodes[:, 0:2] / 100.0,
            nodes[:, 2] * nodes[:, 6] / Q,  # 0 once served
            nodes[:, 8],
            nodes[:, 6],
            np.linalg.norm(nodes[:, 0:2] - here, axis=1) / L,
            np.linalg.norm(nodes[:, 0:2] - depot, axis=1) / L,
        ]
    )
    x, y, free, _, elapsed, at_depot = obs["vehicle"]
    vehicle = [x / 100.0, y / 100.0, free / Q, (L - elapsed) / L, at_depot]
    fleet = obs["vehicles"][:M]
    others = np.column_stack([fleet[:, 1:3] / 100.0, fleet[:, 3] / Q, fleet[:, 5]])
    state = np.concatenate([(customers * used).ravel(), vehicle, others.ravel()])
    return state.astype(np.float32)


class FixedSizeState(gym.Wrapper):
    """Observations as `encode` vectors with the action mask, rewards in units of Q."""

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Box(0.0, 2.0, (STATE_SIZE,), np.float32),
                "action_mask": gym.spaces.Box(0, 1, (MAX_NODES,), np.int8),
            }
        )

    def observation(self, obs):
        """The state and the mask."""
        return {"state": encode(obs), "action_mask": obs["action_mask"]}

    def reset(self, *, seed=None, options=None):
        """Reset and encode."""
        obs, info = self.env.reset(seed=seed, options=options)
        return self.observation(obs), info

    def step(self, action):
        """Step, encode, and scale the reward."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self.observation(obs), float(reward) / Q, terminated, truncated, info

    def action_masks(self):
        """The valid actions (MaskablePPO calls this)."""
        return self.env.unwrapped.action_masks()


first, _ = FixedSizeState(make_vcsd("train")).reset(seed=0)
state = first["state"]
slots = state[: MAX_CUSTOMERS * CUSTOMER_FEATURES].reshape(MAX_CUSTOMERS, CUSTOMER_FEATURES)
print(
    f"state of size {state.size}; {int(slots[:, 4].sum())} of {MAX_CUSTOMERS} customer slots used"
)

# %% [markdown]
# Train both algorithms with a progress bar. The action is the next node, as before (`MAX_NODES`
# actions, padding masked). `LearningCurves` records the training logs and validates the policy
# every 1,024 steps on the validation days. These short runs only show the mechanics; a real run
# needs millions of steps and some tuning, and runs this short do not beat the simple policies.

# %%
from sb3_contrib import MaskablePPO  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402

from fleetgym.agents import LearningCurves, MaskableDQN, MaskableDQNPolicy  # noqa: E402

STEPS = 4_096
validation_seeds = scenario_seeds("vrp-vcsd", "validation", 10)


def training_envs():
    """4 monitored copies of the wrapped environment on the training days."""
    return make_vec_env(lambda: FixedSizeState(make_vcsd("train")), n_envs=4, seed=0)


models = {
    "ppo": MaskablePPO(
        "MultiInputPolicy", training_envs(), n_steps=128, batch_size=128, gamma=1.0, seed=0
    ),
    "dqn": MaskableDQN(
        MaskableDQNPolicy,
        training_envs(),
        learning_rate=5e-4,
        buffer_size=20_000,
        learning_starts=500,
        batch_size=64,
        gamma=1.0,
        train_freq=4,
        target_update_interval=250,
        exploration_fraction=0.5,
        seed=0,
    ),
}
curves = {}
for name, model in models.items():
    curves[name] = LearningCurves(
        FixedSizeState(make_vcsd("validation")), validation_seeds, every=1_024
    )
    print(f"training {name}")
    model.learn(STEPS, callback=curves[name], progress_bar=True)

# %% [markdown]
# The learning curves: served demand (the return is in units of Q, hence `return_scale=Q`) and the
# critic loss (PPO: value loss; DQN: TD loss), on training batches and on the validation days.

# %%
from matplotlib.figure import Figure  # noqa: E402

from fleetgym.viz import plot_learning_curves  # noqa: E402

figure = Figure(figsize=(10, 7), layout="constrained")
rows = figure.subplots(2, 2)
for row, name in zip(rows, models, strict=True):
    plot_learning_curves(
        curves[name].curves, title=name, return_label="served demand", return_scale=Q, axes=row
    )
Path("runs").mkdir(exist_ok=True)
figure.savefig("runs/vcsd_learning_curves.png")
figure  # noqa: B018  (a notebook shows the figure here)

# %% [markdown]
# To evaluate a trained network like any other policy, wrap it: encode the observation, then pick
# the best valid action.


# %%
class FixedSizeAgent(PolicyBase):
    """A trained MaskablePPO or MaskableDQN model on the fixed-size state."""

    def __init__(self, model, name: str):
        super().__init__()
        self.model = model
        self.name = name

    def act(self, obs, info):
        """The best valid action of the network."""
        state = {"state": encode(obs), "action_mask": info["action_mask"].astype(np.int8)}
        if isinstance(self.model, MaskablePPO):
            action, _ = self.model.predict(
                state, deterministic=True, action_masks=info["action_mask"]
            )
        else:
            action, _ = self.model.predict(state, deterministic=True)
        return int(action)


test_env = make_vcsd("test")
seeds = scenario_seeds("vrp-vcsd", "test", 20)
agents = [FixedSizeAgent(model, name) for name, model in models.items()]
for policy in (NearestNeighbor(), LargestDemand(), *agents):
    result = evaluate(test_env, policy, seeds)
    print(f"{policy.name:>15}: served {-result.summary.mean_cost:6.1f} on the test days")
