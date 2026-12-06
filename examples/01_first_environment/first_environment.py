# %% [markdown]
# # Your first FleetGym environment
#
# A FleetGym problem has two parts: the **model** (a registered family such as `CVRP-v1`) says
# what exists and how it behaves; the **instance** carries every number (customers, demands, the
# vehicle capacity). FleetGym ships no instances, so this notebook writes a few first, in the
# FleetGym format with a generator class, then makes an environment, steps it with valid actions,
# and re-checks the episode with the independent validator.

# %%
from pathlib import Path

import numpy as np

import fleetgym as fg
from fleetgym.data import DeterministicGenerator, read_instance
from fleetgym.testing.validator import validate

# %% [markdown]
# ## 1. Instances
#
# An instance is data checked against an instance schema (`fleetgym/core/1` here): nodes (depot
# first) with coordinates and demands, and the vehicle types. Instances are produced by a
# generator: a class with one method (a hook) per part of the instance. `DeterministicGenerator`
# asks for the nodes, the demands and the fleet; each hook draws from its own random stream, so
# changing one hook leaves the others' draws unchanged. Your own data would be read in `read`
# instead.


# %%
class UniformSquare(DeterministicGenerator):
    """Customers uniform in a 100 x 100 square, depot in the middle, demands 1..9."""

    def __init__(self, customers: int = 20, capacity: float = 50.0) -> None:
        self.customers, self.capacity = customers, capacity

    def nodes(self, parts, rng):
        """The depot, then the customers."""
        return {"coords": np.vstack([[50.0, 50.0], rng.uniform(0, 100, (self.customers, 2))])}

    def demands(self, parts, rng):
        """0 at the depot, 1..9 at the customers."""
        return np.concatenate([[0.0], rng.integers(1, 10, size=self.customers)])

    def fleet(self, parts, rng):
        """As many vehicles of this capacity as needed."""
        return {"vehicle_types": [{"capacity": self.capacity}]}


folder = Path("instances") / "cvrp"
data = UniformSquare().generate(5, seed=0, folder=folder, name="first instances", overwrite=True)
print(len(data), "instances in", data.root, "; schema", data.schema)
print(read_instance(data.paths[0]))

# %% [markdown]
# ## 2. An environment
#
# The model plus the instances. Each episode draws one instance from the set; the seed fixes
# which, and every random draw.

# %%
env = fg.make(
    {"extends": "CVRP-v1", "instance_source": {"type": "files", "paths": [str(data.root)]}}
)
obs, info = env.reset(seed=0)
print("observation keys:", sorted(obs))
print("valid actions now:", np.flatnonzero(info["action_mask"]))

# %% [markdown]
# Play a random valid next node until the episode ends. The reward is minus the cost of each step.

# %%
rng = np.random.default_rng(0)
total = 0.0
while True:
    action = int(rng.choice(np.flatnonzero(env.action_masks())))
    obs, reward, terminated, truncated, info = env.step(action)
    total += float(reward)
    if terminated or truncated:
        break
print("episode return:", total)
print("cost by component:", env.simulator.state.total_costs)

# %% [markdown]
# Every episode can be re-checked independently from its event log.

# %%
report = validate(env.event_log, env.problem_spec, env.base_instance, scenario=env.scenario)
print("valid:", report.ok)
