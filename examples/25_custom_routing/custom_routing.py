# %% [markdown]
# # Your own routing decision
#
# With `next_node`, an action is the next stop of a vehicle. Sometimes another list of actions suits the
# problem better. In the VRP with stochastic demands of Dastpak, Errico and Jabali (arXiv 2607.16875), a
# vehicle away from the depot has **two** ways to reach each customer: directly, or through the depot to
# unload first. One decision then replaces two ("go to the depot", "go to the customer").
#
# You write such a decision as a class that **inherits from `NextNode`**, register it, and name it in the
# spec in place of `next_node`: `decide: direct_or_via_depot`. FleetGym masks the actions that are not
# feasible and carries out the chosen one. The template is in `plugins.py`:
#
# ```python
# @fg.register_routing_decision("direct_or_via_depot")
# class DirectOrViaDepot(fg.NextNode):
#     def size(self):
#         return 2 * super().size()                        # how many actions
#
#     def stops(self, action, info, vehicle):              # what an action means now
#         if action < super().size():
#             return super().stops(action, info, vehicle)  # as with next_node: go there
#         ...
#         return (0, customer)                             # through the depot, then go there
# ```

# %%
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent) if "__file__" in globals() else ".")

import plugins  # noqa: F401  (registers the decision)

import fleetgym as fg
from fleetgym.baselines import run_episode
from fleetgym.baselines.protocol import PolicyBase
from fleetgym.data import StochasticGenerator
from fleetgym.testing.validator import validate

# %% [markdown]
# ## The problem
#
# Demands become known on arrival. A vehicle takes what fits, and the rest stays open for any vehicle. A
# vehicle at the depot with nobody to serve may wait, one time unit at a time, for a customer that another
# vehicle could not serve in full. Its time costs 1 per unit, waiting included, and 2 beyond the shift.


# %%
class Square(StochasticGenerator):
    """20 customers around a depot in the middle of a 100 x 100 square, 3 vehicles."""

    def nodes(self, parts, rng):
        """The depot, then the customers."""
        return {"coords": np.vstack([[50.0, 50.0], rng.integers(1, 101, size=(20, 2))])}

    def demands(self, parts, rng):
        """The expected demands."""
        return np.concatenate([[0.0], rng.choice([5.0, 10.0, 15.0], size=20)])

    def fleet(self, parts, rng):
        """Three vehicles of capacity 25."""
        return {"vehicle_types": [{"capacity": 25.0, "count": 3}]}

    def fields(self, parts, rng):
        """The shift."""
        return {"max_route_duration": 220.0}

    def distributions(self, instance, rng):
        """Whole numbers up to 5 away from the expected demand (4 away for 5)."""
        center = {"dist": "discrete_uniform", "center": "demand", "half_width": 5, "floor": 1}
        return {"demand": center}


data = Square().generate(5, seed=0, folder=Path("instances") / "square", overwrite=True)

SPEC = {
    "extends": "SVRP-v1",
    "instance_source": {"type": "files", "paths": [str(data.root)]},
    "network": {"rounding": "none"},
    "fleet": {"sizing": "fixed", "multi_trip": True, "end_route": "while_others_work"},
    "constraints": {"capacity": {}, "route_duration": {"mode": "soft"}},
    "recourse": {"capacity_failure": {"serve": "what_fits", "remainder": "open"}},
    "decisions": {
        "routing": {
            "decide": "direct_or_via_depot",
            "by": "agent",
            "when": "vehicle_free",
            "wait": 1,
            "wait_at": "depot",
        }
    },
    "objective": {"time": 1.0, "idle": 1.0, "overtime": 1.0, "unserved": 1000.0},
}
env = fg.make(SPEC)
obs, info = env.reset(seed=0)
print(f"{env.action_space.n} actions: 21 nodes directly, 21 through the depot, and waiting")

# %% [markdown]
# ## A policy that uses both ways
#
# Go to the nearest customer. But if less than `reserve` is free in the vehicle, unload on the way.


# %%
class UnloadInTime(PolicyBase):
    """The nearest customer, through the depot when the free capacity is below ``reserve``."""

    def __init__(self, reserve):
        super().__init__()
        self.reserve = reserve

    def act(self, obs, info):
        """A customer directly or through the depot, the depot, or waiting."""
        state, mask = self.env.simulator.info, info["action_mask"]
        n = self.env.max_nodes
        van = state.vehicle(info["vehicle"])
        customers = np.flatnonzero(mask[1:n]) + 1
        if not customers.size:
            return mask.size - 1 if mask[-1] else 0  # wait at the depot, or go there
        nearest = int(min(customers, key=lambda i: state.distances[van.node, i]))
        unload = van.capacity - van.load < self.reserve and mask[n + nearest]
        return n + nearest if unload else nearest


for reserve in (0, 5, 10):
    costs, trips = [], 0
    for seed in range(40):
        episode = run_episode(env, UnloadInTime(reserve), seed=seed)
        assert validate(
            env.event_log, env.problem_spec, env.base_instance, scenario=env.scenario
        ).ok
        costs.append(episode.cost)
        trips += sum(r.get("component") == "via_depot" for r in env.event_log.of_kind("decision"))
    print(
        f"reserve {reserve:2d}: mean cost {np.mean(costs):.0f}, {trips / 40:.1f} trips via the depot"
    )

# %% [markdown]
# ## Write your own
#
# Change two methods of the template:
#
# - `size()`: how many actions there are (FleetGym adds the wait action at the end);
# - `stops(action, info, vehicle)`: what each one means now: `(customer,)`, `(0, customer)`, `(0,)` for the
#   depot, or `None` if it is not offered.
#
# For example, "the k-th nearest customer" gives a small action space that does not grow with the number
# of customers.
