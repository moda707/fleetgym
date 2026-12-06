# %% [markdown]
# # Your own decision layers
#
# FleetGym's decisions are about routing. Some problems add a selection of another kind that the
# routing depends on:
#
# - **same-day delivery**: which parcels a van loads before each trip;
# - **outsourcing**: which customers a third party serves, chosen before the day starts.
#
# You write such a decision as a **layer**: a class that says when it is due, what can be chosen, what
# the choice changes and which routing actions remain. FleetGym combines it with the routing: one
# agent, one action space, one reward. The layers are in `plugins.py`, next to this file.

# %%
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent) if "__file__" in globals() else ".")

import plugins

import fleetgym as fg
from fleetgym.baselines import NearestNeighbor, run_episode
from fleetgym.baselines.protocol import PolicyBase
from fleetgym.data import DynamicGenerator
from fleetgym.testing.validator import validate

# %% [markdown]
# ## Same-day delivery
#
# Two vans, orders during the day, one hour to deliver each. The goods are at the depot: a van must
# be there after the order to load it, and the van that loads a parcel delivers it.


# %%
class Orders(DynamicGenerator):
    """A depot in the middle of 30 addresses, up to 25 minutes away; one order every 8 minutes."""

    def nodes(self, parts, rng):
        """The depot, then the addresses."""
        return {"coords": np.vstack([[0.0, 0.0], rng.uniform(-18, 18, size=(30, 2))])}

    def demands(self, parts, rng):
        """One parcel per order."""
        return np.concatenate([[0.0], np.ones(30)])

    def fleet(self, parts, rng):
        """Two vans for six parcels."""
        return {"vehicle_types": [{"capacity": 6.0, "count": 2}]}

    def time_windows(self, parts, rng):
        """The depot closes at 300."""
        return np.tile([0.0, 300.0], (31, 1))

    def fields(self, parts, rng):
        """No order after 240."""
        return {"cutoff": 240.0}

    def dynamics(self, instance, rng):
        """Orders from random addresses, to deliver within the hour."""
        return {
            "arrivals": {"process": "poisson", "rate": 0.125},
            "request.time_window_width": {"dist": "fixed", "value": 60.0},
        }


days = Orders().generate(3, seed=0, folder=Path("instances") / "orders", overwrite=True)

SAME_DAY = {
    "extends": "DVRP-v1",
    "instance_source": {"type": "files", "paths": [str(days.root)]},
    "network": {"type": "euclidean", "rounding": "none"},
    "fleet": {"sizing": "fixed", "multi_trip": True},
    "constraints": {"time_windows": {"mode": "hard"}, "max_waits": {"max": 6}},
    "dynamics": {
        "initial_requests": "none",
        "max_requests": 80,
        "request_class": {"location": {"dist": "nodes"}},
    },
    "decisions": {
        "requests": None,
        "layers": {"loading": {"by": "agent"}},
        "routing": {"decide": "next_node", "by": "agent", "when": "vehicle_free", "wait": 5},
    },
    "objective": {"served_demand": -1.0},
}
env = fg.make(SAME_DAY)
obs, info = env.reset(seed=1)

# %% [markdown]
# `wait: 5` makes waiting one action: "5 more minutes, then decide again". `max_waits` (a constraint
# in `plugins.py`) allows at most six in a row while there is something to load.
#
# Below, a policy for both kinds of decisions. `info["epoch_kind"]` says which one is asked. It waits
# until two parcels can go together or one is urgent, loads what fits, and drives to the most urgent
# parcel on board.


# %%
class LoadAndDrive(PolicyBase):
    """Wait for company, load the most urgent parcels, deliver them by deadline."""

    name = "load_and_drive"

    def act(self, obs, info):
        """One decision: a parcel to load (0: done), or the next stop."""
        state = self.env.simulator.info  # what is known now
        valid = np.flatnonzero(info["action_mask"])
        parcels = valid[(valid > 0) & (valid < state.n_nodes)]
        deadline = state.time_windows[:, 1]
        if info["epoch_kind"] == "loading":
            mine = plugins.on_board(state.layer("loading"), state, info["vehicle"])
            urgent = parcels.size and deadline[parcels].min() - info["time"] < 40
            if not parcels.size or (not mine and parcels.size < 2 and not urgent):
                return 0
            return int(min(parcels, key=lambda i: deadline[i]))
        if parcels.size:
            return int(min(parcels, key=lambda i: deadline[i]))
        wait = env.action_space.n - 1
        return wait if info["action_mask"][wait] else 0


def describe(env, count=14):
    """The first decisions and trips of an episode, from its event log."""
    for row in env.event_log.rows:
        vehicle, time = row.get("vehicle"), row.get("time")
        if row["kind"] == "layer":
            what = f"loads {row['action']}" if row["action"] else "is done loading"
            print(f"{time:6.1f}  van {vehicle} {what}")
        elif row["kind"] == "depart":
            print(f"{time:6.1f}  van {vehicle} leaves {row['from_node']} for {row['node']}")
        else:
            continue
        count -= 1
        if not count:
            return


run_episode(env, LoadAndDrive(), seed=1)
describe(env)

# %% [markdown]
# ## Let a rule load, so that the agent only routes
#
# With `by: {rule: ...}` a heuristic decides the layer. Routing policies, trained or not, then work
# unchanged.

# %%
by_rule = fg.make(SAME_DAY, overrides=["decisions.layers.loading.by={rule: earliest_deadline}"])


def delivered(env, policy):
    """The share of the orders of ten days that arrived in time; every episode is validated."""
    served = orders = 0
    for seed in range(10):
        run_episode(env, policy, seed=seed)
        assert validate(
            env.event_log, env.problem_spec, env.base_instance, scenario=env.scenario
        ).ok
        served += len(env.event_log.of_kind("service_start"))
        orders += len(env.event_log.of_kind("request"))
    return served / orders


print(f"one policy loads and routes:  {delivered(env, LoadAndDrive()):.0%} delivered")
print(f"a rule loads, nearest routes: {delivered(by_rule, NearestNeighbor()):.0%} delivered")

# %% [markdown]
# ## Check your own rule
#
# The validator checks the physics of every episode, but it cannot know your layer's rule. The event
# log has every layer decision, so the rule is checked in a few lines.

# %%
run_episode(env, LoadAndDrive(), seed=1)
released = {row["node"]: row["time"] for row in env.event_log.of_kind("request")}
van = {}
for row in env.event_log.rows:
    if row["kind"] == "layer" and row["action"]:
        assert row["action"] not in van  # on one van only
        assert released[row["action"]] <= row["time"]  # after the order
        van[row["action"]] = row["vehicle"]
    if row["kind"] == "service_start":
        assert van[row["node"]] == row["vehicle"]  # delivered by the van that loaded it
print(f"{len(van)} parcels checked")

# %% [markdown]
# ## Outsourcing before the day starts
#
# A layer with `when: start_of_day` is asked once, before any vehicle moves. Here the agent picks the
# customers a third party serves. The layer returns `fg.OutsourceRequest(customer)`; FleetGym closes
# the request and charges the cost given by the `outsourcing` constraint.

# %%
outsourcing = fg.make(
    {
        "extends": "SVRP-v1",
        "instance_source": {"type": "files", "paths": [str(days.root)]},
        "network": {"type": "euclidean", "rounding": "none"},
        "fleet": {"sizing": "fixed"},
        "constraints": {"outsourcing": {"cost": "per_customer", "value": 10.0}},
        "uncertainty": {"demand": {"dist": "poisson", "mean": "from_instance"}},
        "decisions": {
            "layers": {"outsource": {"by": "agent", "when": "start_of_day"}},
            "routing": {"decide": "next_node", "by": "agent", "when": "vehicle_free"},
        },
        "objective": {"distance": 1.0, "outsourcing": 1.0, "unserved": 100.0},
    }
)


class OutsourceFarthest(NearestNeighbor):
    """Outsource the ``count`` customers farthest from the depot, then drive to the nearest one."""

    def __init__(self, count):
        super().__init__()
        self.count = count

    def act(self, obs, info):
        """The farthest customer while some are left to outsource, then the nearest stop."""
        if info["epoch_kind"] != "outsource":
            return super().act(obs, info)
        state = self.env.simulator.info
        if np.sum(~state.pending()[1:]) >= self.count:
            return 0
        customers = np.flatnonzero(info["action_mask"][1:]) + 1
        return int(max(customers, key=lambda i: state.distances[0, i]))


for count in (0, 5, 10, 20):
    episodes = [run_episode(outsourcing, OutsourceFarthest(count), seed=s) for s in range(20)]
    print(f"{count:2d} outsourced: mean cost {np.mean([e.cost for e in episodes]):.0f}")
