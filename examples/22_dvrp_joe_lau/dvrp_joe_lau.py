# %% [markdown]
# # Planned routes that change during the day (Joe and Lau)
#
# **Paper.** W. Joe and H. C. Lau, *Deep Reinforcement Learning Approach to Solve Dynamic Vehicle
# Routing Problem with Stochastic Customers*, ICAPS 2020. This example reproduces the **structure**
# of the problem with the preset `joelau2020-dvrpsc`. The paper's data are not public, so the days
# are synthetic and the costs cannot be compared with the paper's.
#
# **Problem.** Two vehicles start the day on planned routes. New orders come during the day from
# known locations. Each order is given to a vehicle at once and stays with it, because its goods are
# loaded there; that vehicle's remaining route may be re-sequenced. Late deliveries are penalized, and
# nothing is delivered during lunch. Minimize travel, waiting and lateness.
#
# | Paper | FleetGym |
# | --- | --- |
# | initial routes of the vehicles | instance fields `plan_vehicle`, `plan_order` |
# | 48 locations, of which some have an order at the start | instance field `initial_customers` |
# | new orders: Poisson, at locations by historical frequency | the instance's `arrivals` and `request.location: {dist: nodes, weights: ...}` |
# | soft windows, hard lunch hour | `time_windows: {mode: soft, breaks: from_instance}` |
# | give the order to a vehicle; no swaps between vehicles | `requests: {decide: assign}`, `commitment: vehicle` |
# | route-based action: that vehicle's new remaining route | `env.step_plan(SetPlan(routes))` |
# | travel + waiting + penalty | `objective: {time: 1, waiting: 1, lateness: 1}` |

# %%
import inspect
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE))  # this folder's instances.py

import instances  # noqa: E402
import numpy as np  # noqa: E402

import fleetgym as fg  # noqa: E402
from fleetgym.sim.decisions import SetPlan  # noqa: E402
from fleetgym.testing.validator import validate  # noqa: E402

print(inspect.getsource(instances.PlannedDays))
instances.write_days("instances")
env = fg.make_preset("joelau2020-dvrpsc", instances="instances")  # 70% of the orders are new
assert isinstance(env, fg.FleetGymEnv)
env.reset(seed=0)
info = env.simulator.info
for v in range(info.n_vehicles):
    print(f"vehicle {v}: driving to {info.committed(v)}, then {info.plan(v)}")

# %% [markdown]
# ## The myopic policy
#
# For each vehicle: insert the order where the route's cost grows least, then improve the route by
# 2-opt (reversing parts of it). Give the order to the vehicle whose cost grows least. The paper's
# policy searches routes by simulated annealing and adds a learned value of the state after the
# decision; a value function would go into `change` below.


# %%
def route_cost(info, vehicle: int, route: list[int]) -> float:
    """Travel, waiting and lateness of ``route`` after the vehicle's committed stop."""
    state, committed = info.vehicle(vehicle), info.committed(vehicle)
    node, time, cost = state.node, max(state.time, info.time), 0.0
    if committed:  # on its way there, or serving: the route goes on when that service ends
        start = info.service_start(np.array([node]), np.array([state.time]))[0]
        time = start + info.service_times[node]
    for stop in [*route, 0]:
        arrival = time + info.travel_times[node, stop]
        start = (
            arrival if stop == 0 else info.service_start(np.array([stop]), np.array([arrival]))[0]
        )
        cost += start - time + max(0.0, start - info.time_windows[stop, 1])
        node, time = stop, start + info.service_times[stop]
    return cost


def two_opt(info, vehicle: int, route: list[int]) -> list[int]:
    """Reverse parts of the route while that lowers its cost."""
    best, cost = route, route_cost(info, vehicle, route)
    improved = True
    while improved:
        improved = False
        for i in range(len(route)):
            for j in range(i + 2, len(route) + 1):
                new = best[:i] + best[i:j][::-1] + best[j:]
                new_cost = route_cost(info, vehicle, new)
                if new_cost < cost - 1e-9:
                    best, cost, improved = new, new_cost, True
    return best


def replan(env: fg.FleetGymEnv, resequence: bool) -> SetPlan:
    """The fleet's plans with the new order on the vehicle whose cost grows least."""
    info, epoch = env.simulator.info, env.epoch
    assert epoch is not None
    order = epoch.node
    plans = [list(info.plan(v)) for v in range(info.n_vehicles)]
    options = []
    for v, plan in enumerate(plans):
        inserted = [[*plan[:i], order, *plan[i:]] for i in range(len(plan) + 1)]
        route = min(inserted, key=lambda r: route_cost(info, v, r))
        if resequence:
            route = two_opt(info, v, route)
        change = route_cost(info, v, route) - route_cost(info, v, plan)
        options.append((change, v, route))
    _, v, route = min(options)
    plans[v] = route
    return SetPlan(tuple(map(tuple, plans)))


# %% [markdown]
# Mean cost of 50 days: the built-in rule (least extra travel, blind to lateness), the best insertion
# by the whole cost, and re-sequencing the route as well.

# %%
policies = {
    "built-in insertion": None,
    "best insertion by cost": False,
    "insertion and 2-opt": True,
}
for dod in (0.3, 0.5, 0.7):
    env = fg.make_preset("joelau2020-dvrpsc", instances="instances", dod=dod)
    assert isinstance(env, fg.FleetGymEnv)
    row = []
    for name, resequence in policies.items():
        costs = []
        for seed in range(50):
            env.reset(seed=seed)
            while env.epoch is not None:
                if resequence is None:
                    assert env.epoch.node is not None
                    found = env.simulator.insertion(env.epoch.node)  # type: ignore[attr-defined]
                    env.step(found.vehicle)
                else:
                    env.step_plan(replan(env, resequence))
            report = validate(
                env.event_log, env.problem_spec, env.base_instance, scenario=env.scenario
            )
            assert report.ok
            costs.append(-report.episode_return)
        row.append(f"{name} {np.mean(costs):6.0f}")
    print(f"degree of dynamism {dod}:", "  ".join(row))
