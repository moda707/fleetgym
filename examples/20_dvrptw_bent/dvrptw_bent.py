# %% [markdown]
# # Customers who may call: partially dynamic routing (Bent and Van Hentenryck)
#
# **Paper.** R. W. Bent and P. Van Hentenryck, *Scenario-Based Planning for Partially Dynamic
# Vehicle Routing with Stochastic Customers*, Operations Research 52(6), 2004, Sections 2, 3 and
# 6.1. This example reproduces the problem **setting** with the preset `bent2004-dvrptw`, and its
# greedy algorithm; not the multiple plan and multiple scenario approaches.
#
# **Problem.** The customers are known, but not who will call. Some calls come before the day, some
# during it, with known probabilities. Each call is accepted or rejected at once, and accepted
# customers must be served within their time windows. Serve as many customers as possible.
#
# | Paper | FleetGym |
# | --- | --- |
# | customers of Solomon's RC101, RC102, RC104 | the instances (`instances.py`) |
# | each region calls in period 0, 1 or 2 with known probabilities | the instance's `arrivals: {process: per_customer, ...}` |
# | accept or reject each request when it arrives | `requests: {decide: accept_reject, when: on_release}` |
# | greedy: insert where it costs the least travel, reject if it does not fit | `routing: {decide: insertion, by: {rule: cheapest_insertion}}` |
# | vehicles wait before they leave, never at the customer | `routing: {departure: wait_first}` |
# | vehicles of the offline solution plus two | the instance's fleet |
# | maximize the customers served | `objective: {rejected: 1}` |

# %%
import inspect
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE))  # this folder's instances.py

import instances  # noqa: E402
import numpy as np  # noqa: E402

import fleetgym as fg  # noqa: E402
from fleetgym.baselines import NearestNeighbor, run_episode  # noqa: E402
from fleetgym.testing.validator import validate  # noqa: E402

print(inspect.getsource(instances.BentDays))
sets = instances.write_bent("instances")

# %% [markdown]
# The table of possible calls: one entry per region and period.

# %%
env = fg.make_preset("bent2004-dvrptw", instances="instances")  # RC104, class 4
assert isinstance(env, fg.FleetGymEnv)
env.reset(seed=0)
table = env.base_instance.distributions["arrivals"]
for row in list(
    zip(table["node"], table["start"], table["end"], table["probability"], strict=False)
)[:6]:
    print("region {}: between {:5.1f} and {:5.1f} with probability {}".format(*row))
print("expected calls:", round(sum(table["probability"]), 1))

# %% [markdown]
# ## The greedy algorithm
#
# `NearestNeighbor` accepts every request that still fits, and the routing rule inserts it at the
# least travel cost: the paper's greedy algorithm, except for the first plan of the day (below).

# %%
print("customers not served, mean of 20 days")
for problem in ("RC101", "RC102", "RC104"):
    row = []
    for calls in ("class1", "class2", "class3", "class4"):
        env = fg.make_preset("bent2004-dvrptw", instances="instances", problem=problem, calls=calls)
        assert isinstance(env, fg.FleetGymEnv)
        missed = []
        for seed in range(20):
            run_episode(env, NearestNeighbor(), seed=seed)
            missed.append(len(env.event_log.of_kind("reject")))
        assert validate(
            env.event_log, env.problem_spec, env.base_instance, scenario=env.scenario
        ).ok
        row.append(f"{calls} {np.mean(missed):5.1f}")
    print(problem, "  ".join(row))

# %% [markdown]
# These numbers are higher than the paper's (greedy leaves 4.8 to 31.8 customers unserved, Tables 1
# to 4) for two reasons. The paper plans the requests known before the day by local search, while the
# insertion rule takes them one by one; and it gives each instance the vehicles of its own offline
# solution plus two, while a setting here has the average. With both added
# (`scripts/replicate_bent2004.py`, with PyVRP), greedy leaves 8.7, 9.7, 9.7 and 14.9 customers
# unserved in classes 1 to 4; the paper reports 8.5, 9.3, 9.2 and 15.7.
#
# ## Planning with scenarios
#
# The paper's idea is to plan with sampled future calls. `env.fork(seed)` gives one: the same state,
# with the calls still to come drawn anew. A customer who has been silent for part of a period is
# less likely to call in the rest of it, and the fork knows that. A planner can submit its own routes
# with `env.step_plan(SetPlan(routes))` at each request.

# %%
env = fg.make_preset("bent2004-dvrptw", instances="instances")
assert isinstance(env, fg.FleetGymEnv)
env.reset(seed=0)
while env.epoch is not None and env.epoch.time < 80:  # play greedily until the second period
    env.step(int(env.action_masks()[1]))
assert env.epoch is not None
now = env.epoch.time
later = []
for seed in range(20):
    release = env.fork(seed).problem.instance.extra["_release"]
    later.append(int(np.sum(np.isfinite(release) & (release > now))))
print(f"at time {now:.0f}, calls still to come in 20 sampled futures: {np.mean(later):.1f}", later)
