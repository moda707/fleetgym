# %% [markdown]
# # Dispatch waves: the EURO Meets NeurIPS 2022 competition (Kool et al.)
#
# **Paper.** W. Kool et al., *The EURO Meets NeurIPS 2022 Vehicle Routing Competition*, PMLR 220
# (2023), Sections 2 and 3. This example reproduces the problem **setting** of the dynamic track
# with the preset `kool2023-euro-dvrptw`.
#
# **Problem.** Orders arrive in hourly batches. Once an hour the planner decides which orders leave
# now; the others wait, unless they could no longer be served after the next dispatch (*must-go*).
# Dispatched routes are fixed. Minimize the total driving duration.
#
# | Official environment | FleetGym |
# | --- | --- |
# | asymmetric road durations, capacity, hard windows, free waiting | `network: {type: matrix}`, `capacity`, `time_windows: {mode: hard}` |
# | 100 candidate orders per hour | the instance's `arrivals: {process: batch, per_period: 100, period: 3600}` |
# | location, window, demand, service time each from a random customer | `request_class: {sample: rows, fields: independent}` |
# | orders no vehicle could serve are filtered out | `infeasible: drop` |
# | each hour: choose the orders that leave; must-go orders are forced | `routing: {decide: dispatch, when: periodic, period: 3600}` |
# | dispatched routes are final | `commitment: route` |
# | driving duration | `objective: {time: 1}` |
#
# With the same orders and routes, FleetGym gives the official environment's must-go orders and
# costs exactly; a test replays recorded runs of the official baselines.

# %%
import inspect
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE))  # this folder's instances.py

import instances  # noqa: E402
import numpy as np  # noqa: E402

import fleetgym as fg  # noqa: E402
from fleetgym.testing.validator import validate  # noqa: E402

print(inspect.getsource(instances.EuroDays))
instances.write_euro("instances", ["ORTEC-VRPTW-ASYM-00c5356f-d1-n258-k12"])
env = fg.make_preset("kool2023-euro-dvrptw", instances="instances")
assert isinstance(env, fg.FleetGymEnv)

# %% [markdown]
# ## Which orders leave now?
#
# The competition's three simplest strategies: **greedy** sends every order at once, **lazy** only
# the must-go orders, **random** the must-go orders and each other order with probability 1/2. The
# action is a 0/1 choice per order; its mask comes in pairs (may stay, may go). FleetGym builds the
# routes of the chosen orders by cheapest insertion, one order at a time and without improvement.
# That is far from the competition's solver (HGS): on one day with identical orders, sending
# everything costs 621,018 s here and 297,245 s with HGS. Compare strategies with each other, not
# with published costs; a planner submits better routes with `env.step_plan(SetPlan(routes))`.


# %%
def choose(strategy: str, env: fg.FleetGymEnv, rng: np.random.Generator) -> np.ndarray:
    """The orders that leave now: every order that may, only those that must, or a coin flip."""
    may_stay, may_go = env.action_masks().reshape(-1, 2).T
    if strategy == "greedy":
        return may_go.astype(np.int8)
    must_go = may_go & ~may_stay
    if strategy == "lazy":
        return must_go.astype(np.int8)
    return (must_go | (may_go & (rng.random(may_go.size) < 0.5))).astype(np.int8)


for strategy in ("greedy", "lazy", "random"):
    costs = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        env.reset(seed=seed)
        done = False
        while not done:
            *_, done, _, info = env.step(choose(strategy, env, rng))
        report = validate(env.event_log, env.problem_spec, env.base_instance, scenario=env.scenario)
        assert report.ok
        costs.append(-report.episode_return)
    print(f"{strategy:7} mean driving duration {np.mean(costs):9.0f} s")
