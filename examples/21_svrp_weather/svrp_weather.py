# %% [markdown]
# # Demands and travel costs that follow the weather (Iklassov et al.)
#
# **Paper.** Z. Iklassov, I. Sobirov, R. Solozabal and M. Takáč, *Reinforcement Learning for Solving
# Stochastic Vehicle Routing Problem* (2023, arXiv 2311.07708), Sections 4 and 6. This example
# reproduces the problem **setting** with the preset `iklassov2023-svrp`, not the paper's method or
# costs (its tables do not fit the setting it describes; see the preset's notes).
#
# **Problem.** Every customer's demand and every arc's travel cost has a constant part, a part that
# depends on three weather variables, and noise. The agent sees the weather, learns a demand at the
# customer and a cost by driving. A vehicle that runs out delivers what it has, refills at the depot
# and comes back.
#
# | Paper | FleetGym |
# | --- | --- |
# | weather: three variables, uniform on [-1, 1], observed | `weather: {dist: uniform, low: -1, high: 1, size: 3, scope: global, revealed: a_priori}` |
# | value = constant + sum of a_mn w_m w_n + noise | the instance's `affine_context` with `terms: products` |
# | signal ratios A, B, G | the size of the coefficients and the noise, relative to the constant part |
# | demand seen at the customer, cost after driving | `revealed: on_arrival` |
# | partial delivery, then a trip to the depot and back | `capacity_failure: {serve: what_fits, remainder: come_back}` |
# | fill rate: capacity over expected total demand | the instance's fleet |
# | minimize the travel cost | `objective: {time: 1}` |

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

print(inspect.getsource(instances.WeatherVRP))
instances.write_weather("instances")
env = fg.make_preset("iklassov2023-svrp", instances="instances")
assert isinstance(env, fg.FleetGymEnv)

# %% [markdown]
# ## The weather moves everything together
#
# One instance has fixed customers and fixed weather effects; each seed is a day with its own
# weather. Two customers' demands are correlated because they share the weather.

# %%
days, weather = [], np.zeros(3)
for seed in range(500):
    env.reset(seed=seed)
    assert env.scenario is not None
    days.append(env.scenario["demand"][1:])
    weather = env.scenario["context.weather"]
demands = np.array(days)
correlation = np.corrcoef(demands.T)[np.triu_indices(demands.shape[1], 1)]
print("weather of the last day:", weather.round(2))
print("mean demand", demands.mean().round(2), " standard deviation", demands.std().round(2))
print("correlation between customers: from", correlation.min().round(2), "to", end=" ")
print(correlation.max().round(2))

# %% [markdown]
# ## How much the signal matters
#
# The nearest customer first, over 50 days for each of the paper's signal ratios (constant, weather,
# noise). Costs are comparable between rows, not with the paper.

# %%
for signal in ("0.8-0.0-0.2", "0.8-0.2-0.0", "0.6-0.2-0.2", "0.4-0.3-0.3"):
    instances.write_weather("instances", signal=signal)
    env = fg.make_preset("iklassov2023-svrp", instances="instances", signal=signal)
    assert isinstance(env, fg.FleetGymEnv)
    costs, failures = [], []
    for seed in range(50):
        run_episode(env, NearestNeighbor(), seed=seed)
        report = validate(env.event_log, env.problem_spec, env.base_instance, scenario=env.scenario)
        assert report.ok
        costs.append(-report.episode_return)
        failures.append(len(env.event_log.of_kind("failure")))
    print(f"{signal}: travel cost {np.mean(costs):.2f}, route failures {np.mean(failures):.2f}")
