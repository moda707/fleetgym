# FleetGym

[![CI](https://github.com/moda707/fleetgym/actions/workflows/ci.yml/badge.svg)](https://github.com/moda707/fleetgym/actions/workflows/ci.yml)
[![Docs](https://readthedocs.org/projects/fleetgym/badge/?version=latest)](https://fleetgym.readthedocs.io/en/latest/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/moda707/fleetgym/blob/main/LICENSE)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue)

**A playground for reinforcement learning on stochastic and dynamic vehicle routing problems.**

Everyone who applies RL to vehicle routing writes the same things first: a simulator, the valid actions, the state, the
training loop, heuristics to compare with. FleetGym does that part. You bring the problem and the idea you want to test.

| You write | FleetGym does |
| --- | --- |
| **The problem**, in a short YAML file: fleet, constraints, what is random and when it is revealed, decisions, cost | the simulation, the valid actions, the costs |
| **The instances**: your data, or a generator class (FleetGym writes the template and checks the result) | a new random day every episode, the same days for every policy |
| **Your idea**: actions, state, network, reward or algorithm. Change one and keep the defaults for the rest | training with PPO and DQN, validation, the best network, checkpoints |
| **Your policy** | a table against heuristics and re-optimization, with every episode checked by an independent validator |

## A complete project

The problem, `problem.yaml`: demands are random and seen on arrival, and what does not fit stays open for any vehicle.

```yaml
extends: SVRP-v1
network: {rounding: none}
fleet: {sizing: fixed, multi_trip: true, end_route: when_nothing_reachable}
uncertainty:
  demand: {revealed: on_arrival}
recourse:
  capacity_failure: {serve: what_fits, remainder: open}
decisions:
  routing: {decide: next_node, by: agent, when: vehicle_free}
objective: {distance: 1.0, unserved: 1000.0}
```

The instances. `fleetgym template problem.yaml --out my_instances.py` writes a class with exactly the methods this
problem needs. You fill them in, and `check_instances` tells you if anything is missing.

The study:

```python
from my_instances import MyInstances

from fleetgym.agents import MaskableDQN, SB3Policy, ScenarioEval, make_sb3_vec, policy_settings
from fleetgym.baselines import CheapestInsertion, NearestNeighbor
from fleetgym.eval import compare_policies
from fleetgym.testing.instance_checker import check_instances

print(check_instances("problem.yaml", MyInstances()))

days = make_sb3_vec("problem.yaml", n_envs=8, instances=MyInstances(),
                    observation="scaled_graph", train_reward=0.01)
policy, policy_kwargs = policy_settings("maskable_dqn", "gat")      # or a network of your own
model = MaskableDQN(policy, days, policy_kwargs=policy_kwargs, gamma=1.0, double_q=True, n_steps=3,
                    learning_rate=1e-3, learning_starts=1_000, train_freq=1, target_update_interval=1_000, seed=0)

validation = ScenarioEval("problem.yaml", seeds=[0], instances=MyInstances().instances(50, seed=1),
                          every=5_000, folder="runs/my_project")
model.learn(30_000, callback=validation)
validation.restore_best()

print(compare_policies("problem.yaml",
                       {"nearest": NearestNeighbor, "insertion": CheapestInsertion, "my DQN": SB3Policy(model)},
                       seeds=[0, 1], instances=MyInstances().instances(50, seed=2)))
```

This is [example 28](https://github.com/moda707/fleetgym/tree/main/examples/28_rl_project). It runs in about 20 seconds on a laptop and prints (the last digits depend on
the machine)

```text
policy           cost           95% interval      gap  p
nearest         540.7       522.8      558.7
insertion       529.6       511.6      547.7    -2.0%  0.18
my DQN          496.3       482.0      510.5    -8.2%  6.1e-07
100 episodes each on 50 instances, the same for all; gap to nearest
```

## Change what you want to study

| Your idea is about | Where | Example |
| --- | --- | --- |
| the problem | one or two keys of the YAML file | [guide](https://fleetgym.readthedocs.io/en/latest/guides/write-your-yaml.html) |
| a constraint, distribution or recourse rule | a small Python class, used by name in the YAML | [05](https://github.com/moda707/fleetgym/tree/main/examples/05_custom_variant) |
| the actions | a class that inherits from `NextNode` | [25](https://github.com/moda707/fleetgym/tree/main/examples/25_custom_routing) |
| another decision that goes with the routing, such as loading | a decision layer | [23](https://github.com/moda707/fleetgym/tree/main/examples/23_decision_layers) |
| the state | `observation=`: a function, or a class | [26](https://github.com/moda707/fleetgym/tree/main/examples/26_state_representation) |
| the network | a PyTorch module | [26](https://github.com/moda707/fleetgym/tree/main/examples/26_state_representation) |
| the reward | `train_reward=`: a function | [28](https://github.com/moda707/fleetgym/tree/main/examples/28_rl_project) |
| the algorithm | your own loop in PyTorch | [27](https://github.com/moda707/fleetgym/tree/main/examples/27_own_algorithm) |
| one agent per vehicle | `agents: {mode: multi}` (PettingZoo) | [07](https://github.com/moda707/fleetgym/tree/main/examples/07_multi_agent) |
| using a trained policy inside another search | the value of a state as a cost estimate | [24](https://github.com/moda707/fleetgym/tree/main/examples/24_policy_as_oracle) |

Fourteen published problem settings come as presets, among them Solomon, Kool et al., Ulmer et al., Bent and Van
Hentenryck, and Dastpak et al. Many of these papers do not use RL; here they are environments for it.

## Install

FleetGym needs Python 3.12 or later.

```bash
pip install "fleetgym[sb3]"
```

`sb3` adds PyTorch and Stable-Baselines3 for training. Other extras are `solvers` (PyVRP) and `viz` (figures). The
development version is at `git+https://github.com/moda707/fleetgym.git`.

## Status

FleetGym is in development and APIs may still change before version 1.

| | |
| --- | --- |
| **Works today** | stochastic demands, service times and travel times; requests during the day with accept, reject and cancel; time windows, shifts, breaks, several trips, mixed fleets; splitting, detours and outsourcing after a failure; PPO, DQN and your own algorithms |
| **Checked against** | all 100 best-known CVRPLIB X solutions and all 56 Solomon solutions with 100 customers (the published costs), independent dynamic programs for stochastic demands |
| **Not included** | pickup and delivery, several depots, time-dependent travel, GPU simulation; travel times cannot be random when requests arrive during the day |

The [support matrix](https://fleetgym.readthedocs.io/en/latest/reference/support-matrix.html) shows which features can be
combined. [`CHANGELOG.md`](https://github.com/moda707/fleetgym/blob/main/CHANGELOG.md) lists the changes.

## Documentation

- [Start your RL project](https://fleetgym.readthedocs.io/en/latest/guides/start-your-rl-project.html): the steps above, explained.
- [Write the spec of your problem](https://fleetgym.readthedocs.io/en/latest/guides/write-your-yaml.html), question by question.
- [`examples/`](https://github.com/moda707/fleetgym/tree/main/examples): scripts with matching notebooks, all run by the test suite.

## Development

```bash
git clone https://github.com/moda707/fleetgym.git
cd fleetgym
uv sync --all-extras
uv run pytest
```
