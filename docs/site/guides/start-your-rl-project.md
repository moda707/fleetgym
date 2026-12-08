# Start your RL project

You have an idea for a vehicle routing problem and want to test it with reinforcement learning. This page goes from the
problem to a table of results. All files are in `examples/28_rl_project`; the project runs in about 20 seconds.

```text
1 problem      problem.yaml          what is known, random, decided and paid
2 instances    my_instances.py       your data, checked against the problem
3 method       Python                state, network, algorithm: your idea goes here
4 training                           validation, best network, checkpoints
5 results                            a table against other policies, on the same days
```

## 1. The problem

```{literalinclude} ../../../examples/28_rl_project/problem.yaml
:language: yaml
```

{doc}`write-your-yaml` asks you one question at a time and gives the line to write. Then read your file back in plain words:

```bash
fleetgym explain problem.yaml
```

## 2. The instances

FleetGym does not decide what your instances look like. It tells you what your problem needs:

```bash
fleetgym template problem.yaml --name MyInstances --out my_instances.py
```

This writes a class with one method for each thing the problem reads from an instance, and a TODO in each. Another
problem gives another template: with time windows there is a method `time_windows`, with requests of the day a method
`dynamics`. Fill in the methods with your data or your random draws:

```{literalinclude} ../../../examples/28_rl_project/my_instances.py
:language: python
```

Check the class before you train:

```bash
fleetgym validate problem.yaml --instances my_instances.py:MyInstances
```

or in Python, `print(check_instances("problem.yaml", MyInstances()))`. If something is wrong, you get the whole list, with
the method to change:

```text
MyInstances and problem.yaml do not fit:
  - `fleet`: vehicle_types.count is missing; the problem needs it (fleet.sizing: fixed)
  - `distributions`: distributions.demand is missing; the problem needs it (uncertainty.demand)
```

If all is well, you see the ranges of the values. Compare them with what you intended. The check also plays and validates
episodes, makes sure a seed gives the same instances again, and warns about customers that no vehicle can serve.

You have files instead of a generator? `check_instances` and every `instances=` below also take a list of instances or the
folder of an instance set ({doc}`generate-instances`).

## 3. Your method

Start with the defaults and change the part your idea is about.

| Your idea | What to change | Guide |
| --- | --- | --- |
| the state | `observation=` | {doc}`state-representation` |
| the network | the second argument of `policy_settings` | {doc}`state-representation` |
| the reward during training | `train_reward=`: a factor, or a function `f(reward, info)` | below |
| the actions | `decide:` in the YAML file, and a class | {doc}`custom-routing` |
| the algorithm | options of `MaskableDQN` (`double_q`, `n_steps`), MaskablePPO, or your own loop | {doc}`own-algorithm` |

**The reward.** The environment's reward is minus the cost, so the return of an episode is minus its total cost. Networks
learn better from small numbers, so scale it, for example with `train_reward=0.01`. To shape it, give a function.
`info["costs"]` has the cost components of the step:

```python
def my_reward(reward, info):
    return 0.01 * reward - 0.1 * info["costs"].get("overtime", 0.0)
```

For a reward that depends on the **state**, use potential-based shaping. It does not change which policy is optimal:

```python
def open_customers(info, epoch):
    return -0.1 * info.pending().sum()

days = make_sb3_vec("problem.yaml", 8, instances=MyInstances(), train_reward=fg.Potential(open_customers, scale=0.01))
```

Only the training sees this reward. Validation and results always report the real cost.

**Sizes.** A network has a fixed number of node slots. If your instances differ in size, or you want to test on larger ones,
pass `max_nodes=` (the largest number of nodes, depot included) everywhere.

## 4. Training

`ScenarioEval` plays the policy on validation instances during training and remembers the best network. With `folder=` it
also saves `best.zip`, `last.zip` and the validation costs. To continue after an interruption:

```python
model = MaskableDQN.load("runs/my_project/last.zip", env=days)
model.learn(100_000, callback=validation, reset_num_timesteps=False)
```

The replay buffer is not saved with the model; it fills again from the loaded policy. If DQN does not learn, see
{doc}`training`.

## 5. Results

`compare_policies` plays every policy on the same test instances with the same random values. The first policy is the
reference. A policy is a baseline, a trained model (`SB3Policy`), an object with `act(obs, info)`, or a plain function
`rule(obs, info)` that returns an action. The baselines also play routing decisions of your own.

**Train more than once.** Results of RL depend on the training seed. Train the same method with several seeds and give
`compare_policies` the list. It makes one row, with the lowest and highest mean of the runs:

```python
table = compare_policies("problem.yaml", {"nearest": NearestNeighbor, "my DQN": [SB3Policy(m) for m in models]},
                         seeds=[0, 1], instances=test_instances)
print(table)
print(table.components())                 # distance, lateness, ... per policy
print(table.versus("my DQN", "nearest"))  # any two rows, paired by instance
```

**Agents with different actions** have different YAML files, because the actions are part of the decisions. Put them in one
table with `problems={"my DQN": "problem_with_my_actions.yaml"}`. The files may differ in `decisions` only.

**A saved model**: `SB3Policy(MaskableDQN.load("runs/my_project/best.zip"))`. It remembers the observation it was trained on.

Intervals and p-values use one value per instance, because two days with the same customers are not independent. Use different
seeds for the training, validation and test instances, as below. `seed=` of an instance list has nothing to do with the seeds of
the training copies, so there is no overlap.

## The whole project

```{literalinclude} ../../../examples/28_rl_project/rl_project.py
:language: python
```
