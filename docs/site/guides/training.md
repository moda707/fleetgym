# Training agents

## With Stable-Baselines3

FleetGym environments work with SB3 and sb3-contrib out of the box (dictionary observations,
`action_masks()` for MaskablePPO). `MaskableGraphPolicy` (PPO) and `MaskableGraphDQNPolicy`
(DQN) keep one embedding per node and score each node's actions from it; `MaskableDQN` masks Q-values in
selection and targets.

Pass `progress_bar=True` to `learn` for a progress bar. The `LearningCurves` callback records what
SB3 logs and validates the policy every few steps on validation seeds: the validation return and
the algorithm's own critic loss on the validation episodes (PPO: value loss; DQN: TD loss), so the
training and validation losses compare (ADR 0027). `fleetgym.viz.plot_learning_curves` draws them.

```{literalinclude} ../../../examples/06_train_agent/train_agent.py
:language: python
```

From the command line:

```bash
fleetgym train CVRP-v1 --instances data/train --algo maskable_ppo --policy gat --steps 200000 --out runs/cvrp
fleetgym eval CVRP-v1 --instances data/test --model runs/cvrp --episodes 64 --reference nearest
```

## Use the trained policy elsewhere

`model.state_value(obs)` of a `MaskableDQN` is the return it expects from a state on. At the first state of
a day it prices a whole set of customers, for example inside a local search: {doc}`policy-as-oracle`.

## Choose the state representation

How the agent sees the state is not part of the problem, so it is not in the YAML. Choose it here, for PPO and for DQN:

```python
env = make_sb3_vec("my_problem.yaml", n_envs=8, observation="scaled_graph")
policy, policy_kwargs = policy_settings("maskable_dqn", "gat", embed_dim=128)
```

`scaled_graph` with a graph network (`gat`, `attention` or your own) is a good start. The default observation,
`padded_graph`, has raw values and suits hand-written policies. A vector of your own, more columns, or your own network:
{doc}`state-representation`.

## If DQN does not learn

Compare `model.state_value(obs)` at the start of a day with the returns you observe. If the values stay near zero, costs
from late in the day have not reached the early decisions. Each update of the target network carries them back by one
decision, so update it more often (`target_update_interval`). Scale the rewards so that a day costs about 10.
