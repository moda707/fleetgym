# %% [markdown]
# # Training agents: PPO and DQN
#
# Two reinforcement learning algorithms on a small CVRP, each with a progress bar during training and
# learning curves afterwards, then evaluated against nearest neighbor on fixed test scenarios. Needs
# `fleetgym[sb3]` (training) and `fleetgym[viz]` (the plots).
#
# | Algorithm | Kind | Masks invalid actions | Policy here |
# | --- | --- | --- | --- |
# | `MaskablePPO` (sb3-contrib) | on-policy actor-critic | in the action distribution | graph attention encoder, pointer decoder |
# | `MaskableDQN` (FleetGym) | off-policy, Q-learning | in greedy selection, exploration and targets | MLP on the flattened observation |
#
# Both read the mask FleetGym provides (`env.action_masks()` and `obs["action_mask"]`), so they never
# pick a node the constraints forbid.

# %%
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from sb3_contrib import MaskablePPO

from fleetgym.agents import (
    LearningCurves,
    MaskableDQN,
    SB3Policy,
    make_sb3_vec,
    policy_settings,
)
from fleetgym.baselines import NearestNeighbor
from fleetgym.data import Instance, write_instance_set
from fleetgym.envs import make
from fleetgym.eval import evaluate, report_card, scenario_seeds
from fleetgym.viz import plot_learning_curves

# %% [markdown]
# ## Instances
#
# Training data is yours to provide: this function draws small random CVRP instances (8 customers,
# capacity 20). Training, validation and test instances are kept apart: the agent learns on the
# training set, the learning curves are measured on the validation set, and the final comparison
# uses the test set, which plays no part in training or tuning.


# %%
def make_instances(n_instances: int, seed: int) -> list[Instance]:
    """8 customers uniform in a 100 x 100 square, demands 1..9, capacity 20."""
    rng = np.random.default_rng(seed)
    return [
        Instance(
            name=f"small-{seed}-{k}",
            source="examples/06",
            demands=np.concatenate([[0.0], rng.integers(1, 10, size=8)]),
            coords=np.vstack([[50.0, 50.0], rng.uniform(0, 100, size=(8, 2))]),
            vehicle_types=({"capacity": 20.0},),
        )
        for k in range(n_instances)
    ]


def cvrp_on(name: str, n_instances: int, seed: int) -> dict:
    """A CVRP-v1 spec whose episodes draw from a new instance set ``instances/<name>``."""
    data = write_instance_set(
        make_instances(n_instances, seed), Path("instances") / name, name=name, overwrite=True
    )
    return {"extends": "CVRP-v1", "instance_source": {"type": "files", "paths": [str(data.root)]}}


TRAIN = cvrp_on("train", 200, seed=0)
VALIDATION = cvrp_on("validation", 20, seed=1)
TEST = cvrp_on("test", 20, seed=2)

# %% [markdown]
# ## Training with a progress bar and learning curves
#
# `LearningCurves` is a callback. During training it keeps everything SB3 logs (episode returns,
# losses) and, every `every` steps, plays the current policy on the validation seeds. It records the
# validation return and the validation loss: the algorithm's own critic loss computed on the
# validation episodes (PPO: value loss; DQN: TD loss), so train and validation losses are
# comparable. `progress_bar=True` shows SB3's progress bar.
#
# A real run uses far more steps than this demonstration (hundreds of thousands at least).

# %%
STEPS = 3_000
validation_seeds = scenario_seeds("small-cvrp", "validation", 8)


def train(model, name: str) -> LearningCurves:
    """Train ``model`` for ``STEPS`` steps; return its learning curves."""
    curves = LearningCurves(make(VALIDATION), validation_seeds, every=500)
    print(f"training {name}")
    model.learn(STEPS, callback=curves, progress_bar=True)
    return curves


# %% [markdown]
# ### MaskablePPO
#
# On-policy: it collects `n_steps` steps in each of the 4 environments, then updates the policy and
# the value function on them for several epochs. `policy_settings` returns FleetGym's graph policy.

# %%
policy, policy_kwargs = policy_settings("maskable_ppo", "gat", embed_dim=32)
ppo = MaskablePPO(
    policy,
    make_sb3_vec(TRAIN, n_envs=4, seed=0),
    n_steps=64,
    batch_size=64,
    gamma=1.0,
    seed=0,
    policy_kwargs=policy_kwargs,
)
ppo_curves = train(ppo, "MaskablePPO")

# %% [markdown]
# ### MaskableDQN
#
# Off-policy: transitions go to a replay buffer; after `learning_starts` steps it trains the
# Q-network every `train_freq` steps and copies it to the target network every
# `target_update_interval` steps. Exploration is epsilon-greedy over valid actions only, with
# epsilon decaying over the first `exploration_fraction` of training.

# %%
policy, policy_kwargs = policy_settings("maskable_dqn", "mlp")
dqn = MaskableDQN(
    policy,
    make_sb3_vec(TRAIN, n_envs=4, seed=0),
    learning_rate=1e-3,
    buffer_size=20_000,
    learning_starts=500,
    batch_size=64,
    gamma=1.0,
    train_freq=4,
    target_update_interval=250,
    exploration_fraction=0.5,
    seed=0,
    policy_kwargs=policy_kwargs,
)
dqn_curves = train(dqn, "MaskableDQN")

# %% [markdown]
# ## Learning curves
#
# Left: the objective (here the route cost, minus the return). The training curve is SB3's mean over
# the last 100 training episodes (exploring, for DQN); the validation curve is the deterministic
# policy on the validation seeds. Right: the critic loss on training batches and on the validation
# episodes. A validation loss that grows while the training loss falls is the sign of overfitting.
# The figure is also saved to `runs/learning_curves.png`.

# %%
figure = Figure(figsize=(10, 7), layout="constrained")
rows = figure.subplots(2, 2)
for row, curves, name in ((0, ppo_curves, "MaskablePPO"), (1, dqn_curves, "MaskableDQN")):
    plot_learning_curves(
        curves.curves, title=name, return_label="cost", return_scale=-1, axes=rows[row]
    )
Path("runs").mkdir(exist_ok=True)
figure.savefig("runs/learning_curves.png")
figure  # noqa: B018  (a notebook shows the figure here)

# %% [markdown]
# Every value SB3 logged is in `curves.curves` too, for other plots (for example PPO's policy
# gradient loss and entropy):

# %%
print(sorted(ppo_curves.curves))
steps, entropy = zip(*ppo_curves.curves["train/entropy_loss"], strict=True)
print(f"PPO entropy loss: {entropy[0]:.3f} at step {steps[0]}, {entropy[-1]:.3f} at {steps[-1]}")

# %% [markdown]
# ## Test
#
# Evaluate both agents and the baseline on the same test scenarios, on test instances (every episode
# is checked by the independent validator), and compare with a report card.

# %%
seeds = scenario_seeds("small-cvrp", "test", 8)
baseline = evaluate(TEST, NearestNeighbor, seeds)
for model, name in ((ppo, "ppo-gat"), (dqn, "dqn-mlp")):
    agent = evaluate(TEST, SB3Policy(model, name=name), seeds)
    card = report_card(agent, reference=baseline, training={"steps": STEPS})
    print(
        f"{name}: {agent.summary.mean_cost:.1f} vs nearest {baseline.summary.mean_cost:.1f}"
        f" ({card['reference']['gap']:+.1%})"
    )

# %% [markdown]
# ## Other algorithms
#
# Any Stable-Baselines3 algorithm for discrete actions trains on FleetGym environments. Algorithms
# without masking (A2C, plain PPO or DQN) need `make(spec, invalid_action="penalize",
# invalid_action_penalty=...)` (a masked action costs a penalty and changes nothing) or
# `invalid_action="repair"` (it is replaced by the nearest valid action); `LearningCurves` works
# with every PPO-type (on-policy) and DQN-type algorithm.
