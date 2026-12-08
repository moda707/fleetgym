# %% [markdown]
# # A complete RL project
#
# From a problem to a table of results. `problem.yaml` defines the problem and `my_instances.py` the instances. What
# is left here is the method: the state, the network and the algorithm.

# %%
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent) if "__file__" in globals() else ".")

from my_instances import MyInstances

from fleetgym.agents import MaskableDQN, SB3Policy, ScenarioEval, make_sb3_vec, policy_settings
from fleetgym.baselines import CheapestInsertion, NearestNeighbor
from fleetgym.eval import compare_policies
from fleetgym.testing.instance_checker import check_instances

torch.set_num_threads(2)
PROBLEM = Path(sys.path[0]) / "problem.yaml"

# %% [markdown]
# ## 1. Check the instances
#
# Does the generator give everything the problem needs? If not, the error lists what is missing and which method to
# change. If it does, look at the ranges: are they what you intended?

# %%
print(check_instances(PROBLEM, MyInstances()))

# %% [markdown]
# ## 2. Choose the state, the network and the algorithm
#
# Every episode is a new instance. `train_reward=0.01` gives the network rewards of a convenient size; the costs in
# the evaluations stay real.

# %%
days = make_sb3_vec(
    PROBLEM, n_envs=8, instances=MyInstances(), observation="scaled_graph", train_reward=0.01
)
policy, policy_kwargs = policy_settings("maskable_dqn", "gat")
model = MaskableDQN(
    policy,
    days,
    policy_kwargs=policy_kwargs,
    gamma=1.0,
    learning_rate=1e-3,
    learning_starts=1_000,
    train_freq=1,
    target_update_interval=1_000,
    double_q=True,
    n_steps=3,
    seed=0,
)

# %% [markdown]
# ## 3. Train, and keep the best network
#
# Every 5,000 steps the policy plays 50 validation instances. The best network and the last one are saved, with the
# costs, in `runs/my_project`.

# %%
validation = ScenarioEval(
    PROBLEM,
    seeds=[0],
    instances=MyInstances().instances(50, seed=1),
    every=5_000,
    folder="runs/my_project",
)
model.learn(30_000, callback=validation)
validation.restore_best()
for step, cost in validation.history:
    print(f"{step:6d} steps: validation cost {cost:.0f}")

# %% [markdown]
# ## 4. The table of results
#
# All policies play the same test instances with the same random demands. The instances are new: seed 2 was used
# neither for training nor for validation.

# %%
print(
    compare_policies(
        PROBLEM,
        {
            "nearest": NearestNeighbor,
            "insertion": CheapestInsertion,
            "my DQN": SB3Policy(model),
        },
        seeds=[0, 1],
        instances=MyInstances().instances(50, seed=2),
    )
)
