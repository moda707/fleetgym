# %% [markdown]
# # Your own RL algorithm
#
# You do not need Stable-Baselines3. `fg.make_vec` gives you many copies of your problem that step together, and
# the rest is plain PyTorch. This example writes a policy-gradient algorithm (REINFORCE with a learned baseline) from
# scratch in about 40 lines. Replace any part of it by your idea.
#
# FleetGym does what is the same in every project: the simulation, the random days, the valid actions, the
# observation, and the comparison with other policies at the end.

# %%
import numpy as np
import torch
from torch import nn

import fleetgym as fg
from fleetgym.baselines import NearestNeighbor
from fleetgym.data import StochasticGenerator
from fleetgym.eval import compare_policies
from fleetgym.nn import GATEncoder, PointerDecoder
from fleetgym.nn.adapters import to_graph_batch

torch.manual_seed(0)
torch.set_num_threads(2)

# %% [markdown]
# ## The problem and the instances
#
# One vehicle visits 10 customers whose demands become known on arrival. It may reload at the depot. Every episode is
# a new day from the generator.

# %%
SPEC = {
    "extends": "SVRP-v1",
    "network": {"rounding": "none"},
    "fleet": {"sizing": "fixed", "multi_trip": True, "end_route": "when_nothing_reachable"},
    "recourse": {"capacity_failure": {"serve": "what_fits", "remainder": "open"}},
    "objective": {"distance": 1.0, "unserved": 1000.0},
}


class Days(StochasticGenerator):
    """Ten customers in a 100 x 100 square, the depot in the middle."""

    def nodes(self, parts, rng):
        """The depot, then the customers."""
        return {"coords": np.vstack([[50.0, 50.0], rng.uniform(0, 100, (10, 2))])}

    def demands(self, parts, rng):
        """Expected demands."""
        return np.r_[0.0, rng.integers(2, 9, 10)]

    def fleet(self, parts, rng):
        """One vehicle."""
        return {"vehicle_types": [{"capacity": 20.0, "count": 1}]}

    def distributions(self, instance, rng):
        """The actual demands are Poisson around the expected ones."""
        return {"demand": {"dist": "poisson", "mean": "demand"}}


# %% [markdown]
# ## The network
#
# Any PyTorch module works. This one takes FleetGym's graph attention encoder and pointer decoder as building blocks:
# a score for every action (minus infinity where it is not valid) and an estimate of the value of the state.


# %%
class ActorCritic(nn.Module):
    """Action scores and the value of the state."""

    def __init__(self, node_features, vehicle_features, global_features, size=64):
        super().__init__()
        self.encoder = GATEncoder(node_features, vehicle_features, global_features, size)
        self.actor = PointerDecoder(size)
        self.critic = nn.Sequential(nn.Linear(size, size), nn.ReLU(), nn.Linear(size, 1))

    def forward(self, obs):
        """``obs`` is the observation of all copies, as NumPy arrays."""
        g = to_graph_batch({k: torch.as_tensor(v) for k, v in obs.items()}, normalize=False)
        seen = self.encoder(g)
        return self.actor(seen, g), self.critic(seen.context).squeeze(-1)


# %% [markdown]
# ## The algorithm
#
# Each iteration plays one day in every copy. `obs["action_mask"]` says which actions are valid. When a copy
# finishes, the next day starts in the same step, so there is always a valid action. Here the extra steps are
# ignored (`alive`).

# %%
COPIES = 64
envs = fg.make_vec(SPEC, COPIES, instances=Days(), observation="scaled_graph", train_reward=0.01)
obs, _ = envs.reset(seed=0)
sizes = to_graph_batch({k: torch.as_tensor(v) for k, v in obs.items()}, normalize=False)
net = ActorCritic(sizes.nodes.shape[-1], sizes.vehicle.shape[-1], sizes.globals.shape[-1])
optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)

for iteration in range(150):
    obs, _ = envs.reset()
    alive = np.ones(COPIES, dtype=bool)
    log_probs, values, entropies, rewards, lives = [], [], [], [], []
    while alive.any():
        scores, value = net(obs)
        choice = torch.distributions.Categorical(logits=scores)
        action = choice.sample()
        obs, reward, terminated, truncated, _ = envs.step(action.numpy())
        log_probs.append(choice.log_prob(action))
        values.append(value)
        entropies.append(choice.entropy())
        rewards.append(torch.as_tensor(reward * alive, dtype=torch.float32))
        lives.append(torch.as_tensor(alive.copy(), dtype=torch.float32))
        alive &= ~(terminated | truncated)
    returns = torch.stack(rewards).flip(0).cumsum(0).flip(0)  # cost of the rest of the day
    life, value = torch.stack(lives), torch.stack(values)
    advantage = (returns - value).detach()
    policy_loss = -(torch.stack(log_probs) * advantage * life).sum() / life.sum()
    value_loss = ((returns - value) ** 2 * life).sum() / life.sum()
    entropy = (torch.stack(entropies) * life).sum() / life.sum()
    optimizer.zero_grad()
    (policy_loss + 0.5 * value_loss - 0.01 * entropy).backward()
    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    optimizer.step()
    if iteration % 30 == 0 or iteration == 149:
        print(
            f"iteration {iteration:3d}: mean cost of a training day {-100 * returns[0].mean():.0f}"
        )
envs.close()

# %% [markdown]
# ## Compare it
#
# A function `rule(obs, info)` that returns an action is a policy. Here it takes the best-scored action. All policies
# play the same test days, which were not used in training, and the validator checks every episode.


# %%
def my_algorithm(obs, info):
    """The action with the best score."""
    with torch.no_grad():
        scores, _ = net({k: v[None] for k, v in obs.items()})
    return int(scores.argmax())


print(
    compare_policies(
        SPEC,
        {"nearest": NearestNeighbor, "my algorithm": my_algorithm},
        seeds=[0, 1],
        instances=Days().instances(50, seed=1),
        observation="scaled_graph",
    )
)

# %% [markdown]
# ## Make it yours
#
# - **Another algorithm**: everything between `envs.reset()` and `optimizer.step()` is yours.
# - **Another network**: `ActorCritic` is a normal PyTorch module.
# - **Another state**: `observation=` takes your own function or class (example 26).
# - **Another reward for training**: `train_reward=` takes a function `f(reward, info)`. The table reports real costs.
# - **More speed**: `fg.make_vec(..., mode="async")` runs every copy in a process of its own.
