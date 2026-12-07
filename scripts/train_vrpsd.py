"""Deep Q-learning on the routing level of the VRP-SDO, with different state representations.

The same algorithm, training days and number of steps for every representation::

    git clone https://github.com/moda707/vrp-sdo
    python scripts/train_vrpsd.py vrp-sdo/Low_50 --state scaled-vrpsd_attention --steps 2000000

``--state`` is ``<observation builder>-<network>``: ``padded-mlp``, ``scaled-mlp``, ``scaled-gat``,
``scaled-attention`` or ``scaled-vrpsd_attention`` (example 26: a simplified
version of the network described in arXiv 2607.16875, not the authors' code).
Training days are drawn with the rules of the authors' generator (example 09). The 500 public
customer sets are used for the test only. Training keeps the network that is best on validation
days, which are drawn like the training days. ``--set`` changes the problem,
for example ``--set uncertainty.demand.revealed=a_priori``, and nothing else. Writes
``<out>/<file>-<state>-<seed>.json`` and ``.zip``.
"""

from __future__ import annotations

import argparse
import json
import runpy
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

import fleetgym as fg
from fleetgym.agents import MaskableDQN, policy_settings
from fleetgym.data import Instance

ROOT = Path(__file__).resolve().parents[1]
for folder in ("scripts", "examples/09_vrp_vcsd"):
    sys.path.insert(0, str(ROOT / folder))

from instances import vcsd_instance  # noqa: E402  # pyright: ignore[reportMissingImports]
from replicate_vrpsd import choose, instance, spec  # noqa: E402

#: Names of the densities: the VRP-SDO paper's (Table 1), then the generator's.
DENSITY = {"Low": "moderate", "Moderate": "high", "High": "very_high"}
REWARD_UNIT = 100.0


def problem() -> dict[str, Any]:
    """The spec of `replicate_vrpsd`, to a customer directly or through the depot, without waiting.

    A vehicle at the depot with nobody open ends its day. In the paper it stays on duty in case
    another vehicle leaves a remainder, which is rare (an author of the paper); here the vehicle
    that leaves it serves it.
    """
    out = spec(continuous=False)
    routing = out["decisions"]["routing"]
    del routing["wait"], routing["wait_at"], out["objective"]["idle"]
    routing["decide"] = "direct_or_via_depot"
    return out


class NewDay(gym.Wrapper):
    """A new customer set every episode, and rewards in hundreds."""

    def __init__(self, env: gym.Env, density: str, capacity: int, seed: int) -> None:
        super().__init__(env)
        self.density, self.capacity = density, capacity
        self.rng = np.random.default_rng(seed)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> Any:
        """Draw the day, then start it."""
        day = draw(self.rng, self.density, self.capacity)
        return self.env.reset(seed=seed, options={"instance": day})

    def step(self, action: Any) -> Any:
        """One decision, with the reward in hundreds."""
        obs, reward, done, truncated, info = self.env.step(action)
        return obs, float(reward) / REWARD_UNIT, done, truncated, info


def draw(rng: np.random.Generator, density: str, capacity: int) -> Instance:
    """A day as in the public test sets, whose coordinates are one lower than the generator's."""
    day = vcsd_instance(rng, DENSITY[density], capacity, "day")
    coords = np.array(day.coords)
    coords[1:] -= 1.0
    return replace(day, coords=coords, distributions={})


def play(env: fg.FleetGymEnv, day: Instance, seed: int, act: Any) -> float:
    """The cost of one day."""
    obs, info = env.reset(seed=seed, options={"instance": day})
    total, done = 0.0, False
    while not done:
        obs, reward, done, _, info = env.step(act(obs, info))
        total -= float(reward)
    return total


def greedy_cost(env: fg.FleetGymEnv, days: list[Instance], seeds: list[int]) -> np.ndarray:
    """The paper's greedy policy on the same days (its choices are direct moves)."""
    n, rng = env.max_nodes, np.random.default_rng(0)

    def act(_: Any, info: dict[str, Any]) -> int:
        direct = np.append(info["action_mask"][:n], False)  # its last entry: no waiting
        return choose("greedy", env, {**info, "action_mask": direct}, rng)

    return np.array([play(env, d, s, act) for d, s in zip(days, seeds, strict=True)])


def model_cost(
    model: MaskableDQN, envs: list[fg.FleetGymEnv], days: list[Instance], seeds: list[int]
) -> np.ndarray:
    """The trained policy on the same days, one environment per day, all played together."""
    costs = np.zeros(len(days))
    live = {
        k: envs[k].reset(seed=seed, options={"instance": day})[0]
        for k, (day, seed) in enumerate(zip(days, seeds, strict=True))
    }
    while live:
        batch = {
            key: np.stack([obs[key] for obs in live.values()]) for key in next(iter(live.values()))
        }
        actions, _ = model.predict(batch, deterministic=True)
        for k, action in zip(list(live), actions, strict=True):
            live[k], reward, done, _, _ = envs[k].step(int(action))
            costs[k] -= float(reward)
            if done:
                del live[k]
    return costs


class Validate(BaseCallback):
    """Mean cost on the validation days every ``every`` steps; keeps the best network."""

    def __init__(self, envs: list[fg.FleetGymEnv], days: list[Instance], every: int) -> None:
        super().__init__()
        self.envs, self.days, self.every = envs, days, every
        self.history: list[tuple[int, float]] = []
        self.best: dict[str, torch.Tensor] = {}

    def _on_step(self) -> bool:
        if self.num_timesteps // self.every > len(self.history):
            cost = model_cost(self.model, self.envs, self.days, list(range(len(self.days)))).mean()  # type: ignore[arg-type]
            if not self.history or cost < min(c for _, c in self.history):
                self.best = {k: v.clone() for k, v in self.model.policy.state_dict().items()}
            self.history.append((self.num_timesteps, float(cost)))
            print(f"{self.num_timesteps:9d} steps: validation cost {cost:.1f}", flush=True)
        return True


def main() -> None:
    """Train one representation with one seed, then test it."""
    parser = argparse.ArgumentParser(description="DQN on the VRP-SD")
    parser.add_argument("file", type=Path, help="a test file of github.com/moda707/vrp-sdo")
    parser.add_argument("--state", default="scaled-vrpsd_attention")
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--test-days", type=int, default=500, help="customer sets of the test")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--set", action="append", default=[], help="key=value of the spec")
    parser.add_argument("--variant", default="", help="name of the changed problem, for the files")
    parser.add_argument("--out", type=Path, default=Path("runs/vrpsd"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    runpy.run_path(str(ROOT / "examples/25_custom_routing/plugins.py"))
    runpy.run_path(str(ROOT / "examples/26_state_representation/plugins.py"))
    density, capacity = str(args.file.name).split("_")
    records = json.loads(args.file.read_text())
    config = records[0]["Config"]
    builder, network = args.state.split("-", 1)

    def make() -> fg.FleetGymEnv:
        return fg.make(
            problem(),
            overrides=args.set,
            observation=f"{builder}_graph",
            instance=instance(records[0], "shape"),
            max_nodes=int(config["n"]) + 1,
            max_vehicles=int(config["m"]),
        )

    vec = DummyVecEnv(
        [
            lambda k=k: NewDay(make(), density, int(capacity), seed=10_000 * (args.seed + 1) + k)
            for k in range(8)
        ]
    )
    policy, policy_kwargs = policy_settings("maskable_dqn", network, embed_dim=args.embed_dim)
    model = MaskableDQN(
        policy,
        vec,
        policy_kwargs=policy_kwargs,
        # Section 5.1.2: from 1e-3 to 1e-4 and from 1 to 0.05 over the first third, then constant.
        learning_rate=lambda left: max(1e-4, 1e-3 - 9e-4 * 3 * (1 - left)),
        exploration_fraction=1 / 3,
        exploration_final_eps=0.05,
        gamma=1.0,
        buffer_size=200_000,
        learning_starts=10_000,
        batch_size=64,
        train_freq=1,
        gradient_steps=2,  # every 8 steps (8 environments)
        # Each update of the target network carries costs back by one decision, and a day has about
        # 35, with overtime charged at its end: the updates must be frequent in a short training.
        target_update_interval=1_000,
        seed=args.seed,
        device=args.device,
    )
    rng = np.random.default_rng(987_654_321)
    validation = [draw(rng, density, int(capacity)) for _ in range(200)]
    envs = [make() for _ in range(max(len(validation), args.test_days))]
    watch = Validate(envs, validation, every=max(args.steps // 20, 1))
    start = time.perf_counter()
    model.learn(args.steps, callback=watch)
    hours = (time.perf_counter() - start) / 3600
    model.policy.load_state_dict(watch.best)
    days = [instance(r, f"{args.file.name}-{k}") for k, r in enumerate(records[: args.test_days])]
    seeds = [1_000 * k for k in range(len(days))]
    mine, greedy = model_cost(model, envs, days, seeds), greedy_cost(envs[0], days, seeds)
    gap = mine - greedy
    result = {
        "file": args.file.name,
        "state": args.state,
        "variant": args.variant,
        "set": args.set,
        "seed": args.seed,
        "steps": args.steps,
        "hours": round(hours, 2),
        "parameters": sum(p.numel() for p in model.q_net.parameters()),
        "validation": watch.history,
        "test_cost": float(mine.mean()),
        "greedy_cost": float(greedy.mean()),
        "difference": float(gap.mean()),
        "difference_95": float(1.96 * gap.std(ddof=1) / np.sqrt(len(gap))),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    name = "-".join(filter(None, [args.file.name, args.variant, args.state, str(args.seed)]))
    (args.out / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    model.save(args.out / f"{name}.zip")
    print(json.dumps({k: v for k, v in result.items() if k != "validation"}, indent=2))


if __name__ == "__main__":
    main()
