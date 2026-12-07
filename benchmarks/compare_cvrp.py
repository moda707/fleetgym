"""The CVRP with 100 customers in three packages: environment steps per second on the CPU.

Run it in an environment that has the package (none of the others is a dependency of FleetGym)::

    python benchmarks/compare_cvrp.py fleetgym
    python benchmarks/compare_cvrp.py rl4co --batch 1 1024
    python benchmarks/compare_cvrp.py maenvs4vrp --batch 1 1024

Every package plays its own CVRP with uniformly random valid actions. Only the calls that advance
the environment and produce the next observation and mask are timed, not the choice of the action.
RL4CO and MAEnvs4VRP step a batch of instances with one call, so a step counts once per instance.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

CUSTOMERS = 100


def fleetgym(_: int, seconds: float) -> tuple[int, float]:
    """One environment, one process."""
    sys.path.insert(0, str(Path(__file__).parent))
    import throughput

    with tempfile.TemporaryDirectory() as folder:
        env = throughput.cvrp(CUSTOMERS)(Path(folder))
        steps, _, stepping, _ = throughput.play(env, seconds)
    return steps, stepping


def rl4co(batch: int, seconds: float) -> tuple[int, float]:
    """``CVRPEnv`` of RL4CO."""
    import torch
    from rl4co.envs import CVRPEnv

    env = CVRPEnv(generator_params={"num_loc": CUSTOMERS})
    steps, stepping = 0, 0.0
    while stepping < seconds:
        td = env.reset(batch_size=[batch])
        while not td["done"].all():
            td["action"] = torch.multinomial(td["action_mask"].float(), 1).squeeze(-1)
            steps += int((~td["done"]).sum())  # finished instances only wait for the others
            start = time.perf_counter()
            td = env.step(td)["next"]
            stepping += time.perf_counter() - start
    return steps, stepping


def maenvs4vrp(batch: int, seconds: float) -> tuple[int, float]:
    """The sequential CVRP environment of MAEnvs4VRP, vehicles in index order."""
    from maenvs4vrp.environments.cvrp.env import Environment
    from maenvs4vrp.environments.cvrp.env_agent_reward import DenseReward
    from maenvs4vrp.environments.cvrp.env_agent_selector import AgentSelector
    from maenvs4vrp.environments.cvrp.instances_generator import InstanceGenerator
    from maenvs4vrp.environments.cvrp.observations import Observations

    env = Environment(
        instance_generator_object=InstanceGenerator(batch_size=batch),
        obs_builder_object=Observations(),
        agent_selector_object=AgentSelector(),
        reward_evaluator=DenseReward(),
        seed=0,
    )
    steps, stepping = 0, 0.0
    while stepping < seconds:
        td = env.reset_agent_select_observe(
            num_agents=25,
            num_nodes=CUSTOMERS + 1,
            obs_list=["action_mask", "agent", "nodes_dynamic"],
        )
        while not td["done"].all():
            td = env.sample_action(td)
            steps += int((~td["done"]).sum())
            start = time.perf_counter()
            td = env.step_agent_select_observe(td)
            stepping += time.perf_counter() - start
    return steps, stepping


def main() -> None:
    """Measure one package."""
    parser = argparse.ArgumentParser(description="CVRP100 steps per second")
    parser.add_argument("package", choices=("fleetgym", "rl4co", "maenvs4vrp"))
    parser.add_argument("--batch", type=int, nargs="+", default=[1])
    parser.add_argument("--seconds", type=float, default=5.0)
    args = parser.parse_args()
    for batch in args.batch:
        run = globals()[args.package]
        run(batch, 0.5)  # warm up
        steps, stepping = run(batch, args.seconds)
        call = 1e6 * stepping * batch / steps
        rate = steps / stepping
        print(f"{args.package:11} batch {batch:5d}: {rate:10.0f} steps/s, {call:7.0f} us/call")


if __name__ == "__main__":
    main()
