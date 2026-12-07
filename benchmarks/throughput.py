"""Steps per second of FleetGym on settings of published papers (one process, random valid actions).

Usage::

    python benchmarks/throughput.py                 # every setting
    python benchmarks/throughput.py --profile vcsd  # where the time goes in one setting

Instances are written to a temporary folder by the examples' own generators; nothing is downloaded.
"""

from __future__ import annotations

import argparse
import cProfile
import importlib.util
import pstats
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

import fleetgym as fg

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _instances(folder: str):
    """The ``instances`` module of an example."""
    path = EXAMPLES / folder / "instances.py"
    spec = importlib.util.spec_from_file_location(f"bench_{folder}", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cvrp(n: int) -> Callable[[Path], fg.FleetGymEnv]:
    """Kool et al. (2019): one vehicle at a time builds its route, n customers, all known."""

    def make(root: Path) -> fg.FleetGymEnv:
        _instances("11_cvrp_kool").write_kool(root, n_instances=4, seed=0)
        return fg.make_preset("kool2019-cvrp", instances=root, n=n)  # type: ignore[return-value]

    return make


def vcsd(root: Path) -> fg.FleetGymEnv:
    """Dastpak et al.: 3 vehicles, about 23 customers, stochastic demands, split deliveries."""
    _instances("09_vrp_vcsd").write_vcsd(root, n_instances=4, seed=0)
    return fg.make_preset("dastpak2022-vcsd", instances=root)  # type: ignore[return-value]


def ulmer(root: Path) -> fg.FleetGymEnv:
    """Ulmer et al. (2016): one vehicle, requests during the day, accept or reject."""
    _instances("15_dvrp_ulmer").write_ulmer(root, n_instances=4)
    return fg.make_preset("ulmer2016-vrpssr", instances=root)  # type: ignore[return-value]


def joe_lau(root: Path) -> fg.FleetGymEnv:
    """Joe and Lau (2020): planned routes, each new order is assigned to a vehicle."""
    _instances("22_dvrp_joe_lau").write_days(root, n_days=4)
    return fg.make_preset("joelau2020-dvrpsc", instances=root)  # type: ignore[return-value]


SETTINGS: dict[str, Callable[[Path], fg.FleetGymEnv]] = {
    "cvrp20": cvrp(20),
    "cvrp100": cvrp(100),
    "vcsd": vcsd,
    "ulmer": ulmer,
    "joe_lau": joe_lau,
}


def play(env: fg.FleetGymEnv, seconds: float) -> tuple[int, int, float, float]:
    """Random valid actions for ``seconds``: steps, episodes, time in steps and time in resets."""
    rng = np.random.default_rng(0)
    steps = episodes = 0
    stepping = resetting = 0.0
    while stepping + resetting < seconds:
        start = time.perf_counter()
        _, info = env.reset(seed=episodes)
        resetting += time.perf_counter() - start
        done, episodes = False, episodes + 1
        while not done:
            action = int(rng.choice(np.flatnonzero(info["action_mask"])))
            start = time.perf_counter()
            _, _, done, _, info = env.step(action)
            stepping += time.perf_counter() - start
            steps += 1
    return steps, episodes, stepping, resetting


def main() -> None:
    """Measure every setting, or profile one."""
    parser = argparse.ArgumentParser(description="FleetGym steps per second")
    parser.add_argument("settings", nargs="*", default=list(SETTINGS), help=", ".join(SETTINGS))
    parser.add_argument("--seconds", type=float, default=5.0, help="time per setting")
    parser.add_argument("--profile", action="store_true", help="print where the time goes")
    args = parser.parse_args()
    columns = ("setting", "nodes", "steps/s", "us/step", "ms/reset", "steps/day")
    print("{:10} {:>5} {:>8} {:>8} {:>9} {:>9}".format(*columns))
    for name in args.settings:
        with tempfile.TemporaryDirectory() as folder:
            env = SETTINGS[name](Path(folder))
            play(env, 0.5)  # warm up
            profiler = cProfile.Profile() if args.profile else None
            if profiler is not None:
                profiler.enable()
            steps, episodes, stepping, resetting = play(env, args.seconds)
            if profiler is not None:
                profiler.disable()
            print(
                f"{name:10} {env.max_nodes:5d} {steps / (stepping + resetting):8.0f} "
                f"{1e6 * stepping / steps:8.0f} {1e3 * resetting / episodes:9.2f} "
                f"{steps / episodes:9.1f}"
            )
            if profiler is not None:
                pstats.Stats(profiler, stream=sys.stdout).sort_stats("tottime").print_stats(28)


if __name__ == "__main__":
    main()
