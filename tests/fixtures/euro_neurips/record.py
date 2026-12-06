"""Record runs of the official EURO-NeurIPS 2022 environment (maintainer tool, not a test).

Run it with the official repository's own Python (numpy 1.26) after building its HGS solver::

    git clone https://github.com/ortec/euro-neurips-vrp-2022-quickstart.git
    make -C euro-neurips-vrp-2022-quickstart/baselines/hgs_vrptw all
    python record.py euro-neurips-vrp-2022-quickstart runs.json

For each instance it stores, per kept order, the customers its location, window, demand and
service time come from (indices, not the data, which are CC BY-NC), and for each official baseline
strategy the must-go orders, routes and cost of every epoch.
"""

# pyright: reportMissingImports=false

import json
import os
import sys
import tempfile
from pathlib import Path

FIRST_EPOCHS = {0, 1, 2}  # one instance for each first epoch of the day

repo, output = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
sys.path.insert(0, str(repo))
os.chdir(repo)  # the solver's path is relative to the repository

import numpy as np  # noqa: E402
import tools  # noqa: E402
from baselines.strategies import STRATEGIES  # noqa: E402
from environment import VRPEnvironment  # noqa: E402
from solver import solve_static_vrptw  # noqa: E402


class Recorder:
    """A random generator that remembers its integer draws."""

    def __init__(self, rng):
        self.rng, self.draws = rng, []

    def integers(self, *args, **kwargs):
        self.draws.append(self.rng.integers(*args, **kwargs))
        return self.draws[-1]


def run(instance, strategy):
    env = VRPEnvironment(seed=1, instance=instance, epoch_tlim=10_000)
    default_rng = np.random.default_rng
    recorder = Recorder(default_rng(1))
    np.random.default_rng = lambda seed=None: recorder
    obs, info = env.reset()
    np.random.default_rng = default_rng
    rng, epochs, done = default_rng(1), [], False
    with tempfile.TemporaryDirectory() as tmp:
        while not done:
            pending = obs["epoch_instance"]
            chosen = STRATEGIES[strategy](pending, rng)
            routes, _ = list(solve_static_vrptw(chosen, time_limit=3, tmp_dir=tmp + "/s", seed=1))[
                -1
            ]
            routes = [chosen["request_idx"][route].tolist() for route in routes]
            epoch = {
                "time": int(obs["planning_starttime"]),
                "must_go": pending["request_idx"][pending["must_dispatch"]].tolist(),
                "routes": routes,
            }
            obs, reward, done, step = env.step([np.array(route) for route in routes])
            assert step["error"] is None, step
            epochs.append({**epoch, "cost": int(-reward)})
    day = env.get_hindsight_problem()
    rows, k = [], 1
    for e in range(0, len(recorder.draws), 4):
        for site, window, demand, service in np.array(recorder.draws[e : e + 4]).T + 1:
            kept = (
                k < len(day["customer_idx"])
                and day["customer_idx"][k] == site
                and (day["time_windows"][k] == instance["time_windows"][window]).all()
                and day["demands"][k] == instance["demands"][demand]
                and day["service_times"][k] == instance["service_times"][service]
                and day["release_times"][k] == 3600 * (info["start_epoch"] + e // 4 + 1)
            )
            if kept:
                rows.append([int(site), int(window), int(demand), int(service)])
                k += 1
    assert k == len(day["customer_idx"])
    release = day["release_times"][1:].tolist()
    return info, rows, release, epochs


records = []
for path in sorted((repo / "instances").glob("ORTEC-*.txt")):
    instance = tools.read_vrplib(str(path))
    first = int(max((instance["time_windows"][1:, 0].min() - 3600) // 3600, 0))
    if first not in FIRST_EPOCHS:
        continue
    FIRST_EPOCHS.remove(first)
    record = {"instance": path.stem, "strategies": {}}
    for strategy in ("greedy", "lazy", "random"):
        info, rows, release, epochs = run(instance, strategy)
        record.update(rows=rows, release=release, epochs=[info["start_epoch"], info["end_epoch"]])
        record["strategies"][strategy] = epochs
        print(path.stem, strategy, sum(e["cost"] for e in epochs), len(epochs), flush=True)
    records.append(record)
output.write_text(json.dumps(records, separators=(",", ":")) + "\n")
