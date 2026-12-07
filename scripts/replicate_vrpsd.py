"""The routing level of the VRP-SDO (Dastpak, Errico and Jabali, arXiv 2607.16875), Table 3.

Plays the paper's three simple policies on the authors' instances, nobody outsourced, and compares
the mean cost with the paper's. Every episode is checked by the independent validator::

    git clone https://github.com/moda707/vrp-sdo
    python scripts/replicate_vrpsd.py vrp-sdo --days 2

The paper gives demands as uniform on [mean - t, mean + t] (t = 5, or 4 for mean 5) without saying
whether they are integers; ``--continuous`` draws real numbers. Two readings of a vehicle's working
time are reported: until it stops waiting, and until its last return to the depot.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import fleetgym as fg
from fleetgym.data import Instance
from fleetgym.testing.validator import validate

#: Table 3: mean routing cost (travel plus overtime) of RP, GP and HP.
PAPER = {
    "Low_25": (2859.3, 1835.8, 1937.7),
    "Low_50": (2183.8, 1119.5, 1242.5),
    "Low_75": (1943.1, 857.9, 964.1),
    "Moderate_25": (6987.6, 4065.9, 4264.9),
    "Moderate_50": (5394.5, 2455.5, 2703.3),
    "Moderate_75": (4831.9, 1853.1, 1987.9),
    "High_25": (11226.6, 6122.1, 6448.1),
    "High_50": (8707.8, 3701.3, 4025.0),
    "High_75": (7832.6, 2779.2, 2928.8),
}
POLICIES = ("random", "greedy", "hyper_greedy")


def spec(*, continuous: bool) -> dict:
    """Section 3.3 of the paper.

    Demands are seen on arrival, what fits is served and the rest stays open, idle vehicles wait at
    the depot, and time costs 1 up to the shift length and 2 beyond.
    """
    demand = (
        {"dist": "uniform", "low": {"from_instance": "low"}, "high": {"from_instance": "high"}}
        if continuous
        else {"dist": "discrete_uniform", "center": "from_instance", "half_width": 5, "floor": 1}
    )
    return {
        "extends": "SVRP-v1",
        "network": {"type": "euclidean", "rounding": "none"},
        "fleet": {"sizing": "fixed", "multi_trip": True, "end_route": "while_others_work"},
        "constraints": {"capacity": {}, "route_duration": {"mode": "soft"}},
        "uncertainty": {"demand": {**demand, "revealed": "on_arrival"}},
        "recourse": {"capacity_failure": {"serve": "what_fits", "remainder": "open"}},
        "decisions": {
            "routing": {
                "decide": "next_node",
                "by": "agent",
                "when": "vehicle_free",
                "wait": 1,
                "wait_at": "depot",
            }
        },
        "objective": {"time": 1.0, "idle": 1.0, "overtime": 1.0, "unserved": 10_000.0},
    }


def instance(record: dict, name: str) -> Instance:
    """One customer set of the authors' files."""
    config = record["Config"]
    customers = np.array([c[1:5] for c in record["Customers"] if c[3] == 1.0])
    mean = np.r_[0.0, customers[:, 3]]
    return Instance(
        name=name,
        source="github.com/moda707/vrp-sdo",
        demands=mean,
        coords=np.vstack([np.array(config["depot"], dtype=float), customers[:, :2]]),
        vehicle_types=({"capacity": float(config["capacity"]), "count": int(config["m"])},),
        extra={"max_route_duration": float(config["duration_limit"])},
    )


def choose(policy: str, env: fg.FleetGymEnv, info: dict, rng: np.random.Generator) -> int:
    """Section 5.2.2. No early end and no preventive restocking; idle vehicles wait."""
    state = env.simulator.info
    mask = info["action_mask"]
    customers = np.flatnonzero(mask[1 : state.n_nodes]) + 1
    if not customers.size:
        return mask.size - 1 if mask[-1] else 0
    if policy == "random":
        return int(rng.choice(customers))
    vehicle = state.vehicle(info["vehicle"])
    distance = np.maximum(state.distances[vehicle.node, customers], 1e-9)
    if policy == "greedy":
        return int(customers[np.argmin(distance)])
    served = np.minimum(state.open_demands[customers], vehicle.capacity - vehicle.load)
    return int(customers[np.argmax(served / distance)])


def run(job: tuple[str, str, int, int, int, bool]) -> tuple[str, str, np.ndarray]:
    """Cost components of one policy on a slice of an instance file."""
    path, policy, first, last, days, continuous = job
    records = json.loads(Path(path).read_text())[first:last]
    rows = []
    for k, record in enumerate(records, start=first):
        env = fg.make(spec(continuous=continuous), instance=instance(record, f"{path}-{k}"))
        for day in range(days):
            seed = 1_000 * k + day
            rng = np.random.default_rng(seed)
            _, info = env.reset(seed=seed)
            done = False
            while not done:
                _, _, done, _, info = env.step(choose(policy, env, info, rng))
            check = validate(
                env.event_log, env.problem_spec, env.base_instance, scenario=env.scenario
            )
            if not check.ok:
                raise RuntimeError(f"{path} set {k} day {day}: {check.violations[:3]}")
            costs = info["total_costs"]
            assert "unserved" not in costs
            limit = record["Config"]["duration_limit"]
            back = {r["vehicle"]: r["time"] for r in env.event_log.of_kind("restock")}
            until_return = sum(t + max(t - limit, 0.0) for t in back.values())
            rows.append(
                [sum(costs.get(c, 0.0) for c in ("time", "idle", "overtime")), until_return]
            )
    return Path(path).name, policy, np.array(rows)


def main() -> None:
    """Run the comparison and print it."""
    parser = argparse.ArgumentParser(description="Table 3 of arXiv 2607.16875")
    parser.add_argument("folder", type=Path, help="clone of github.com/moda707/vrp-sdo")
    parser.add_argument("--days", type=int, default=2, help="demand realizations per customer set")
    parser.add_argument("--sets", type=int, default=500, help="customer sets per instance")
    parser.add_argument("--continuous", action="store_true", help="real instead of integer demands")
    args = parser.parse_args()
    jobs = [
        (str(args.folder / name), policy, a, min(a + 50, args.sets), args.days, args.continuous)
        for name in PAPER
        for policy in POLICIES
        for a in range(0, args.sets, 50)
    ]
    found: dict[tuple[str, str], list[np.ndarray]] = {}
    with ProcessPoolExecutor() as pool:
        for name, policy, rows in pool.map(run, jobs):
            found.setdefault((name, policy), []).append(rows)
    print(f"{'':26}{'paper':>8} | until it stops waiting | until its last return")
    for name, numbers in PAPER.items():
        for policy, paper in zip(POLICIES, numbers, strict=True):
            rows = np.vstack(found[name, policy])
            by_set = rows.reshape(-1, args.days, 2).mean(axis=1)
            mean = by_set.mean(axis=0)
            error = by_set.std(axis=0, ddof=1) / np.sqrt(len(by_set))
            print(
                f"{name:12} {policy:13}{paper:8.1f} |"
                + " |".join(
                    f" {m:8.1f} {m / paper - 1:+6.1%} ± {1.96 * e / paper:.1%}"
                    for m, e in zip(mean, error, strict=True)
                )
            )


if __name__ == "__main__":
    main()
