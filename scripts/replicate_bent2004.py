"""Greedy of Bent and Van Hentenryck (2004) against their Tables 1 to 4 (needs the `solvers` extra).

The example 20_dvrptw_bent uses average fleets and builds the first plan by insertion. The paper
starts from a local-search plan of the requests known before the day, and gives each instance the
vehicles of its own offline solution plus two. This script adds both, one at a time, with PyVRP.

Run from the repository root: ``uv run python scripts/replicate_bent2004.py <folder> --days 24``.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from pyvrp import Model
from pyvrp.stop import MaxRuntime

import fleetgym as fg
from fleetgym.data import Instance
from fleetgym.envs.env import FleetGymEnv
from fleetgym.sim.decisions import SetPlan
from fleetgym.testing.validator import validate

#: Greedy's unserved customers, averages of Tables 1 to 4 (classes 1 to 4).
PAPER = {
    "RC101": (6.20, 4.80, 6.88, 7.56),
    "RC102": (7.68, 8.16, 6.60, 7.84),
    "RC104": (11.52, 15.00, 14.12, 31.76),
}
SCALE = 1000  # PyVRP needs integers; travel is rounded up, so its plans stay feasible


def solve(
    instance: Instance, nodes: list[int], vehicles: int, seconds: float, *, min_fleet: bool = False
) -> list[list[int]]:
    """Routes that serve as many of ``nodes`` as possible, then use few vehicles or short routes."""
    coords, windows, service = instance.coords, instance.time_windows, instance.service_times
    assert coords is not None
    assert windows is not None
    assert service is not None
    assert instance.capacity is not None
    model = Model()
    ids = [0, *nodes]
    places = [model.add_location(float(coords[n, 0]), float(coords[n, 1])) for n in ids]
    model.add_depot(places[0])
    model.add_vehicle_type(
        vehicles,
        capacity=int(instance.capacity),
        tw_late=int(windows[0, 1] * SCALE),
        fixed_cost=10**8 if min_fleet else 0,
    )
    for n, place in zip(nodes, places[1:], strict=True):
        model.add_client(
            place,
            delivery=int(instance.demands[n]),
            service_duration=int(service[n] * SCALE),
            tw_early=int(windows[n, 0] * SCALE),
            tw_late=int(windows[n, 1] * SCALE),
            required=False,
            prize=10**10,
        )
    for i, a in zip(ids, places, strict=True):
        for j, b in zip(ids, places, strict=True):
            if i != j:
                length = int(np.ceil(np.hypot(*(coords[i] - coords[j])) * SCALE - 1e-6))
                model.add_edge(a, b, distance=length, duration=length)
    best = model.solve(stop=MaxRuntime(seconds), seed=0, display=False).best
    assert best.is_feasible()
    return [[nodes[a.idx] for a in route if a.is_client()] for route in best.routes()]


def released(env: FleetGymEnv, until: float) -> list[int]:
    """The day's requests released by ``until``."""
    release = np.asarray(env.problem.instance.extra["_release"])
    return [int(n) for n in np.flatnonzero(np.isfinite(release) & (release <= until)) if n > 0]


def play(env: FleetGymEnv, seed: int, plan_seconds: float) -> int:
    """Greedy's unserved customers, after ``plan_seconds`` of local search for the first plan."""
    env.reset(seed=seed)
    done, target = False, None
    while not done:
        epoch = env.epoch
        assert epoch is not None
        assert epoch.node is not None
        if plan_seconds and epoch.time <= 0:
            vehicles = env.simulator.state.vehicles
            if target is None:
                target = solve(env.problem.instance, released(env, 0), len(vehicles), plan_seconds)
            # Requests are decided one by one: submit the plan of those decided so far.
            known = {n for v in vehicles for n in v.plan} | {epoch.node}
            routes = [tuple(n for n in route if n in known) for route in target]
            routes += [()] * (len(vehicles) - len(routes))
            done = env.step_plan(SetPlan(tuple(routes)))[2]
        else:
            done = env.step(int(env.action_masks()[1]))[2]
    report = validate(env.event_log, env.problem_spec, env.base_instance, scenario=env.scenario)
    assert report.ok
    return len(env.event_log.of_kind("reject"))


def day(job: tuple[str, str, int, int]) -> tuple[float, ...]:
    """Offline vehicles, then average and own fleet, each without and with a first plan."""
    folder, problem, klass, seed = job
    spec = fg.load_preset("bent2004-dvrptw").spec(folder, problem=problem, calls=f"class{klass}")
    env = fg.make(spec)
    assert isinstance(env, FleetGymEnv)
    env.reset(seed=seed)
    base = env.base_instance
    calls = released(env, np.inf)
    offline = solve(env.problem.instance, calls, 25, 8, min_fleet=True)
    assert sum(map(len, offline)) == len(calls)  # offline, every customer is served
    fleet = tuple({**dict(t), "count": len(offline) + 2} for t in base.vehicle_types or ())
    own = fg.make(spec, instance=replace(base, n_vehicles=None, vehicle_types=fleet))
    assert isinstance(own, FleetGymEnv)
    return (len(offline), *(play(e, seed, s) for e in (env, own) for s in (0, 3)))


def main() -> None:
    """Print greedy's mean unserved customers per setting next to the paper's."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("folder", help="where to write the instances")
    parser.add_argument("--days", type=int, default=24)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).parents[1] / "examples" / "20_dvrptw_bent"))
    import instances  # pyright: ignore[reportMissingImports]

    instances.write_bent(args.folder)
    cells = [(p, k) for p in PAPER for k in (1, 2, 3, 4)]
    jobs = [(args.folder, p, k, seed) for p, k in cells for seed in range(args.days)]
    with ProcessPoolExecutor(args.workers) as pool:
        results = np.array(list(pool.map(day, jobs))).reshape(len(cells), args.days, 5)
    print("                        average fleet       own fleet")
    print("setting  offline veh.  insertion  plan  insertion  plan (95%)      paper")
    for (p, k), rows in zip(cells, results, strict=True):
        v, *m = rows.mean(axis=0)
        ci = 1.96 * rows[:, 4].std(ddof=1) / np.sqrt(args.days)
        print(
            f"{p}-{k}  {v:12.1f}  {m[0]:9.1f}  {m[1]:4.1f}  {m[2]:9.1f}  {m[3]:4.1f} ± {ci:3.1f}"
            f"  {PAPER[p][k - 1]:9.2f}"
        )


if __name__ == "__main__":
    main()
