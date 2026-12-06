"""Custom decision layers (ADR 0043), with the layers of example 23."""

from __future__ import annotations

import importlib.util
import itertools
import json
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

import fleetgym as fg
from fleetgym.baselines import NearestNeighbor
from fleetgym.baselines.protocol import run_episode
from fleetgym.cli.__main__ import main
from fleetgym.constraints.base import CONSTRAINT_CLASSES
from fleetgym.data import Instance
from fleetgym.errors import ConfigError, InfeasibleActionError, NotInScopeError
from fleetgym.plugins import PluginError
from fleetgym.sim.layers import DECISION_LAYER_CLASSES, LAYER_RULE_CLASSES
from fleetgym.spec.registries import CONSTRAINTS, DECISION_LAYERS, LAYER_RULES
from fleetgym.testing.non_anticipativity import AnticipationError, check_non_anticipativity
from fleetgym.testing.random_play import random_masked_rollout
from fleetgym.testing.validator import validate

PATH = Path(__file__).parents[2] / "examples" / "23_decision_layers" / "plugins.py"


REGISTRIES = {
    "loading": (DECISION_LAYERS, DECISION_LAYER_CLASSES),
    "outsource": (DECISION_LAYERS, DECISION_LAYER_CLASSES),
    "earliest_deadline": (LAYER_RULES, LAYER_RULE_CLASSES),
    "max_waits": (CONSTRAINTS, CONSTRAINT_CLASSES),
}


def _unregister() -> None:
    for name, registries in REGISTRIES.items():
        for registry in registries:
            if name in registry:
                registry.unregister(name)


@pytest.fixture(scope="module", autouse=True)
def plugins() -> Iterator[ModuleType]:
    """The plugins of example 23, registered for this module only."""
    _unregister()
    module_spec = importlib.util.spec_from_file_location("example_layers", PATH)
    assert module_spec is not None
    assert module_spec.loader is not None
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    yield module
    _unregister()


def wait_action(env) -> int:
    """The last action."""
    return env.interface.n_actions - 1


def day(
    release: list[float],
    *,
    x: list[float] | None = None,
    vehicles: int = 2,
    capacity: float = 10.0,
    close: list[float] | None = None,
) -> Instance:
    n = len(release)
    at = np.r_[0.0, x if x is not None else 10.0 * np.arange(1, n + 1)]
    table = {"release": release, "site": list(range(1, n + 1))}
    if close is not None:
        table |= {"tw_open": release, "tw_close": close}
    return Instance(
        name="day",
        source="test",
        demands=np.r_[0.0, np.ones(n)],
        coords=np.c_[at, np.zeros(n + 1)],
        time_windows=np.tile([0.0, 200.0], (n + 1, 1)),
        vehicle_types=({"capacity": capacity, "count": vehicles},),
        distributions={"requests": table},
    )


def make(instance: Instance, *, layers=None, wait=5, requests=None, **kwargs):
    spec = {
        "extends": "DVRP-v1",
        "network": {"rounding": "none"},
        "fleet": {"sizing": "fixed", "multi_trip": True},
        "constraints": {"time_windows": {"mode": "hard"}},
        "dynamics": {
            "arrivals": {"process": "replay"},
            "initial_requests": "none",
            "cutoff": 100.0,
            "max_requests": 8,
        },
        "decisions": {
            "requests": requests,
            "layers": layers if layers is not None else {"loading": {"by": "agent"}},
            "routing": {"decide": "next_node", "by": "agent", "when": "vehicle_free", "wait": wait},
        },
        "objective": {"distance": 1.0, "rejected": 50.0, "unserved": 50.0},
    }
    return fg.make(spec, instance=instance, debug=True, **kwargs)


def static(customers: int = 3, *, sizing: str = "fixed", layers=None):
    at = 10.0 * np.arange(customers + 1)
    instance = Instance(
        name="static",
        source="test",
        demands=np.r_[0.0, np.ones(customers)],
        coords=np.c_[at, np.zeros(customers + 1)],
        capacity=10.0,
        vehicle_types=({"capacity": 10.0} | ({"count": 1} if sizing == "fixed" else {}),),
        extra={"outsourcing_costs": np.r_[0.0, 7.0 * np.ones(customers)]},
    )
    routing = {"decide": "next_node", "by": "agent"}
    routing["when"] = "vehicle_free" if sizing == "fixed" else "sequential"
    spec = {
        "extends": "CVRP-v1",
        "network": {"rounding": "none"},
        "fleet": {"sizing": sizing},
        "constraints": {"outsourcing": {"cost": "per_customer", "value": "from_instance"}},
        "decisions": {
            "layers": layers or {"outsource": {"by": "agent", "when": "start_of_day"}},
            "routing": routing,
        },
        "objective": {"distance": 1.0, "outsourcing": 1.0, "unserved": 100.0},
    }
    return fg.make(spec, instance=instance, debug=True)


def report(env):
    return validate(env.event_log, env.problem_spec, env.base_instance, scenario=env.scenario)


def rows(env, kind: str) -> list[dict]:
    return [r for r in env.event_log.rows if r["kind"] == kind]


def _wait_forever(env) -> None:
    for _ in range(100):
        env.step(wait_action(env))


def audit_loading(env) -> int:
    """The loading rule, from the log alone: one van per parcel, loaded there after its release."""
    released = {r["node"]: r["time"] for r in rows(env, "request")}
    at_depot, van, board = dict.fromkeys(range(99), True), {}, {}
    delivered = 0
    for r in env.event_log.rows:
        if r["kind"] == "layer" and r["action"] > 0:
            parcel, vehicle = r["action"], r["vehicle"]
            assert at_depot[vehicle]
            assert parcel not in van
            assert released[parcel] <= r["time"]
            van[parcel] = vehicle
            board.setdefault(vehicle, set()).add(parcel)
        elif r["kind"] == "depart":
            at_depot[r["vehicle"]] = False
            if r["node"] == 0:
                assert not board.get(r["vehicle"])  # everything was delivered
        elif r["kind"] == "arrive" and r["node"] == 0:
            at_depot[r["vehicle"]] = True
        elif r["kind"] == "service_start":
            board[r["vehicle"]].remove(r["node"])
            delivered += 1
    return delivered


# ---------------------------------------------------------------- loading (vehicle_free)


def test_a_trip_step_by_step():
    env = make(day([0.0, 0.0, 0.0]))
    obs, info = env.reset(seed=0)
    assert (info["epoch_kind"], info["vehicle"], info["time"]) == ("loading", 0, 0.0)
    assert np.flatnonzero(info["action_mask"]).tolist() == [0, 1, 2, 3]
    assert obs["epoch_kind"].tolist() == [0, 0, 0, 1]
    env.step(1)
    obs, reward, _, _, info = env.step(3)
    assert reward == 0.0
    assert obs["layers"][:4, 0].tolist() == [0.0, 1.0, 0.0, 1.0]
    assert np.flatnonzero(info["action_mask"]).tolist() == [0, 2]
    _, _, _, _, info = env.step(0)  # done
    assert (info["epoch_kind"], info["vehicle"], info["time"]) == ("routing", 0, 0.0)
    assert np.flatnonzero(info["action_mask"]).tolist() == [1, 3]  # on board; no wait, no depot
    _, _, _, _, info = env.step(3)
    assert (info["epoch_kind"], info["vehicle"]) == ("loading", 1)
    assert np.flatnonzero(info["action_mask"]).tolist() == [0, 2]  # 1 and 3 left with van 0


def test_two_vans_cannot_deliver_the_same_parcel():
    env = make(day([0.0, 0.0, 0.0], x=[10.0, -10.0, 30.0]))
    env.reset(seed=0)
    for action in (1, 3, 0, 1, 2):  # van 0 loads 1 and 3 and leaves for 1; van 1 loads 2
        _, _, _, _, info = env.step(action)
    assert info["vehicle"] == 1
    assert np.flatnonzero(info["action_mask"]).tolist() == [2]


def test_a_van_on_the_road_cannot_take_a_new_parcel():
    env = make(day([0.0, 5.0], vehicles=1))
    env.reset(seed=0)
    for action in (1, 1):  # nothing else fits the moment: loading ends by itself
        _, _, _, _, info = env.step(action)
    assert info["time"] == 10.0
    assert np.flatnonzero(info["action_mask"]).tolist() == [0, wait_action(env)]


def test_parcels_that_cannot_all_be_delivered_cannot_be_loaded_together():
    env = make(day([0.0, 0.0], x=[40.0, -40.0], close=[50.0, 50.0]))
    _, info = env.reset(seed=0)
    assert info["action_mask"][[1, 2]].all()
    _, _, _, _, info = env.step(1)
    assert info["epoch_kind"] == "routing"  # parcel 2 no longer fits: loading is over
    assert np.flatnonzero(info["action_mask"]).tolist() == [1]


def test_capacity_limits_the_load():
    env = make(day([0.0, 0.0, 0.0], capacity=2.0))
    env.reset(seed=0)
    env.step(1)
    _, _, _, _, info = env.step(2)
    assert info["epoch_kind"] == "routing"


@pytest.mark.parametrize("by", ["agent", {"rule": "earliest_deadline"}])
@pytest.mark.parametrize("wait", ["next_event", 5])
def test_random_days(by, wait):
    delivered = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        release = np.sort(rng.integers(0, 90, 7).astype(float))  # with ties
        instance = day(
            release.tolist(),
            x=rng.integers(-30, 31, 7).astype(float).tolist(),
            capacity=3.0,
            close=(release + rng.integers(20, 110, 7)).tolist(),
        )
        env = make(instance, layers={"loading": {"by": by}}, wait=wait)
        random_masked_rollout(env, rng, seed=seed)
        assert report(env).ok, report(env).violations
        delivered += audit_loading(env)
    assert delivered > 80


def test_with_a_rule_the_agent_only_routes():
    env = make(day([0.0, 0.0, 7.0]), layers={"loading": {"by": {"rule": "earliest_deadline"}}})
    _, info = env.reset(seed=0)
    kinds, done = set(), False
    while not done:
        kinds.add(info["epoch_kind"])
        _, _, done, _, info = env.step(int(np.flatnonzero(info["action_mask"])[0]))
    assert kinds == {"routing"}
    assert rows(env, "layer")


def test_the_deliverability_check_against_all_orders(plugins):
    rng = np.random.default_rng(1)
    answers = []
    for _ in range(300):
        n = int(rng.integers(1, 6))
        release = np.zeros(n)
        instance = day(
            release.tolist(),
            x=rng.integers(-30, 31, n).astype(float).tolist(),
            close=rng.integers(10, 150, n).astype(float).tolist(),
        )
        env = make(instance)
        env.reset(seed=0)
        info = env.simulator.info
        windows = info.time_windows
        assert windows is not None

        def feasible(order, info=info, windows=windows):
            node, t = 0, 0.0
            for stop in order:
                t = max(t + info.travel_times[node, stop], windows[stop, 0])
                if t > windows[stop, 1]:
                    return False
                node = stop
            return t + info.travel_times[node, 0] <= windows[0, 1]

        expected = any(feasible(o) for o in itertools.permutations(range(1, n + 1)))
        answers.append(expected)
        assert plugins.deliverable(info, 0, 0.0, frozenset(range(1, n + 1))) == expected
    assert 50 < sum(answers) < 250


def test_best_value_matches_an_independent_enumeration():
    """One van, two orders known at 0, one at 12: the most deliveries over every action sequence."""
    release, at, close = [0.0, 0.0, 12.0], [10.0, 25.0, -10.0], [12.0, 60.0, 40.0]

    def best(env) -> int:
        if env.epoch is None:
            return len(rows(env, "service_start"))
        value = 0
        for action in np.flatnonzero(env.action_masks()):
            twin = env.clone()
            twin.step(int(action))
            value = max(value, best(twin))
        return value

    env = make(day(release, x=at, close=close, vehicles=1), wait=12)
    env.reset(seed=0)

    # By hand, trips of a van that starts when it is at the depot, on a grid of 1 time unit.
    sites = {i + 1: (release[i], at[i], close[i]) for i in range(3)}

    def trips(t: float, left: frozenset[int]) -> int:
        if t > 200:
            return 0
        value = trips(t + 1, left) if t < 100 else 0
        known = [i for i in left if sites[i][0] <= t]
        for size in range(1, len(known) + 1):
            for order in itertools.permutations(known, size):
                now, where, ok = t, 0.0, True
                for i in order:
                    now += abs(sites[i][1] - where)
                    where = sites[i][1]
                    ok &= now <= sites[i][2]
                if ok:
                    value = max(value, size + trips(now + abs(where), left - set(order)))
        return value

    assert best(env) == trips(0.0, frozenset(sites)) == 2


def test_layers_with_request_decisions():
    env = make(day([0.0, 3.0, 3.0]), requests={"decide": "accept_reject", "by": "agent"})
    for seed in range(10):
        random_masked_rollout(env, np.random.default_rng(seed), seed=seed)
        assert report(env).ok, report(env).violations
        audit_loading(env)
        loaded = {r["action"] for r in rows(env, "layer")} - {0}
        assert not loaded & {r["node"] for r in rows(env, "reject")}


def test_snapshots_forks_and_hidden_information():
    spec_env = make(day([0.0, 0.0, 30.0]))
    spec_env.reset(seed=0)
    spec_env.step(1)
    twin = spec_env.clone()
    twin.step(2)
    assert spec_env.simulator.info.layer("loading")["van"] == {1: 0}  # not shared
    assert twin.simulator.info.layer("loading")["van"] == {1: 0, 2: 0}
    poisson = spec_env.problem_spec.to_dict()
    poisson["dynamics"] |= {"arrivals": {"process": "poisson", "rate": 0.05}, "max_requests": 60}
    poisson["dynamics"]["request_class"] = {"location": {"dist": "nodes"}}
    env = fg.make(poisson, instance=day([0.0, 0.0, 0.0], x=[10.0, -10.0, 20.0]))
    assert check_non_anticipativity(env, seed=3) > 5


def test_a_leaking_layer_is_caught(plugins):
    @fg.register_decision_layer("test_leak")
    class Leak(plugins.Loading):
        def observe(self, state, info, vehicle):
            release = self.problem.instance.extra["_release"]
            return np.full(info.n_nodes, np.sum(release[np.isfinite(release)]))

    try:
        spec = make(day([0.0, 0.0, 30.0]), layers={"test_leak": {}}).problem_spec.to_dict()
        spec["dynamics"] |= {"arrivals": {"process": "poisson", "rate": 0.05}, "max_requests": 60}
        spec["dynamics"]["request_class"] = {"location": {"dist": "nodes"}}
        with pytest.raises(AnticipationError):
            check_non_anticipativity(fg.make(spec, instance=day([0.0, 0.0, 0.0])), seed=3)
    finally:
        DECISION_LAYERS.unregister("test_leak")
        DECISION_LAYER_CLASSES.unregister("test_leak")


# ---------------------------------------------------------------- outsourcing (start_of_day)


@pytest.mark.parametrize("sizing", ["fixed", "unlimited"])
def test_outsourcing_once_before_the_routes(sizing: str):
    env = static(sizing=sizing)
    _, info = env.reset(seed=0)
    assert (info["epoch_kind"], info["vehicle"]) == ("outsource", None)
    _, reward, _, _, info = env.step(3)
    assert reward == -7.0
    assert info["costs"] == {"outsourcing": 7.0}
    assert np.flatnonzero(info["action_mask"]).tolist() == [0, 1, 2]
    _, _, _, _, info = env.step(0)
    kinds, done = [], False
    for action in (1, 2, 0):
        assert not done
        kinds.append(info["epoch_kind"])
        _, _, done, _, info = env.step(action)
    assert done
    assert kinds == ["routing"] * 3  # never asked again
    assert info["total_costs"]["outsourcing"] == 7.0
    assert info["total_costs"]["distance"] == 40.0
    assert report(env).ok, report(env).violations


def test_everything_can_be_outsourced():
    env = static(2)
    env.reset(seed=0)
    env.step(1)
    _, _, done, _, _ = env.step(2)
    assert done
    assert report(env).ok, report(env).violations


def test_the_validator_checks_what_a_layer_closes():
    env = static()
    env.reset(seed=0)
    done = False
    for action in (3, 0, 1, 2, 0):
        _, _, done, _, _ = env.step(action)
    assert done
    log = env.event_log.copy()
    row = next(r for r in log.rows if r["kind"] == "outsource")
    row["node"] = 1  # visited later
    broken = validate(log, env.problem_spec, env.base_instance)
    assert {v.code for v in broken.violations} & {"double_service", "coverage"}


# ---------------------------------------------------------------- errors and limits


def test_layers_need_agent_routing_and_one_agent():
    with pytest.raises(ConfigError, match="next_node"):
        fg.load_spec({"extends": "DVRP-v1", "decisions": {"layers": {"loading": {}}}})
    with pytest.raises(ConfigError, match="unknown decision layer 'lodging'"):
        make(day([0.0]), layers={"lodging": {}})
    spec = make(day([0.0])).problem_spec
    with pytest.raises(NotInScopeError, match="multi-agent"):
        fg.make_multi(spec, instance=day([0.0]))


def test_an_invalid_option_is_explained():
    env = make(day([0.0, 50.0]))
    env.reset(seed=0)
    with pytest.raises(InfeasibleActionError, match="loading layer"):
        env.step(2)


def test_baselines_name_the_layer_they_do_not_decide():
    with pytest.raises(InfeasibleActionError, match="loading layer"):
        run_episode(make(day([0.0])), NearestNeighbor(), seed=0)
    env = make(day([0.0, 4.0]), layers={"loading": {"by": {"rule": "earliest_deadline"}}})
    run_episode(env, NearestNeighbor(), seed=0)
    assert audit_loading(env) == 2


@pytest.mark.parametrize(
    ("method", "value", "message"),
    [
        ("options", lambda n: np.zeros(n, dtype=bool), "no valid option"),
        ("options", lambda n: np.ones(n + 1, dtype=bool), "one boolean per node"),
        ("restrict", lambda n: np.zeros(n, dtype=bool), "no action"),
    ],
)
def test_a_broken_layer_is_named(plugins, monkeypatch, method, value, message):
    env = make(day([0.0, 0.0], vehicles=1))
    if method == "restrict":
        env.reset(seed=0)
        env.step(1)
        env.step(0)
        original = plugins.Loading.restrict

        def stuck(self, state, info, vehicle, nodes):
            if info.vehicle(vehicle).node != 0:
                return np.zeros_like(nodes)
            return original(self, state, info, vehicle, nodes)

        monkeypatch.setattr(plugins.Loading, "restrict", stuck)
        env.step(1)
        with pytest.raises(PluginError, match=message):  # once it can no longer wait either
            _wait_forever(env)
        return
    monkeypatch.setattr(plugins.Loading, "due", lambda *a: True)
    monkeypatch.setattr(plugins.Loading, method, lambda self, s, info, v: value(info.n_nodes))
    with pytest.raises(PluginError, match=f"loading.*{message}"):
        env.reset(seed=0)


def test_the_spec_round_trips_and_explains():
    spec = make(day([0.0]), layers={"loading": {"by": {"rule": "earliest_deadline"}}}).problem_spec
    again = fg.load_spec(json.loads(json.dumps(spec.to_dict())))
    assert again.content_hash() == spec.content_hash()
    from fleetgym.spec.explain import explain

    text = explain(spec)
    assert "loading (custom layer)" in text
    assert "earliest_deadline" in text
    assert "exactly 5" in text


def test_max_waits_and_release_times():
    env = make(day([0.0, 12.0]), layers={"loading": {"by": {"rule": "earliest_deadline"}}})
    env.reset(seed=0)
    release = env.simulator.info.release_times
    assert release[1] == 0.0
    assert np.isnan(release[[0, 2]]).all()  # the depot, and a request that has not arrived


def test_the_command_line_loads_plugins(tmp_path, capsys):
    _unregister()
    spec = tmp_path / "sdd.yaml"
    spec.write_text(
        "extends: DVRP-v1\n"
        "constraints: {max_waits: {max: 3}}\n"
        "decisions:\n"
        "  requests: null\n"
        "  layers: {loading: {by: agent}}\n"
        "  routing: {decide: next_node, by: agent, when: vehicle_free, wait: 5}\n"
        "objective: {distance: 1.0, unserved: 100.0}\n",
        encoding="utf-8",
    )
    assert main(["explain", str(spec)]) == 1
    assert "--plugins" in capsys.readouterr().err
    assert main(["explain", str(spec), "--plugins", str(PATH)]) == 0
    assert "loading (custom layer)" in capsys.readouterr().out
    assert main(["explain", str(spec), "--plugins", str(tmp_path / "no.py")]) == 1
