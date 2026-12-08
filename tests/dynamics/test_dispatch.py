"""Periodic dispatch (`routing.action: dispatch`)."""

import gymnasium as gym
import numpy as np
import pytest

import fleetgym as fg
from fleetgym.envs.env import FleetGymEnv
from fleetgym.errors import ConfigError, InfeasibleActionError, NotInScopeError
from fleetgym.interfaces.dispatch import DispatchInterface
from fleetgym.sim.decisions import SetPlan
from fleetgym.sim.dispatch import DispatchSimulator
from fleetgym.sim.state import RequestStatus
from fleetgym.spec import load_spec
from fleetgym.testing.env_checker import check_env
from fleetgym.testing.non_anticipativity import check_non_anticipativity
from fleetgym.testing.random_play import random_masked_rollout, random_valid_action
from tests.dynamics.test_planned import DYN

PERIOD = 60


def spec(**changes):
    data = {
        **DYN,
        "fleet": {
            "sizing": "unlimited",
            "types": [{"name": "v", "capacity": "from_instance", "count": None}],
        },
        "decisions": {
            "requests": None,
            "routing": {"by": "agent", "decide": "dispatch", "when": "periodic", "period": PERIOD},
            "commitment": "route",
        },
        "objective": {"distance": 1.0, "unserved": 100.0, "rejected": 100.0},
    }
    data.update(changes)
    return load_spec(data)


def sim_of(env: FleetGymEnv) -> DispatchSimulator:
    assert isinstance(env.simulator, DispatchSimulator)
    return env.simulator


def test_spec_rules():
    s = spec()
    assert s.decisions.interface == "dispatch"
    assert s.decisions.routing.builder is not None
    assert s.decisions.routing.builder.name == "cheapest_insertion"
    bad = {"routing": {"by": "agent", "decide": "dispatch", "when": "vehicle_free"}}
    with pytest.raises(ConfigError, match="periodic"):
        load_spec({**DYN, "decisions": bad})
    with pytest.raises(ConfigError, match="`commitment: route` applies"):
        load_spec(
            {
                **DYN,
                "decisions": {
                    "requests": None,
                    "routing": {"decide": "next_node"},
                    "commitment": "route",
                },
            }
        )


def test_action_space_and_paired_masks():
    env = fg.make(spec())
    env.reset(seed=0)
    assert isinstance(env.action_space, gym.spaces.MultiBinary)
    sim = sim_of(env)
    can, must = sim.dispatch_options()
    pairs = env.action_masks().reshape(-1, 2)
    n = can.size
    np.testing.assert_array_equal(pairs[:n, 1], can)
    np.testing.assert_array_equal(pairs[:n, 0], ~must)
    assert not pairs[n:, 1].any() and pairs[n:, 0].all()
    assert not (must & ~can).any()  # a must-go request is dispatchable


def test_epochs_are_periodic_and_the_last_forces_everything():
    env = fg.make(spec())
    env.reset(seed=0)
    sim = sim_of(env)
    times = sim.epoch_times
    assert np.allclose(np.diff(times[:-1]), PERIOD) and times[-1] >= times[-2]
    rng = np.random.default_rng(0)
    while env.epoch is not None:
        assert any(abs(env.epoch.time - t) < 1e-9 for t in times)
        if sim.is_final():
            can, must = sim.dispatch_options()
            np.testing.assert_array_equal(can, must)
        env.step(random_valid_action(env, rng))


def test_waiting_with_a_must_go_request_is_refused():
    env = fg.make(spec())
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    while env.epoch is not None and not sim_of(env).dispatch_options()[1].any():
        env.step(random_valid_action(env, rng))
    if env.epoch is None:
        pytest.skip("no must-go request in this episode")
    with pytest.raises(InfeasibleActionError, match="must-go"):
        env.step(np.zeros(env.max_nodes, dtype=np.int8))
    repaired = fg.make(spec(), invalid_action="repair")
    repaired.set_state(env.get_state())
    _, _, _, _, info = repaired.step(np.zeros(env.max_nodes, dtype=np.int8))
    assert "repaired_action" in info


def test_dispatched_requests_leave_on_new_committed_routes():
    env = fg.make(spec())
    env.reset(seed=1)
    sim = sim_of(env)
    can, _ = sim.dispatch_options()
    action = can.astype(np.int8)
    action = np.pad(action, (0, env.max_nodes - action.size))
    before = len(sim.state.vehicles)
    env.step(action)
    new = sim.state.vehicles[before:]
    assert new and all(v.route_start is not None or v.plan for v in new)
    dispatched = set(np.flatnonzero(can).tolist())
    for node in dispatched:
        assert sim.state.request_status[node] in (RequestStatus.ASSIGNED, RequestStatus.SERVED)


@pytest.mark.parametrize("seed", range(3))
def test_rollouts_validate(seed):
    s = spec()
    env = fg.make(s)
    random_masked_rollout(env, np.random.default_rng(seed), seed=seed)
    from fleetgym.testing.validator import validate

    report = validate(env.event_log, s, env.base_instance, scenario=env.scenario)
    assert report.ok, report.violations[:3]


def test_env_checks_and_non_anticipativity():
    check_env(spec(), n_rollouts=2)
    assert check_non_anticipativity(fg.make(spec()), seed=0, n_forks=2) > 0


def test_step_plan_submits_routes_and_checks_must_go():
    env = fg.make(spec())
    env.reset(seed=1)
    sim = sim_of(env)
    can, must = sim.dispatch_options()
    singles = tuple((int(n),) for n in np.flatnonzero(can))
    env.step_plan(SetPlan(singles))  # every dispatchable request on its own route
    if env.epoch is None:
        return
    can, must = sim_of(env).dispatch_options()
    if must.any():
        with pytest.raises(InfeasibleActionError, match="must-go"):
            env.step_plan(SetPlan(()))


def test_validator_enforces_route_commitment():
    from fleetgym.testing.validator import validate

    s = spec()
    env = fg.make(s)
    random_masked_rollout(env, np.random.default_rng(2), seed=2)
    log = env.event_log.copy()
    rows = [r for r in log.rows if r["kind"] == "plan" and r.get("node") is not None]
    by_vehicle: dict[int, list[dict]] = {}
    for r in rows:
        by_vehicle.setdefault(r["vehicle"], []).append(r)
    longer = next((rs for rs in by_vehicle.values() if len(rs) >= 2), None)
    if longer is None:
        pytest.skip("no route with two stops")
    longer[0]["node"], longer[1]["node"] = longer[1]["node"], longer[0]["node"]
    report = validate(log, s, env.base_instance, scenario=env.scenario)
    assert any(v.code == "commitment" for v in report.violations)


def test_a_fixed_fleet_is_out_of_scope():
    s = spec(fleet={"sizing": "fixed"})
    env = fg.make(s)
    with pytest.raises(NotInScopeError, match="fixed or limited"):
        env.reset(seed=0)


@pytest.mark.extras_sb3
def test_maskable_ppo_trains_on_the_dispatch_action():
    sb3_contrib = pytest.importorskip("sb3_contrib")
    env = fg.make(spec())
    model = sb3_contrib.MaskablePPO(
        "MultiInputPolicy", env, n_steps=32, batch_size=16, n_epochs=1, seed=0, verbose=0
    )
    model.learn(64)
    obs, _ = env.reset(seed=3)
    action, _ = model.predict(obs, action_masks=env.action_masks())
    interface = env.interface
    assert isinstance(interface, DispatchInterface)
    assert interface.valid(np.asarray(action, dtype=np.int8), env.action_masks())
