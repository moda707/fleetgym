"""Whole plans submitted at request epochs of planned routing (`step_plan`, ADR 0029)."""

import numpy as np
import pytest

import fleetgym as fg
from fleetgym.baselines.protocol import PolicyBase, run_episode
from fleetgym.envs.env import FleetGymEnv
from fleetgym.errors import InfeasibleActionError
from fleetgym.interfaces.accept_reject import ACCEPT, REJECT
from fleetgym.sim.decisions import SetPlan
from fleetgym.sim.planned import PlannedRoutingSimulator
from fleetgym.spec import load_spec
from fleetgym.testing.validator import validate
from tests.dynamics.test_planned import DYN
from tests.families import make_env


def spec(commitment="next_stop"):
    return load_spec(
        {
            **DYN,
            "decisions": {
                "epochs": "on_event",
                "interface": "accept_reject",
                "routing": "cheapest_insertion",
                "commitment": commitment,
            },
        }
    )


def sim_of(env: FleetGymEnv) -> PlannedRoutingSimulator:
    sim = env.simulator
    assert isinstance(sim, PlannedRoutingSimulator)
    return sim


def current(env: FleetGymEnv) -> list[list[int]]:
    return [list(v.plan) for v in sim_of(env).state.vehicles]


def with_insertion(env: FleetGymEnv) -> SetPlan | None:
    """The current plans with the request under decision inserted by the routing rule."""
    assert env.epoch is not None and env.epoch.node is not None
    node = env.epoch.node
    found = sim_of(env).insertion(node)
    if found is None:
        return None
    routes = current(env)
    routes[found.vehicle].insert(found.position, node)
    return SetPlan(tuple(tuple(r) for r in routes))


def to_accepted_request(env: FleetGymEnv, rng: np.random.Generator) -> None:
    """Accept requests until some are planned and a request epoch is open."""
    while env.epoch is not None and not any(current(env)):
        mask = env.action_masks()
        env.step(ACCEPT if mask[ACCEPT] else REJECT)
    assert env.epoch is not None and env.epoch.kind == "request"


def test_information_state_shows_plans():
    env = fg.make(spec())
    env.reset(seed=0)
    to_accepted_request(env, np.random.default_rng(0))
    info = sim_of(env).info
    for v in sim_of(env).state.vehicles:
        assert info.plan(v.index) == tuple(v.plan)
        if v.status.name == "TRAVELING" and v.node != 0:
            assert info.committed(v.index) == (v.node,)


def test_a_plan_with_the_request_accepts_it_and_one_without_rejects_it():
    env = fg.make(spec())
    env.reset(seed=0)
    to_accepted_request(env, np.random.default_rng(0))
    node = env.epoch.node  # pyright: ignore[reportOptionalMemberAccess]
    plan = with_insertion(env)
    if plan is None:
        pytest.skip("no feasible insertion at this epoch")
    before = len(env.event_log)
    env.step_plan(plan)
    rows = env.event_log.rows[before:]
    assert rows[0]["kind"] == "decision" and rows[0]["action"] == -1
    assert any(r["kind"] == "accept" and r["node"] == node for r in rows)
    if env.epoch is not None and env.epoch.kind == "request":
        rejected = env.epoch.node
        _, _, _, _, info = env.step_plan(SetPlan(tuple(tuple(r) for r in current(env))))
        assert info["costs"].get("rejected") == 1.0
        assert any(r["kind"] == "reject" and r["node"] == rejected for r in env.event_log.rows)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda routes, node: routes[:-1], "routes for"),
        (lambda routes, node: [[*r, *r] for r in routes], "twice"),
        (lambda routes, node: [[] for _ in routes], "drops accepted"),
        (lambda routes, node: [[*routes[0], 10_000], *routes[1:]], "not accepted requests"),
    ],
)
def test_invalid_plans_are_refused_without_a_trace(change, message):
    env = fg.make(spec())
    env.reset(seed=0)
    to_accepted_request(env, np.random.default_rng(0))
    routes = change(current(env), env.epoch.node)  # pyright: ignore[reportOptionalMemberAccess]
    before = len(env.event_log)
    with pytest.raises(InfeasibleActionError, match=message):
        env.step_plan(SetPlan(tuple(tuple(r) for r in routes)))
    assert len(env.event_log) == before


def test_plans_are_only_submitted_at_request_epochs_of_planned_routing():
    other = make_env("CVRP-v1")
    other.reset(seed=0)
    with pytest.raises(InfeasibleActionError, match="request epochs of planned routing"):
        other.step_plan(SetPlan(((),)))


class RandomPlans(PolicyBase):
    """Shuffles the accepted requests across vehicles; falls back to the rule when infeasible."""

    name = "random_plans"

    def __init__(self, seed: int) -> None:
        super().__init__()
        self.rng = np.random.default_rng(seed)
        self.submitted = 0

    def act(self, obs, info):
        env = self.env
        sim = sim_of(env)
        assert env.epoch is not None and env.epoch.node is not None
        requests = [n for r in current(env) for n in r] + [env.epoch.node]
        for _ in range(5):
            routes: list[list[int]] = [[] for _ in sim.state.vehicles]
            for n in self.rng.permutation(requests):
                routes[int(self.rng.integers(len(routes)))].append(int(n))
            plan = SetPlan(tuple(tuple(r) for r in routes))
            try:
                sim.check_plan(plan)
            except InfeasibleActionError:
                continue
            self.submitted += 1
            return plan
        mask = info["action_mask"]
        return ACCEPT if mask[ACCEPT] else REJECT


@pytest.mark.parametrize("seed", range(4))
def test_random_accepted_plans_give_valid_episodes(seed):
    s = spec()
    env = fg.make(s)
    policy = RandomPlans(seed)
    run_episode(env, policy, seed=seed)
    report = validate(env.event_log, s, env.base_instance, scenario=env.scenario)
    assert report.ok, report.violations[:3]
    assert policy.submitted > 0


def test_vehicle_commitment_keeps_requests_with_their_vehicle():
    env = fg.make(spec("vehicle"))
    env.reset(seed=0)
    to_accepted_request(env, np.random.default_rng(0))
    routes = current(env)
    loaded = next(v for v, r in enumerate(routes) if r)
    moved = [[] for _ in routes]
    moved[1 - loaded] = routes[loaded]
    with pytest.raises(InfeasibleActionError, match="commitment: vehicle"):
        env.step_plan(SetPlan(tuple(tuple(r) for r in moved)))


def test_validator_follows_plans_and_enforces_vehicle_commitment():
    s = spec()
    env = fg.make(s)
    run_episode(env, RandomPlans(1), seed=1)
    assert validate(env.event_log, s, env.base_instance, scenario=env.scenario).ok
    bound = spec("vehicle")
    log = env.event_log.copy()
    accepted = {r["node"]: r["vehicle"] for r in log.rows if r["kind"] == "accept"}
    moves = [
        r
        for r in log.rows
        if r["kind"] == "plan"
        and r.get("node") is not None
        and accepted.get(r["node"]) != r["vehicle"]
    ]
    if not moves:
        pytest.skip("no request changed vehicle in this episode")
    report = validate(log, bound, env.base_instance, scenario=env.scenario)
    assert any(v.code == "commitment" for v in report.violations)


def test_clones_replay_plans_identically():
    env = fg.make(spec())
    env.reset(seed=2)
    to_accepted_request(env, np.random.default_rng(2))
    twin = env.clone()
    for e in (env, twin):
        while e.epoch is not None:
            plan = with_insertion(e)
            if plan is None:
                e.step(REJECT)
            else:
                e.step_plan(plan)
    assert env.event_log.digest() == twin.event_log.digest()
