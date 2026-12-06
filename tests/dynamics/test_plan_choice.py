"""`plan_choice`: the agent picks among candidate plans (ADR 0028, 0029; M18d)."""

import numpy as np
import pytest

import fleetgym as fg
from fleetgym.errors import ConfigError
from fleetgym.interfaces.plan_choice import KEEP
from fleetgym.plugins import PluginError
from fleetgym.sim.plan_generators import PLAN_GENERATOR_CLASSES, PlanGenerator
from fleetgym.sim.routing_rules import plan_feasible
from fleetgym.sim.state import RequestStatus
from fleetgym.spec import load_spec
from fleetgym.spec.registries import PLAN_GENERATORS
from fleetgym.testing.env_checker import check_env
from fleetgym.testing.non_anticipativity import AnticipationError, check_non_anticipativity
from fleetgym.testing.strategies import random_masked_rollout
from fleetgym.testing.validator import validate
from tests.dynamics.test_planned import DYN

K = 4


def spec(generator=None, k=K, commitment="next_stop"):
    routing = {"by": "agent", "decide": "plan_choice", "candidates": k}
    if generator is not None:
        routing["generator"] = {"name": generator}
    return load_spec(
        {
            **DYN,
            "decisions": {
                "requests": {"decide": "accept_reject", "by": "agent"},
                "routing": routing,
                "commitment": commitment,
            },
        }
    )


class AppendLast(PlanGenerator):
    """Each feasible vehicle's plan with the request appended."""

    def propose(self, info, rules, anchors, plans, node, vehicles, k, rng):
        out = []
        for v in vehicles:
            routes = [tuple(p) for p in plans]
            routes[v] = (*plans[v], node)
            if plan_feasible(rules, anchors[v], routes[v]):
                out.append(tuple(routes))
        return out[:k]


class Leaking(AppendLast):
    """Offers fewer candidates when the event queue (future requests) has an odd length."""

    def propose(self, info, rules, anchors, plans, node, vehicles, k, rng):
        out = super().propose(info, rules, anchors, plans, node, vehicles, k, rng)
        return out[:1] if len(info._state.queue.heap) % 2 else out


class DropsRequests(PlanGenerator):
    """Proposes empty plans: drops every accepted request."""

    def propose(self, info, rules, anchors, plans, node, vehicles, k, rng):
        routes: list[tuple[int, ...]] = [() for _ in plans]
        routes[vehicles[0]] = (node,)
        return [tuple(routes)]


@pytest.fixture(scope="module", autouse=True)
def generators():
    names = {
        "tests.append_last": AppendLast,
        "tests.leaking": Leaking,
        "tests.drops": DropsRequests,
    }
    for name, cls in names.items():
        fg.register_plan_generator(name)(cls)
    yield
    for name in names:
        PLAN_GENERATORS.unregister(name)
        PLAN_GENERATOR_CLASSES.unregister(name)


def test_spec_defaults_and_rules():
    s = spec()
    assert s.decisions.interface == "plan_choice"
    assert s.decisions.routing.generator is not None
    assert s.decisions.routing.generator.name == "cheapest_insertions"
    with pytest.raises(ConfigError, match="needs `candidates`"):
        load_spec(
            {
                **DYN,
                "decisions": {
                    "requests": {"decide": "accept_reject"},
                    "routing": {"decide": "plan_choice"},
                },
            }
        )
    with pytest.raises(ConfigError, match="needs `requests"):
        load_spec(
            {
                **DYN,
                "decisions": {
                    "requests": None,
                    "routing": {"candidates": 2, "decide": "plan_choice"},
                },
            }
        )
    with pytest.raises(ConfigError, match="apply to `decide: plan_choice` only"):
        load_spec({**DYN, "decisions": {"routing": {"candidates": 2, "decide": "next_node"}}})


def test_candidates_are_the_cheapest_insertions_and_masks_follow_them():
    env = fg.make(spec())
    env.reset(seed=0)
    sim = env.simulator
    seen = 0
    rng = np.random.default_rng(0)
    while env.epoch is not None:
        assert env.epoch.kind == "requests"
        candidates = sim.state.candidates
        mask = env.action_masks()
        assert mask[KEEP] and mask.size == K + 1
        assert mask[1:].sum() == len(candidates) <= K
        obs = env._observation()  # pyright: ignore[reportPrivateUsage]
        assert obs["candidate_valid"].tolist() == [1] * (len(candidates) + 1) + [0] * (
            K - len(candidates)
        )
        costs = obs["candidate_costs"][1 : 1 + len(candidates)]
        assert np.all(np.diff(costs) >= -1e-4)  # cheapest first
        seen += len(candidates)
        env.step(int(rng.choice(np.flatnonzero(mask))))
    assert seen > 0


def test_keep_rejects_and_a_candidate_accepts():
    env = fg.make(spec())
    env.reset(seed=0)
    while env.epoch is not None and not env.simulator.state.candidates:
        env.step(KEEP)
    assert env.epoch is not None
    node = env.epoch.node
    env.step(1)
    assert env.simulator.state.request_status[node] in (
        RequestStatus.ASSIGNED,
        RequestStatus.SERVED,
    )
    if env.epoch is not None:
        rejected = env.epoch.node
        env.step(KEEP)
        assert env.simulator.state.request_status[rejected] == RequestStatus.REJECTED


@pytest.mark.parametrize("generator", [None, "tests.append_last"])
def test_env_checks_validation_and_non_anticipativity(generator):
    s = spec(generator)
    check_env(s, n_rollouts=3)
    env = fg.make(s)
    for seed in range(3):
        random_masked_rollout(env, np.random.default_rng(seed), seed=seed)
        assert validate(env.event_log, s, env.base_instance, scenario=env.scenario).ok
    assert check_non_anticipativity(fg.make(s), seed=0, n_forks=2) > 0


def test_vehicle_commitment_with_plan_choice():
    s = spec(commitment="vehicle")
    env = fg.make(s)
    random_masked_rollout(env, np.random.default_rng(1), seed=1)
    assert validate(env.event_log, s, env.base_instance, scenario=env.scenario).ok


def test_leaking_generator_is_caught():
    with pytest.raises(AnticipationError, match="observation"):
        check_non_anticipativity(fg.make(spec("tests.leaking")), seed=0, n_forks=3)


def test_invalid_candidates_raise_a_plugin_error():
    env = fg.make(spec("tests.drops"))

    def play() -> None:
        env.reset(seed=0)
        for _ in range(100):
            env.step(1 if env.action_masks()[1] else KEEP)

    with pytest.raises(PluginError, match=r"tests\.drops"):
        play()
