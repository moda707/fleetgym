"""What every RL study needs around its own idea: rewards, the best network, tables, DQN options."""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sb3_contrib")

import torch
from sb3_contrib import MaskablePPO

import fleetgym as fg
from fleetgym.agents import (
    MaskableDQN,
    SB3Policy,
    ScenarioEval,
    make_sb3_vec,
    policy_settings,
)
from fleetgym.agents.buffers import NStepDictReplayBuffer
from fleetgym.baselines import CheapestInsertion, NearestNeighbor, run_episode
from fleetgym.data import StochasticGenerator
from fleetgym.errors import ConfigError
from fleetgym.eval import compare_policies, evaluate

pytestmark = pytest.mark.extras_sb3

SPEC = {
    "extends": "SVRP-v1",
    "fleet": {"sizing": "fixed", "multi_trip": True, "end_route": "when_nothing_reachable"},
    "recourse": {"capacity_failure": {"serve": "what_fits", "remainder": "open"}},
    "objective": {"distance": 1.0, "unserved": 1000.0},
}


class Days(StochasticGenerator):
    def nodes(self, parts, rng):
        return {"coords": np.vstack([[50.0, 50.0], rng.uniform(0, 100, (5, 2))])}

    def demands(self, parts, rng):
        return np.r_[0.0, rng.integers(2, 9, 5)]

    def fleet(self, parts, rng):
        return {"vehicle_types": [{"capacity": 15.0, "count": 2}]}

    def distributions(self, instance, rng):
        return {"demand": {"dist": "poisson", "mean": "demand"}}


VALIDATION = Days().instances(3, seed=1)


def dqn(**kwargs):
    policy, options = policy_settings("maskable_dqn", "gat", embed_dim=16)
    vec = make_sb3_vec(SPEC, 2, instances=Days(), observation="scaled_graph", train_reward=0.01)
    return MaskableDQN(
        policy, vec, policy_kwargs=options, gamma=1.0, learning_starts=50, seed=0, **kwargs
    )


def test_the_training_reward_changes_and_the_cost_does_not():
    def shaped(reward, info):
        return reward - info["costs"].get("distance", 0.0)

    for given, expected in ((0.01, lambda c: -0.01 * c), (shaped, lambda c: -2 * c)):
        vec = make_sb3_vec(SPEC, 1, instances=VALIDATION, train_reward=given)
        obs = vec.reset()
        _, reward, _, infos = vec.step(np.array([np.flatnonzero(obs["action_mask"][0])[-1]]))  # type: ignore[index]
        assert reward[0] == pytest.approx(expected(infos[0]["costs"]["distance"]), rel=1e-5)
        plain = fg.make_vec(SPEC, 1, instances=VALIDATION, train_reward=given)
        obs, _ = plain.reset(seed=0)
        action = np.array([np.flatnonzero(obs["action_mask"][0])[-1]])
        _, reward, _, _, info = plain.step(action)
        assert reward[0] == pytest.approx(expected(info["costs"]["distance"][0]), rel=1e-5)
    vec = make_sb3_vec(SPEC, 2, instances=Days(), train_reward=0.01)
    MaskablePPO("MultiInputPolicy", vec, n_steps=32, batch_size=32).learn(64)  # masks still work


def test_the_best_network_is_kept_saved_and_restored(tmp_path: Path):
    model = dqn()
    watch = ScenarioEval(SPEC, [0, 1], every=100, instances=VALIDATION, folder=tmp_path / "run")
    with pytest.raises(RuntimeError, match="no evaluation has run"):
        watch.restore_best()
    model.learn(500, callback=watch)
    assert [s for s, _ in watch.history] == [100, 200, 300, 400, 500]
    assert watch.best is not None and watch.best[1] == min(c for _, c in watch.history)
    watch.restore_best()
    played = evaluate(SPEC, SB3Policy(model), [0, 1], instances=VALIDATION)
    assert np.mean(played.costs) == pytest.approx(watch.best[1])  # side by side = one by one
    saved = MaskableDQN.load(tmp_path / "run" / "best.zip", env=model.get_env())
    assert evaluate(SPEC, SB3Policy(saved), [0, 1], instances=VALIDATION).costs == played.costs
    assert len(json.loads((tmp_path / "run" / "history.json").read_text())) == 5
    more = MaskableDQN.load(tmp_path / "run" / "last.zip", env=model.get_env())
    more.learn(100, reset_num_timesteps=False)
    assert 600 <= more.num_timesteps < 610


def test_a_trained_policy_brings_its_own_observation():
    model = dqn()
    padded = evaluate(SPEC, SB3Policy(model), [0], instances=VALIDATION)
    scaled = evaluate(SPEC, SB3Policy(model), [0], instances=VALIDATION, observation="scaled_graph")
    assert padded.costs == scaled.costs
    with pytest.raises(ConfigError, match="the same `max_nodes`"):
        evaluate(SPEC, SB3Policy(model), [0], instances=VALIDATION, max_nodes=20)


def test_compare_policies_prints_a_table():
    def first_valid(obs, info):
        return int(np.flatnonzero(info["action_mask"])[0])

    table = compare_policies(
        SPEC,
        {"nearest": NearestNeighbor, "mine": SB3Policy(dqn()), "rule": first_valid},
        [0, 1],
        instances=VALIDATION,
    )
    text = str(table)
    assert table.reference == "nearest" and "6 episodes each" in text
    assert [r["policy"] for r in table.rows()] == ["nearest", "mine", "rule"]
    means = {k: np.mean(v.costs) for k, v in table.results.items()}
    assert table.rows()[2]["gap"] == pytest.approx(means["rule"] / means["nearest"] - 1)
    assert "gap" not in table.rows()[0]
    with pytest.raises(ValueError, match="at least one"):
        compare_policies(SPEC, {}, [0])


def test_double_q_uses_the_online_choice_and_the_target_value():
    """With a target network that overrates one action, only plain DQN bootstraps from it."""
    losses = {}
    for double in (False, True):
        model = dqn(double_q=double)
        model.learn(100)
        torch.manual_seed(0)
        np.random.seed(0)  # noqa: NPY002
        with torch.no_grad():
            for p in model.q_net_target.parameters():
                p.add_(torch.randn_like(p))
        model.train(gradient_steps=1, batch_size=32)
        losses[double] = model.logger.name_to_value["train/loss"]
    assert losses[True] < losses[False]


def test_n_step_returns_stop_at_the_end_of_the_episode():
    space = fg.make(SPEC, instances=VALIDATION).observation_space
    action_space = fg.make(SPEC, instances=VALIDATION).action_space
    buffer = NStepDictReplayBuffer(10, space, action_space, n_steps=3, gamma=0.5)  # type: ignore[arg-type]
    blank = {k: np.zeros((1, *v.shape), v.dtype) for k, v in space.sample().items()}  # type: ignore[attr-defined]

    def at(t):
        return {**blank, "globals": np.full_like(blank["globals"], t)}

    for t, done in enumerate([0, 0, 0, 1, 0, 0]):  # rewards 1, 2, 4, 8 | 16, 32
        buffer.add(at(t), at(t + 1), np.array([0]), np.array([2.0**t]), np.array([done]), [{}])
    got = buffer._get_samples(np.arange(6))
    assert got.rewards.flatten().tolist() == [1 + 1 + 1, 2 + 2 + 2, 4 + 4, 8, 16 + 16, 32]
    assert got.discounts is not None
    assert got.discounts.flatten().tolist() == [0.125, 0.125, 0.25, 0.5, 0.25, 0.5]
    assert got.dones.flatten().tolist() == [0, 1, 1, 1, 0, 0]
    assert got.next_observations["globals"][:, 0].tolist() == [3, 4, 4, 4, 6, 6]
    model = dqn(n_steps=3, double_q=True)
    model.learn(120)
    with pytest.raises(ValueError, match="not both"):
        dqn(n_steps=3, replay_buffer_class=NStepDictReplayBuffer)


def test_baselines_play_a_routing_decision_of_your_own():
    """With "directly or through the depot" they choose the same nodes as with `next_node`."""
    from fleetgym.interfaces.next_node import ROUTING_DECISION_CLASSES
    from fleetgym.spec.registries import ROUTING_DECISIONS

    file = Path(__file__).parents[2] / "examples" / "25_custom_routing" / "plugins.py"
    runpy.run_path(str(file))
    try:
        routing = {"decide": "direct_or_via_depot", "by": "agent", "when": "vehicle_free"}
        own = {**SPEC, "decisions": {"routing": routing}}
        nodes = {**SPEC, "decisions": {"routing": {**routing, "decide": "next_node"}}}
        for baseline in (NearestNeighbor, CheapestInsertion):
            for day in VALIDATION:
                costs = [
                    run_episode(fg.make(s, instance=day), baseline(), seed=0).cost
                    for s in (nodes, own)
                ]
                assert costs[0] == pytest.approx(costs[1])
    finally:
        ROUTING_DECISIONS.unregister("direct_or_via_depot")
        ROUTING_DECISION_CLASSES.unregister("direct_or_via_depot")
