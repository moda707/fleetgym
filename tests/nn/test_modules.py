"""Neural network modules: the module contract (check_module) and the SB3 graph policy."""

from __future__ import annotations

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sb3_contrib")

from fleetgym.nn import (  # noqa: E402
    AttentionModelEncoder,
    Embeddings,
    Encoder,
    GATEncoder,
    MLPEncoder,
    NodeValues,
    PointerDecoder,
    get_module,
    register,
)
from fleetgym.nn.adapters import GraphBatch, to_graph_batch  # noqa: E402
from fleetgym.testing.module_checker import ModuleCheckError, check_module, synthetic_batch  # noqa: E402
from tests.families import make_env  # noqa: E402

pytestmark = pytest.mark.extras_sb3


@pytest.mark.parametrize(
    "encoder",
    [
        lambda: GATEncoder(10, 6, 4, 32, n_layers=2, heads=4),
        lambda: AttentionModelEncoder(10, 6, 4, 32, n_layers=2, heads=4),
        lambda: MLPEncoder(10, 6, 4, 32, max_nodes=6),
    ],
    ids=["gat", "attention", "mlp"],
)
def test_built_in_modules_pass_the_contract(encoder):
    check_module(encoder())


class LeakyEncoder(Encoder):
    """Breaks padding invariance: pools over every slot, padding included."""

    def forward(self, g: GraphBatch) -> Embeddings:
        h = self.node_in(g.nodes)
        context = torch.tanh(
            self.context_in(torch.cat([h.mean(dim=1), g.vehicle, g.globals], dim=-1))
        )
        return Embeddings(node=h * g.node_valid.unsqueeze(-1), context=context)


class UnmaskedDecoder(PointerDecoder):
    """Breaks masking: returns raw logits."""

    def forward(self, emb, g):
        return self.logits(emb)


def test_broken_modules_are_caught():
    with pytest.raises(ModuleCheckError, match="padding"):
        check_module(LeakyEncoder(10, 6, 4, 16))
    with pytest.raises(ModuleCheckError, match="-inf"):
        check_module(GATEncoder(10, 6, 4, 16), UnmaskedDecoder(16, n_extra=1))


def test_registry_and_batch_helpers():
    assert get_module("gat") is GATEncoder
    register("tests.leaky")(LeakyEncoder)
    assert get_module("tests.leaky") is LeakyEncoder
    from fleetgym.nn.registry import MODULES

    MODULES.unregister("tests.leaky")
    g = synthetic_batch(2, 4, padding=2)
    assert g.n_nodes == 6 and not g.node_valid[:, 4:].any()


def test_graph_policy_acts_validly():
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    from fleetgym.agents.sb3 import SB3Policy
    from fleetgym.baselines import run_episode
    from fleetgym.nn.policies import MaskableGraphPolicy

    env = make_env("VRPTW-v1")
    for encoder in ("gat", "attention", "mlp"):
        model = MaskablePPO(
            MaskableGraphPolicy,
            DummyVecEnv([lambda: make_env("VRPTW-v1")]),
            n_steps=32,
            batch_size=16,
            seed=0,
            policy_kwargs={"features_extractor_kwargs": {"encoder": encoder, "embed_dim": 16}},
        )
        model.learn(64)
        episode = run_episode(env, SB3Policy(model), seed=3)  # masked actions would raise
        assert episode.steps > 0


def test_encoders_see_the_other_vehicles():
    g = synthetic_batch(2, 5, n_vehicles=3)
    moved = replace(g, vehicles=g.vehicles + torch.tensor([0.0, 1.0, 0, 0, 0, 0]))  # pyright: ignore[reportOptionalOperand]
    for encoder in (GATEncoder(10, 6, 4, 16), AttentionModelEncoder(10, 6, 4, 16)):
        a, b = encoder(g), encoder(moved)
        assert not torch.allclose(a.node, b.node) and not torch.allclose(a.context, b.context)


def test_an_empty_fleet_gives_finite_gradients():
    g = synthetic_batch(2, 5, n_vehicles=2)
    g = replace(g, vehicle_valid=torch.tensor([[False, False], [True, True]]))
    encoder = GATEncoder(10, 6, 4, 16)
    emb = encoder(g)
    (emb.node.sum() + emb.context.sum()).backward()
    assert torch.isfinite(emb.node).all()
    assert all(torch.isfinite(p.grad).all() for p in encoder.parameters() if p.grad is not None)


def test_the_batch_holds_the_epoch_kind_the_context_and_the_layers():
    obs = {
        "nodes": torch.rand(2, 3, 10),
        "node_valid": torch.ones(2, 3),
        "layers": torch.full((2, 3, 1), 0.5),
        "vehicle": torch.rand(2, 6),
        "globals": torch.rand(2, 4),
        "epoch_kind": torch.tensor([[1, 0, 0], [0, 1, 0]]),
        "context": torch.full((2, 2), 0.25),
        "action_mask": torch.ones(2, 3),
    }
    g = to_graph_batch(obs, normalize=False)
    assert g.nodes.shape == (2, 3, 11) and (g.nodes[..., 10] == 0.5).all()
    assert g.globals[:, 4:].tolist() == [[1, 0, 0, 0.25, 0.25], [0, 1, 0, 0.25, 0.25]]


@pytest.mark.parametrize("head", [PointerDecoder, NodeValues])
def test_two_actions_per_node_follow_the_nodes(head):
    """Action ``N + i`` belongs to node ``i``, and the wait action comes last."""
    torch.manual_seed(0)
    module = head(8, n_extra=1, per_node=2)
    score = module.logits if head is PointerDecoder else module
    node, context = torch.rand(1, 4, 8), torch.rand(1, 8)
    before = score(Embeddings(node=node, context=context))[0]
    assert before.shape == (9,)
    changed = node.clone()
    changed[0, 2] += 1.0
    after = score(Embeddings(node=changed, context=context))[0]
    assert (before != after).nonzero().flatten().tolist() == [2, 6]
