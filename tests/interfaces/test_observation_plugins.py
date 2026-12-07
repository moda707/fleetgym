"""Custom observation builders registered with `fleetgym.register_observation` (ADR 0032)."""

import gymnasium as gym
import numpy as np
import pytest

import fleetgym as fg
from fleetgym.errors import ConfigError
from fleetgym.interfaces.observations import OBSERVATION_CLASSES, PaddedGraphObservation
from fleetgym.plugins import PluginError
from fleetgym.sim.state import RequestStatus
from fleetgym.testing.env_checker import check_env
from fleetgym.testing.non_anticipativity import AnticipationError, check_non_anticipativity
from tests.families import spec_for


class WithClock(PaddedGraphObservation):
    @property
    def space(self):
        top = float(np.finfo(np.float32).max)
        clock = gym.spaces.Box(0.0, top, shape=(1,), dtype=np.float32)
        return gym.spaces.Dict({**super().space.spaces, "clock": clock})

    def build(self, info, epoch, action_mask):
        obs = super().build(info, epoch, action_mask)
        return {**obs, "clock": np.array([info.time], dtype=np.float32)}


class Leaking(PaddedGraphObservation):
    """Counts requests still to be released: hidden until they arrive."""

    def build(self, info, epoch, action_mask):
        obs = super().build(info, epoch, action_mask)
        queued = len(info._state.queue.heap)
        obs["globals"][1] += float(queued)
        return obs


@pytest.fixture(scope="module", autouse=True)
def builders():
    fg.register_observation("tests.with_clock")(WithClock)
    fg.register_observation("tests.leaking")(Leaking)
    yield
    for name in ("tests.with_clock", "tests.leaking"):
        OBSERVATION_CLASSES.unregister(name)


DVRP = spec_for("DVRP-v1")


def test_the_observation_is_not_part_of_the_problem():
    assert "observation" not in spec_for("CVRP-v1").model_dump(mode="json")["decisions"]
    a, b = (fg.make(DVRP, observation=o) for o in ("padded_graph", WithClock))
    assert a.problem_spec.content_hash() == b.problem_spec.content_hash()
    with pytest.raises(ConfigError, match="not part of the problem"):
        spec_for("CVRP-v1", decisions={"observation": {"builder": "padded_graph"}})


def test_custom_builder_is_used_and_passes_the_checks():
    env = fg.make(DVRP, observation="tests.with_clock")
    obs, _ = env.reset(seed=0)
    assert set(obs) == set(env.observation_space.spaces)  # pyright: ignore[reportAttributeAccessIssue]
    assert obs["clock"][0] == env.simulator.state.time
    check_env(DVRP, n_rollouts=2, observation="tests.with_clock")


def test_leaking_builder_is_caught():
    with pytest.raises(AnticipationError, match="observation"):
        check_non_anticipativity(fg.make(DVRP, observation="tests.leaking"), seed=0, n_forks=2)


def test_wrong_observations_are_refused():
    with pytest.raises(PluginError, match=r"tests.nowhere.*known: padded_graph"):
        fg.make(DVRP, observation="tests.nowhere")
    with pytest.raises(ConfigError, match="needs its name"):
        fg.make(DVRP, observation={"distance": 5})
    with pytest.raises(ConfigError, match="vector_observation"):
        fg.make(DVRP, observation=lambda info, epoch: [0.0])  # pyright: ignore[reportArgumentType]


def test_builtin_name_cannot_be_registered_again():
    with pytest.raises(PluginError, match="already registered"):
        fg.register_observation("padded_graph")(WithClock)


def load_and_pending(info, epoch):
    vehicle = info.vehicle(epoch.vehicle)
    return [vehicle.load / vehicle.capacity, info.pending().sum(), info.time]


def test_a_vector_of_your_own():
    spec = spec_for("SVRP-v1")
    vector = fg.vector_observation(load_and_pending, size=3)
    env = fg.make(spec, observation=vector)
    obs, info = env.reset(seed=0)
    assert set(obs) == {"state", "action_mask"}
    assert obs["state"][0] == 0 and obs["state"][1] == env.simulator.info.pending().sum()
    customer = int(np.flatnonzero(info["action_mask"])[-1])
    obs, *_ = env.step(customer)
    assert obs["state"][0] > 0
    copy = env.clone()
    assert copy.observation is vector
    check_env(spec, n_rollouts=2, observation=vector)
    with pytest.raises(PluginError, match="must return 2 finite numbers"):
        fg.make(spec, observation=fg.vector_observation(load_and_pending, size=2)).reset(seed=0)


def test_status_constant_is_unchanged():
    # The leaking builder relies on the queue; the default observation hides unreleased slots.
    env = fg.make(DVRP)
    obs, _ = env.reset(seed=0)
    status = env.simulator.state.request_status
    hidden = np.flatnonzero(status == RequestStatus.NOT_RELEASED)
    assert hidden.size > 0 and not obs["node_valid"][hidden].any()
