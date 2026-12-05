"""Custom observation builders registered with `fleetgym.register_observation` (ADR 0032)."""

import gymnasium as gym
import numpy as np
import pytest

import fleetgym as fg
from fleetgym.errors import ConfigError
from fleetgym.interfaces.observations import OBSERVATION_CLASSES, PaddedGraphObservation
from fleetgym.sim.state import RequestStatus
from fleetgym.spec.registries import OBSERVATIONS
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
        OBSERVATIONS.unregister(name)
        OBSERVATION_CLASSES.unregister(name)


def dvrp(builder):
    return spec_for("DVRP-v1", decisions={"observation": {"builder": builder}})


def test_default_builder_is_in_the_spec():
    spec = spec_for("CVRP-v1")
    assert spec.decisions.observation.name == "padded_graph"
    assert spec.model_dump(mode="json")["decisions"]["observation"] == {"builder": "padded_graph"}


def test_custom_builder_is_used_and_passes_the_checks():
    env = fg.make(dvrp("tests.with_clock"))
    obs, _ = env.reset(seed=0)
    assert set(obs) == set(env.observation_space.spaces)  # pyright: ignore[reportAttributeAccessIssue]
    assert obs["clock"][0] == env.simulator.state.time
    check_env(dvrp("tests.with_clock"), n_rollouts=2)


def test_leaking_builder_is_caught():
    with pytest.raises(AnticipationError, match="observation"):
        check_non_anticipativity(fg.make(dvrp("tests.leaking")), seed=0, n_forks=2)


def test_unknown_builder_is_a_config_error():
    with pytest.raises(ConfigError, match="builder"):
        dvrp("tests.nowhere")


def test_builtin_name_cannot_be_registered_again():
    with pytest.raises(ConfigError, match="already registered"):
        fg.register_observation("padded_graph")(WithClock)


def test_status_constant_is_unchanged():
    # The leaking builder relies on the queue; the default observation hides unreleased slots.
    env = fg.make(dvrp("padded_graph"))
    obs, _ = env.reset(seed=0)
    status = env.simulator.state.request_status
    hidden = np.flatnonzero(status == RequestStatus.NOT_RELEASED)
    assert hidden.size > 0 and not obs["node_valid"][hidden].any()
