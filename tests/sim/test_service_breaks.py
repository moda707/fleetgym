"""Service breaks: no service starts during a break; vehicles wait through it (M21)."""

from dataclasses import replace

import numpy as np
import pytest

import fleetgym as fg
from fleetgym.data import Instance, read_instance, write_instance
from fleetgym.errors import ConfigError, InstanceError, NotInScopeError
from fleetgym.sim.info_state import after_breaks
from fleetgym.spec import load_spec
from fleetgym.testing.validator import validate


def line(breaks=((5.0, 20.0),)) -> Instance:
    """The depot at 0 and one customer at distance 3 with a wide window."""
    extra = {"service_breaks": [list(b) for b in breaks]} if breaks is not None else {}
    return Instance(
        name="line",
        source="test",
        demands=np.array([0.0, 1.0]),
        coords=np.array([[0.0, 0.0], [3.0, 0.0]]),
        time_windows=np.array([[0.0, 100.0], [4.0, 90.0]]),
        service_times=np.array([0.0, 2.0]),
        vehicle_types=({"capacity": 5.0},),
        extra=extra,
    )


def spec(**tw):
    return load_spec(
        {
            "extends": "VRPTW-v1",
            "constraints": {"time_windows": {"breaks": "from_instance", **tw}},
            "objective": {"distance": 1.0},
        }
    )


def test_after_breaks():
    breaks = ((5.0, 20.0), (20.0, 25.0), (40.0, 50.0))
    assert after_breaks(4.0, breaks) == 4.0
    assert after_breaks(5.0, breaks) == 25.0  # consecutive breaks
    assert after_breaks(30.0, breaks) == 30.0
    np.testing.assert_array_equal(after_breaks(np.array([45.0, 50.0]), breaks), [50.0, 50.0])


def test_a_vehicle_arriving_in_a_break_starts_when_it_ends():
    env = fg.make(spec(), instance=line())
    env.reset(seed=0)
    # arrives at 3; the window opens at 4, before the break [5, 20)
    while env.epoch is not None:
        env.step(int(np.flatnonzero(env.action_masks())[0]))
    starts = [row["time"] for row in env.event_log.of_kind("service_start")]
    assert starts == [4.0]
    env2 = fg.make(spec(), instance=line(((3.0, 20.0),)))
    env2.reset(seed=0)
    while env2.epoch is not None:
        env2.step(int(np.flatnonzero(env2.action_masks())[-1]))
    log = env2.event_log
    assert [row["time"] for row in log.of_kind("service_start")] == [20.0]
    report = validate(log, env2.problem_spec, env2.base_instance)
    assert report.ok, report
    forged = log.copy()
    for row in forged.rows:
        if row["kind"] == "service_start":
            row["time"] = 4.0  # inside the break [3, 20)
    assert any(
        v.code == "time" or "start" in v.message
        for v in validate(forged, env2.problem_spec, env2.base_instance).violations
    )


def test_break_errors():
    with pytest.raises(ConfigError, match="service_breaks"):
        fg.make(spec(), instance=line(None)).reset(seed=0)
    with pytest.raises(NotInScopeError, match="wait"):
        fg.make(spec(waiting="forbidden"), instance=line()).reset(seed=0)
    with pytest.raises(InstanceError, match="overlap"):
        line(((5.0, 20.0), (10.0, 30.0)))
    with pytest.raises(InstanceError, match="start before it ends"):
        line(((5.0, 5.0),))


@pytest.mark.parametrize("breaks", [[[240.0, 300.0]], [[60.0, 70.0], [240.0, 300.0]]])
def test_breaks_survive_the_instance_file(tmp_path, breaks):
    base = Instance(name="b", source="t", demands=np.array([0.0, 1.0]), coords=np.zeros((2, 2)))
    instance = replace(base, extra={"service_breaks": breaks})  # two breaks: (2, 2), as many nodes
    read = read_instance(write_instance(instance, tmp_path / "b.json"))
    np.testing.assert_array_equal(read.extra["service_breaks"], breaks)
    assert read.content_hash() == instance.content_hash()
