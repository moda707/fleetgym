"""Custom arrival processes registered with `fleetgym.register_arrival_process` (ADR 0032)."""

import numpy as np
import pytest
from pydantic import PositiveFloat

import fleetgym as fg
from fleetgym.errors import ConfigError
from fleetgym.spec.models import FrozenModel
from fleetgym.uncertainty.arrivals import ARRIVAL_CLASSES, ArrivalProcess
from fleetgym.uncertainty.requests import sample_requests
from tests.dynamics.test_requests import dynamic


class FixedGapParams(FrozenModel):
    gap: PositiveFloat


@pytest.fixture(scope="module")
def fixed_gap():
    @fg.register_arrival_process("tests.fixed_gap", params=FixedGapParams, description="Gaps")
    class FixedGap(ArrivalProcess):
        def sample(self, rng, start, end):
            return np.arange(start + self.params.gap, end, self.params.gap)

    yield FixedGap
    from fleetgym.spec.registries import ARRIVAL_PROCESSES

    ARRIVAL_PROCESSES.unregister("tests.fixed_gap")
    ARRIVAL_CLASSES.unregister("tests.fixed_gap")


def test_custom_process_drives_the_arrivals(fixed_gap):
    problem = dynamic(dynamics={"arrivals": {"process": "tests.fixed_gap", "gap": 50}})
    release = sample_requests(problem, 0)["request.release"]
    static = problem.instance.n_nodes
    np.testing.assert_array_equal(release[static : static + 3], [50.0, 100.0, 150.0])
    assert np.all(np.isinf(release[static + 3 :]))  # the cutoff is 200: no arrival at 200


def test_builtin_names_cannot_be_registered_again():
    with pytest.raises(ConfigError, match="already registered"):
        fg.register_arrival_process("poisson", params=FixedGapParams)(ArrivalProcess)


def test_unknown_process_is_a_config_error():
    with pytest.raises(ConfigError, match="arrival process"):
        dynamic(dynamics={"arrivals": {"process": "tests.nowhere", "gap": 1}})
