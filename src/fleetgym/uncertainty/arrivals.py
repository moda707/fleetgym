"""Request arrival processes (design §7).

* ``poisson``: homogeneous Poisson process with ``rate`` arrivals per time unit, sampled from
  exponential inter-arrival times.
* ``nhpp``: nonhomogeneous Poisson process with a piecewise-constant rate profile, sampled by
  thinning (Lewis and Shedler): candidates from a homogeneous process at the maximum rate, each kept
  with probability ``rate(t) / max_rate``.
* ``batch``: ``per_period`` requests at each ``offset + k * period`` (ADR 0030).
* ``per_customer``: each customer calls with its own probability in its own period (ADR 0041).
* ``replay``: the instance's request table, reproduced exactly (`fleetgym.uncertainty.requests`).

Arrivals are generated on ``[start, end)``; the cutoff truncates the window (plan Q25: requests
after the cutoff are not generated).

Custom processes subclass `ArrivalProcess` and register with `register_arrival_process` (ADR 0032).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from fleetgym.errors import ConfigError
from fleetgym.plugins import Registry
from fleetgym.spec.models import FrozenModel, PluginEntry
from fleetgym.spec.registries import ARRIVAL_PROCESSES

__all__ = [
    "ARRIVAL_CLASSES",
    "ArrivalProcess",
    "BatchArrivals",
    "NHPPArrivals",
    "PerCustomerArrivals",
    "PoissonArrivals",
    "ReplayArrivals",
    "expected_count",
    "piecewise_rate",
    "poisson_arrivals",
    "register_arrival_process",
    "thinned_arrivals",
]


class ArrivalProcess(ABC):
    """A request arrival process.

    Forks redraw the arrivals after the current time with a fresh call to `sample` on
    ``[now, end)``, so the process must have independent increments (as Poisson processes do):
    what happens after ``now`` may not depend on the arrivals before it.

    Parameters
    ----------
    params
        The validated parameters from the spec or the instance (the model given at registration).
    """

    name: ClassVar[str]

    def __init__(self, params: FrozenModel) -> None:
        self.params: Any = params

    @abstractmethod
    def sample(self, rng: np.random.Generator, start: float, end: float) -> NDArray[np.float64]:
        """Sorted arrival times on ``[start, end)``, drawn from ``rng`` only."""

    def end(self) -> float | None:
        """Time after which the process has no arrivals (``None``: no end of its own)."""
        return None


#: Implementations of the arrival processes named in ``dynamics.arrivals.process``.
ARRIVAL_CLASSES: Registry[type[ArrivalProcess]] = Registry("arrival process implementation")


def register_arrival_process(
    name: str, *, params: type[FrozenModel], description: str = ""
) -> Callable[[type[ArrivalProcess]], type[ArrivalProcess]]:
    """Register a custom arrival process: its spec parameter model and its class.

    Examples
    --------
    >>> class FixedGapParams(FrozenModel):
    ...     gap: float
    >>> @register_arrival_process("my_fixed_gap", params=FixedGapParams)  # doctest: +SKIP
    ... class FixedGap(ArrivalProcess):
    ...     def sample(self, rng, start, end):
    ...         return np.arange(start + self.params.gap, end, self.params.gap)
    """

    def decorator(cls: type[ArrivalProcess]) -> type[ArrivalProcess]:
        if name in ARRIVAL_PROCESSES:
            raise ConfigError(f"arrival process {name!r} is already registered")
        ARRIVAL_PROCESSES.register(name, PluginEntry(params, description=description))
        ARRIVAL_CLASSES.register(name, cls)
        cls.name = name
        return cls

    return decorator


def poisson_arrivals(
    rng: np.random.Generator, rate: float, start: float, end: float
) -> NDArray[np.float64]:
    """Arrival times of a homogeneous Poisson process with ``rate`` on ``[start, end)``."""
    times: list[float] = []
    if rate <= 0 or end <= start:
        return np.zeros(0)
    t = start
    while True:
        t += float(rng.exponential(1.0 / rate))
        if t >= end:
            return np.asarray(times)
        times.append(t)


def piecewise_rate(
    breaks: Sequence[float], rates: Sequence[float], t: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Rate at times ``t``: ``rates[i]`` on ``[breaks[i], breaks[i+1])``, 0 outside the profile."""
    edges = np.asarray(breaks, dtype=float)
    values = np.asarray(rates, dtype=float)
    index = np.searchsorted(edges, t, side="right") - 1
    inside = (index >= 0) & (index < values.size)
    return np.where(inside, values[np.clip(index, 0, values.size - 1)], 0.0)


def thinned_arrivals(
    rng: np.random.Generator,
    breaks: Sequence[float],
    rates: Sequence[float],
    start: float,
    end: float,
) -> NDArray[np.float64]:
    """Arrival times of a piecewise-constant NHPP on ``[start, end)`` by thinning."""
    top = float(max(rates)) if len(rates) else 0.0
    candidates = poisson_arrivals(rng, top, start, end)
    if candidates.size == 0:
        return candidates
    keep = rng.random(candidates.size) * top < piecewise_rate(breaks, rates, candidates)
    return candidates[keep]


def expected_count(
    breaks: Sequence[float], rates: Sequence[float], start: float, end: float
) -> float:
    """Integral of the piecewise-constant rate over ``[start, end)``."""
    total = 0.0
    for lo, hi, rate in zip(breaks, breaks[1:], rates, strict=False):
        overlap = min(hi, end) - max(lo, start)
        if overlap > 0:
            total += rate * overlap
    return total


@ARRIVAL_CLASSES.register("poisson")
class PoissonArrivals(ArrivalProcess):
    """Homogeneous Poisson process with ``rate`` arrivals per time unit."""

    name = "poisson"

    def sample(self, rng: np.random.Generator, start: float, end: float) -> NDArray[np.float64]:
        """Exponential inter-arrival times."""
        return poisson_arrivals(rng, float(self.params.rate), start, end)


@ARRIVAL_CLASSES.register("nhpp")
class NHPPArrivals(ArrivalProcess):
    """Nonhomogeneous Poisson process with a piecewise-constant ``profile``, by thinning."""

    name = "nhpp"

    def sample(self, rng: np.random.Generator, start: float, end: float) -> NDArray[np.float64]:
        """Thinning of a homogeneous process at the profile's maximum rate."""
        profile = self.params.profile
        return thinned_arrivals(rng, profile.breaks, profile.rates, start, end)

    def end(self) -> float | None:
        """The end of the rate profile."""
        return float(self.params.profile.breaks[-1])


@ARRIVAL_CLASSES.register("batch")
class BatchArrivals(ArrivalProcess):
    """``per_period`` requests at each time ``offset + k * period`` inside the window."""

    name = "batch"

    def sample(self, rng: np.random.Generator, start: float, end: float) -> NDArray[np.float64]:
        """The batch times on ``[start, end]``, each repeated ``per_period`` times (no randomness).

        A batch at the end of the window (the cutoff) arrives: no request arrives *after* it. The
        grid is absolute, so a fork that samples from ``now`` keeps the day's schedule.
        """
        period, offset = float(self.params.period), float(self.params.offset)
        first = np.ceil((start - offset) / period - 1e-12)
        last = np.floor((end - offset) / period + 1e-12)
        grid = offset + period * np.arange(max(first, 0.0), last + 1)
        return np.repeat(grid, int(self.params.per_period))


@ARRIVAL_CLASSES.register("replay")
class ReplayArrivals(ArrivalProcess):
    """The instance's request table (`fleetgym.uncertainty.requests.replay_table`)."""

    name = "replay"

    def sample(self, rng: np.random.Generator, start: float, end: float) -> NDArray[np.float64]:
        """Not used: a replayed day is read from the instance, not sampled."""
        raise TypeError("`replay` arrivals are read from the instance's `distributions.requests`")


@ARRIVAL_CLASSES.register("per_customer")
class PerCustomerArrivals(ArrivalProcess):
    """Each customer's own calls (`fleetgym.uncertainty.requests.customer_calls`)."""

    name = "per_customer"

    def sample(self, rng: np.random.Generator, start: float, end: float) -> NDArray[np.float64]:
        """Not used: the calls carry their customers, so times are not drawn on their own."""
        raise TypeError("`per_customer` arrivals are drawn with their customers")

    def end(self) -> float:
        """The latest possible call."""
        return float(max(self.params.end))
