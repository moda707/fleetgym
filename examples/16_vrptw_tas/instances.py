"""Instances of Taş, Dellaert, van Woensel and de Kok (2012).

Section 5: Solomon's instances with 100 customers, vehicle capacity Q = 200 for every class, a
driver shift of w = 480, and travel times whose expected value is the Euclidean distance: the
travel time per unit distance is Gamma(alpha, lambda) with (alpha, lambda) = (16, 0.0625),
(1, 1) or (0.0625, 16), a coefficient of variation of 0.25, 1 or 4 (Sections 3.2 and 5.2). The
Solomon files are downloaded from SINTEF and checked against their checksums.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

from fleetgym.data import Instance, InstanceSet, StochasticGenerator
from fleetgym.spec.binding import collection_instance
from fleetgym.spec.models import CollectionSource

#: Coefficient of variation per unit distance -> (alpha, lambda) of Section 5.2
CV = {"0.25": (16.0, 0.0625), "1": (1.0, 1.0), "4": (0.0625, 16.0)}
CAPACITY = 200.0
SHIFT = 480.0


def solomon(name: str) -> Instance:
    """Solomon's instance ``name`` (for example ``r101``), downloaded and verified."""
    return collection_instance(CollectionSource(collection="solomon/100", name=name))


class TasInstances(StochasticGenerator):
    """Solomon's instances with the capacity, shift and travel times of one coefficient of variation.

    A transform (ADR 0034): it reads each Solomon instance and keeps everything but the fleet, the
    route duration and the travel-time distribution.
    """

    source_label = "examples/16 (Taş et al. 2012, Section 5)"

    def __init__(self, cv: str, names: Sequence[str] = ()) -> None:
        self.cv = cv
        self.names = list(names)

    def read(self, index: int) -> Instance:
        """Solomon's instance ``names[index]``."""
        return solomon(self.names[index])

    def instance_name(self, index: int, source: Instance | None) -> str:
        """``<name>-cv<cv>``."""
        assert source is not None
        return f"{source.name}-cv{self.cv}"

    def fleet(self, parts, rng):
        """Vehicles of capacity Q = 200 (as many as needed)."""
        return {"vehicle_types": [{"capacity": CAPACITY}]}

    def fields(self, parts, rng):
        """Solomon's fields and the shift w = 480 as the route duration."""
        return {**super().fields(parts, rng), "max_route_duration": SHIFT}

    def distributions(self, instance, rng):
        """Gamma travel time per unit distance, ``(alpha, lambda)`` of the CV."""
        alpha, lam = CV[self.cv]
        return {"travel_time": {"dist": "gamma_per_distance", "shape": alpha, "scale": lam}}


def tas_instance(base: Instance, cv: str) -> Instance:
    """``base`` with the capacity, shift and travel-time distribution of one coefficient of variation."""
    return TasInstances(cv).apply(base)


def write_tas(
    root: str | Path, names: Iterable[str], cvs: Iterable[str] = tuple(CV)
) -> dict[str, InstanceSet]:
    """Write one set per instance and coefficient of variation, ``<root>/<name>-cv<cv>``."""
    sets = {}
    for name in names:
        for cv in cvs:
            point = f"{name}-cv{cv}"
            sets[point] = TasInstances(cv, [name]).generate(
                1,
                seed=0,
                folder=Path(root) / point,
                name=f"Taş et al. {point}",
                reference="Taş, Dellaert, van Woensel and de Kok (2012), Section 5",
                overwrite=True,
            )
    return sets
