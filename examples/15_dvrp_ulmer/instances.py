"""Instances of the VRPSSR of Ulmer, Goodson, Mattfeld and Hennig (2016).

Section 6.1: a square service area of 15 km (small) or 20 km (large) with a central depot; a day of
T = 360 minutes; late requests arrive in [1, T] as a Poisson process with lambda requests per
T - 1 minutes, lambda in {25, 50, 75} (low, moderate, high); the number of early-request customers
is Poisson with mean 100 - lambda. Locations are uniform over the area, or normal around two
cluster centers (5, 5), (5, 15) with equal probability, or three centers (5, 5), (5, 15), (15, 10)
with the second twice as likely as the others, all with a standard deviation of 1 km (the centers
and the deviation are scaled by 0.75 for the small area). Requests outside the area are kept.

Each instance is one realization of the early-request customers and carries the distributions
of the late requests; the paper uses 250 realizations per setting. The paper assumes the early
customers fit in one route by T. When they do not (most days with a large area, low lambda and
uniform locations), the preset applies the rule of Ulmer, Mattfeld and Koester (2017, Section
3.1): all early customers are served, late, and no late request is confirmed that day.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from fleetgym.data import DynamicGenerator, Instance, InstanceSet

T = 360.0
SIDE = {"small": 15.0, "large": 20.0}
LAMBDA = {"low": 25, "moderate": 50, "high": 75}
CLUSTERS = {  # large area; scaled by 0.75 for the small one
    "two_clusters": ([[5.0, 5.0], [5.0, 15.0]], [1.0, 1.0]),
    "three_clusters": ([[5.0, 5.0], [5.0, 15.0], [15.0, 10.0]], [1.0, 2.0, 1.0]),
}


def location_distribution(area: str, locations: str) -> dict[str, Any]:
    """The request-location distribution of a setting, in the instance format."""
    if locations == "uniform":
        return {"dist": "uniform", "low": 0.0, "high": SIDE[area]}
    centers, weights = CLUSTERS[locations]
    scale = 0.75 if area == "small" else 1.0
    return {
        "dist": "normal_mixture",
        "centers": [[scale * x, scale * y] for x, y in centers],
        "std": scale * 1.0,
        "weights": weights,
    }


def _points(dist: dict[str, Any], rng: np.random.Generator, size: int) -> np.ndarray:
    if dist["dist"] == "uniform":
        return rng.uniform(dist["low"], dist["high"], size=(size, 2))
    centers, w = np.asarray(dist["centers"]), np.asarray(dist["weights"], dtype=float)
    which = rng.choice(len(centers), size=size, p=w / w.sum())
    return centers[which] + rng.normal(0.0, dist["std"], size=(size, 2))


class UlmerDays(DynamicGenerator):
    """Days of one setting: early-request customers, and the late requests' distributions.

    A dynamic generator (ADR 0034): each instance is one realization of the early customers;
    FleetGym samples the late requests per episode from the distributions the instance carries.
    """

    source_label = "examples/15 (Ulmer et al. 2016, Section 6.1)"

    def __init__(self, area: str, lam: str, locations: str) -> None:
        self.area, self.lam, self.locations = area, lam, locations

    def instance_name(self, index: int, source: Instance | None) -> str:
        """``<area>-<lambda>-<locations>-<index>``."""
        return f"{self.area}-{self.lam}-{self.locations}-{index}"

    def nodes(self, parts, rng):
        """A central depot and Poisson(100 - lambda) early customers at the setting's locations."""
        where = location_distribution(self.area, self.locations)
        n_early = int(rng.poisson(100 - LAMBDA[self.lam]))
        depot = [SIDE[self.area] / 2, SIDE[self.area] / 2]
        return {"coords": np.vstack([depot, _points(where, rng, n_early)])}

    def demands(self, parts, rng):
        """No demands (uncapacitated)."""
        return np.zeros(len(parts["coords"]))

    def fleet(self, parts, rng):
        """One vehicle."""
        return {"vehicle_types": [{"count": 1}]}

    def time_windows(self, parts, rng):
        """Back at the depot by T."""
        return np.tile([0.0, T], (len(parts["coords"]), 1))

    def dynamics(self, instance, rng):
        """Lambda late requests per T - 1 minutes in [1, T], at the setting's locations."""
        rate = LAMBDA[self.lam]
        return {
            "arrivals": {
                "process": "nhpp",
                "profile": {"breaks": [0.0, 1.0, T], "rates": [0.0, rate / (T - 1)]},
            },
            "request.location": location_distribution(self.area, self.locations),
        }


def write_ulmer(root: str | Path, n_instances: int, seed: int = 0) -> dict[str, InstanceSet]:
    """Write ``n_instances`` realizations per setting, as sets ``<root>/<area>-<lam>-<locations>``."""
    sets = {}
    for area in SIDE:
        for lam in LAMBDA:
            for locations in ("uniform", *CLUSTERS):
                point = f"{area}-{lam}-{locations}"
                sets[point] = UlmerDays(area, lam, locations).generate(
                    n_instances,
                    seed=seed,
                    folder=Path(root) / point,
                    name=f"VRPSSR {point}",
                    reference="Ulmer, Goodson, Mattfeld and Hennig (2016), Section 6.1",
                    overwrite=True,
                )
    print(f"wrote {len(sets)} sets of {n_instances} days")
    return sets
