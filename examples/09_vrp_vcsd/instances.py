"""Instances of the VRP-VCSD (Dastpak, Errico and Jabali, arXiv 2109.10200, Appendix B.1.1).

The rules of the authors' generator (``instance_generator_vrpvcsd.py`` in github.com/moda707/vrp-sdo,
MIT license), written for FleetGym. A 100 x 100 service area is cut into 5 x 5 zones, 15 of them active
(`HEATMAP`, the paper's Figure 4). The number of customers in each active zone follows the density's
distribution, up to a total of 1.2 times the density's average. Customers are at different whole-number
locations of their zone, expected demands are uniform on {5, 10, 15}, and the actual demand (revealed on
the first visit) is uniform on the expected demand +- 5 (+- 4 when it is 5). The density fixes the fleet
size m and the duration limit L; the capacity Q is 25, 50 or 75. The depot is at (50, 50).

The test sets published there have the same zones with every coordinate one lower (0 to 99).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from fleetgym.data import Instance, InstanceSet, write_instance_set

#: Active zones: row i covers y in 20i+1..20i+20, column j covers x in 20j+1..20j+20.
HEATMAP = (
    (1, 1, 0, 1, 0),
    (1, 1, 0, 0, 1),
    (1, 0, 1, 1, 0),
    (0, 1, 0, 1, 1),
    (0, 1, 1, 1, 0),
)
ACTIVE_ZONES = tuple(5 * i + j for i, row in enumerate(HEATMAP) for j in range(5) if row[j])
#: Average number of customers per density; a day has at most 1.2 times as many.
MEAN_CUSTOMERS = {"very_low": 10, "low": 15, "moderate": 23, "high": 53, "very_high": 83}
#: density: (customers per zone, their probabilities, vehicles m, duration limit L)
DENSITIES = {
    "very_low": ((0, 1, 2), (1 / 2, 1 / 3, 1 / 6), 2, 143.71),
    "low": ((0, 1, 2), (1 / 3, 1 / 3, 1 / 3), 2, 201.38),
    "moderate": ((0, 1, 2, 3), (0.1, 0.4, 0.4, 0.1), 3, 221.47),
    "high": ((2, 3, 4, 5), (0.1, 0.4, 0.4, 0.1), 7, 195.54),
    "very_high": ((4, 5, 6, 7), (0.1, 0.4, 0.4, 0.1), 11, 187.29),
}
CAPACITIES = (25, 50, 75)
EXPECTED_DEMANDS = (5, 10, 15)
DEMAND = {"dist": "discrete_uniform", "center": "demand", "half_width": 5, "floor": 1}


def vcsd_instance(rng: np.random.Generator, density: str, capacity: int, name: str) -> Instance:
    """One day's customers for a density and a capacity."""
    values, probs, vehicles, limit = DENSITIES[density]
    most = int(1.2 * MEAN_CUSTOMERS[density])
    customers: list[tuple[int, int]] = []
    while not customers:  # an instance needs a customer: redraw if every zone is empty
        for zone in ACTIVE_ZONES:
            for _ in range(rng.choice(values, p=probs)):
                point = (50, 50)
                while point == (50, 50) or point in customers:  # a free place of the zone
                    x, y = rng.integers(1, 21, size=2)
                    point = (int(20 * (zone % 5) + x), int(20 * (zone // 5) + y))
                if len(customers) < most:
                    customers.append(point)
    expected = rng.choice(EXPECTED_DEMANDS, size=len(customers))
    return Instance(
        name=name,
        source="examples/09 (Dastpak et al., Appendix B.1.1)",
        demands=np.concatenate([[0.0], expected]),
        coords=np.array([(50, 50), *customers], dtype=float),
        vehicle_types=({"capacity": float(capacity), "count": vehicles},),
        extra={"max_route_duration": limit},
        distributions={"demand": DEMAND},
    )


def write_vcsd(root: str | Path, n_instances: int, seed: int = 0) -> dict[str, InstanceSet]:
    """Write one instance set per density and capacity, ``<root>/<density>-q<capacity>``."""
    rng = np.random.default_rng(seed)
    sets = {}
    for density in DENSITIES:
        for capacity in CAPACITIES:
            point = f"{density}-q{capacity}"
            day = [
                vcsd_instance(rng, density, capacity, f"{point}-{k}") for k in range(n_instances)
            ]
            sets[point] = write_instance_set(
                day,
                Path(root) / point,
                name=f"VRP-VCSD {point}",
                reference="Dastpak, Errico and Jabali, arXiv 2109.10200, Appendix B.1.1",
                produced_by=f"examples/09_vrp_vcsd/instances.py, seed {seed}",
                overwrite=True,
            )
    return sets
