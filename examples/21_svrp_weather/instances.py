"""Instances of the stochastic VRP of Iklassov et al. (2023), Sections 4 and 6.

A demand or a travel cost with constant part ``c`` is ``c + sum of a_mn w_m w_n + noise`` for three
weather variables ``w`` uniform on [-1, 1]. The signal ratios A, B and G are the shares of ``c^2``,
the mean square of the weather part and the mean square of the noise; the fill rate is the
vehicle's capacity over the total expected demand. Every customer and every arc has its own ``a``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from fleetgym.data import Instance, InstanceSet, StochasticGenerator

DEMAND = 10.0  # the constant part of every demand (the authors' code)
FIRST, SECOND = np.triu_indices(3)  # the products w_m w_n, m <= n


def weather_effects(rows: int, mean_square: float, rng: np.random.Generator) -> NDArray[np.float64]:
    """Random coefficients of the six products, scaled to ``E[(sum of a_mn w_m w_n)^2]``."""
    # E[w^2] = 1/3 and E[w^4] = 1/5: the second moments of the products.
    square = FIRST == SECOND
    moments = np.diag(np.where(square, 1 / 5, 1 / 9))
    moments[np.outer(square, square) & (moments == 0)] = 1 / 9
    a = rng.normal(size=(rows, FIRST.size))
    size = np.einsum("ij,jk,ik->i", a, moments, a)
    return a * np.sqrt(mean_square / size)[:, None]


class WeatherVRP(StochasticGenerator):
    """Customers in the unit square; the weather moves demands and travel costs."""

    source_label = "examples/21 (Iklassov et al. 2023, Section 6)"

    def __init__(self, customers: int, signal: str, fill: float, vehicles: int) -> None:
        self.customers, self.signal, self.fill, self.vehicles = customers, signal, fill, vehicles

    def nodes(self, parts, rng):
        """The depot in the center, customers uniform."""
        return {"coords": np.vstack([[0.5, 0.5], rng.random((self.customers, 2))])}

    def demands(self, parts, rng):
        """The constant part of the demands."""
        return np.r_[0.0, np.full(self.customers, DEMAND)]

    def fleet(self, parts, rng):
        """Capacity: the fill rate times the total expected demand."""
        capacity = self.fill * self.customers * DEMAND
        return {"vehicle_types": [{"capacity": capacity, "count": self.vehicles}]}

    def fields(self, parts, rng):
        """The constant part of the travel costs: the distance."""
        coords = parts["coords"]
        return {"travel_time": np.hypot(*(coords[:, None] - coords[None]).transpose(2, 0, 1))}

    def distributions(self, instance: Instance, rng: np.random.Generator):
        """The weather's effect on every demand and every travel cost, and the noise."""
        a, b, g = map(float, self.signal.split("-"))
        n = instance.n_nodes
        arcs = weather_effects(n * n, b / a, rng).reshape(n, n, -1)
        upper = np.triu(np.ones((n, n), dtype=bool))[:, :, None]
        arcs = np.where(upper, arcs, arcs.transpose(1, 0, 2))  # both directions alike
        common = {
            "dist": "affine_context",
            "context": "weather",
            "terms": "products",
            "relative": True,  # shares of the constant part
            "noise": {"dist": "normal", "mean": 0.0, "std": float(np.sqrt(g / a))} if g else None,
        }
        # The lowest demand and cost are those of the authors' code (there, costs are times 10).
        demand = {"base": "demand", "coef": weather_effects(n, b / a, rng).tolist(), "lower": 1.0}
        cost = {"base": "travel_time", "coef": arcs.reshape(n * n, -1).tolist(), "lower": 0.01}
        return {"demand": common | demand, "travel_time": common | cost}


def write_weather(
    root: str | Path,
    customers: int = 20,
    signal: str = "0.6-0.2-0.2",
    fill: float = 0.5,
    vehicles: int = 1,
    *,
    n_instances: int = 1,
    seed: int = 0,
) -> InstanceSet:
    """Write one setting (one instance: the paper's fixed customers; several: flexible ones)."""
    point = f"n{customers}-s{signal}-f{fill}-k{vehicles}"
    return WeatherVRP(customers, signal, fill, vehicles).generate(
        n_instances,
        seed=seed,
        folder=Path(root) / point,
        name=f"Weather-dependent VRP {point}",
        reference="Iklassov et al. (2023), arXiv 2311.07708, Section 6",
        overwrite=True,
    )
