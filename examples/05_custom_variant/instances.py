"""Instances of the rural parcel collection variant, in the schema ``rural-parcels.schema.yaml``.

FleetGym ships no instances: a variant comes with the generator that makes its data (a subclass of
`fleetgym.data.StochasticGenerator`). This one draws customers around a few villages and writes
them as an instance set.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from fleetgym.data import InstanceSet, StochasticGenerator, load_schema

HERE = Path(__file__).resolve().parent
SCHEMA = load_schema(HERE / "rural-parcels.schema.yaml")


class Villages(StochasticGenerator):
    """Customers normal around 4 villages in a 100 x 100 area; the depot in the middle."""

    schema = SCHEMA.id
    source_label = "examples/05"

    def __init__(self, customers: int = 24) -> None:
        self.customers = customers

    def nodes(self, parts, rng):
        """The depot, then customers around four village centers (kept for `fields`)."""
        centers = rng.uniform(15.0, 85.0, size=(4, 2))
        village = rng.integers(0, 4, size=self.customers)
        noise = rng.normal(0.0, 6.0, size=(self.customers, 2))
        parts["village"] = np.concatenate([[0], village + 1])
        return {"coords": np.vstack([[50.0, 50.0], np.clip(centers[village] + noise, 0, 100)])}

    def demands(self, parts, rng):
        """The mode of each customer's triangular demand."""
        return np.concatenate([[0.0], rng.integers(1, 9, size=self.customers)])

    def fleet(self, parts, rng):
        """Six vans of capacity 15."""
        return {"vehicle_types": [{"capacity": 15.0, "count": 6}]}

    def fields(self, parts, rng):
        """The schema's own fields: each customer's village and the variant's constants."""
        return {
            "village": parts["village"],
            "max_stops": 5,
            "restock_radius": 40.0,
            "courier_price": 3.0,
        }

    def distributions(self, instance, rng):
        """A triangular demand around the instance's demand (the custom distribution)."""
        return {"demand": {"dist": "triangular_demand", "low": 0, "mode": "demand", "high": 12}}


def write_villages(folder: str | Path, n_instances: int = 10, seed: int = 0) -> InstanceSet:
    """Write ``n_instances`` village instances as an instance set (the seed is recorded)."""
    return Villages().generate(
        n_instances, seed=seed, folder=folder, name="rural parcels", overwrite=True
    )
