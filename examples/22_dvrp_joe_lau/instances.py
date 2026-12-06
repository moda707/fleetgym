"""Synthetic days with the structure of Joe and Lau (2020).

From the paper: 48 customer locations, 2 vehicles, 22 orders a day on average, of which a share (the
degree of dynamism) arrives during the day by a Poisson process; planned routes for the others; a
lunch hour without deliveries. Synthetic, because the paper's data are not public: everything else.
Times are minutes; 0 is the start of the day.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from fleetgym.data import DynamicGenerator, InstanceSet

LOCATIONS, VEHICLES, ORDERS = 48, 2, 22  # the paper
SIDE = 60.0  # minutes of travel across the area
LUNCH = [240.0, 300.0]
LAST_ORDER = 420.0
CLOSES = 1440.0  # never binds: late deliveries are penalized, not forbidden


class PlannedDays(DynamicGenerator):
    """One day: planned routes for the known orders, and where new orders come from."""

    source_label = "examples/22 (synthetic, structure of Joe and Lau 2020)"

    def __init__(self, dod: float) -> None:
        self.dod = dod
        self.known = round(ORDERS * (1 - dod))
        # The same locations and order frequencies every day.
        rng = np.random.default_rng(48)
        self.sites = rng.uniform(0, SIDE, size=(LOCATIONS, 2))
        self.frequency = rng.dirichlet(np.ones(LOCATIONS))

    def nodes(self, parts, rng):
        """The depot, then the locations: those with a known order first."""
        drawn = rng.choice(LOCATIONS, size=self.known, replace=False, p=self.frequency)
        order = np.r_[drawn, np.setdiff1d(np.arange(LOCATIONS), drawn)]
        return {"coords": np.vstack([[SIDE / 2, SIDE / 2], self.sites[order]])}

    def demands(self, parts, rng):
        """No demands (the vehicles' capacity does not matter)."""
        return np.zeros(LOCATIONS + 1)

    def fleet(self, parts, rng):
        """Two identical vehicles."""
        return {"vehicle_types": [{"count": VEHICLES}]}

    def service_times(self, parts, rng):
        """Ten minutes per delivery."""
        return np.r_[0.0, np.full(LOCATIONS, 10.0)]

    def time_windows(self, parts, rng):
        """Two-hour windows during the day."""
        opens = np.r_[0.0, rng.uniform(0, LAST_ORDER, size=LOCATIONS)]
        return np.column_stack([opens, np.r_[CLOSES, opens[1:] + 120]])

    def fields(self, parts, rng):
        """The lunch hour, and the plan: half of the area per vehicle, in order of the windows."""
        coords, opens = parts["coords"], parts["time_windows"][:, 0]
        vehicle, position = np.full(LOCATIONS + 1, -1), np.zeros(LOCATIONS + 1, dtype=int)
        known = 1 + np.argsort(coords[1 : self.known + 1, 0])
        for v, stops in enumerate(np.array_split(known, VEHICLES)):
            vehicle[stops] = v
            position[stops[np.argsort(opens[stops])]] = np.arange(stops.size)
        return {
            "initial_customers": self.known,
            "plan_vehicle": vehicle,
            "plan_order": position,
            "service_breaks": [LUNCH],
            "cutoff": LAST_ORDER,
        }

    def dynamics(self, instance, rng):
        """New orders: Poisson, at the locations by their frequency, two hours to deliver."""
        coords = instance.coords
        assert coords is not None
        site = [int(np.argmin(np.abs(self.sites - c).sum(axis=1))) for c in coords[1:]]
        return {
            "arrivals": {"process": "poisson", "rate": ORDERS * self.dod / LAST_ORDER},
            "request.location": {"dist": "nodes", "weights": self.frequency[site].tolist()},
            "request.time_window_width": {"dist": "fixed", "value": 120.0},
            "request.service_time": {"dist": "fixed", "value": 10.0},
        }


def write_days(root: str | Path, n_days: int = 10, seed: int = 0) -> dict[float, InstanceSet]:
    """Write ``n_days`` planned days per degree of dynamism, as sets ``<root>/dod<dod>``."""
    return {
        dod: PlannedDays(dod).generate(
            n_days,
            seed=seed,
            folder=Path(root) / f"dod{dod}",
            name=f"Planned days, degree of dynamism {dod}",
            reference="Synthetic, with the structure of Joe and Lau (2020)",
            overwrite=True,
        )
        for dod in (0.3, 0.5, 0.7)
    }
