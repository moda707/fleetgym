"""Instances of the partially dynamic VRPTW of Bent and Van Hentenryck (2004), Section 6.1.

Each customer of Solomon's RC101, RC102 and RC104 is a region. The day [0, H], H = 240, has three
periods; period 0 is before the day. A region's label (0, 1 or 2) says in which periods it may call,
and the class of the instance with which probabilities. A call in period k comes uniformly between
(k - 1) H / 3 and min(latest, k H / 3 - 1), where ``latest`` is the last time a vehicle can leave
the depot, serve the region and be back.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from fleetgym.data import DynamicGenerator, Instance, InstanceSet, read_instance
from fleetgym.data.download import fetch

#: Probability of a call in periods 0, 1 and 2 of a label-2 region, by class.
LABEL_2 = {1: (0.5, 0.4, 0.1), 2: (0.5, 0.1, 0.4), 4: (0.2, 0.2, 0.6)}
#: Vehicles of the offline solutions, averaged over the paper's five instances (Tables 1 to 4).
OFFLINE = {
    "RC101": {1: 14.2, 2: 13.6, 3: 13.6, 4: 14.0},
    "RC102": {1: 12.2, 2: 12.4, 3: 12.4, 4: 12.8},
    "RC104": {1: 9.8, 2: 10.2, 3: 10.0, 4: 10.6},
}


class BentDays(DynamicGenerator):
    """A Solomon instance whose customers call with the probabilities of one class."""

    source_label = "examples/20 (Bent and Van Hentenryck 2004, Section 6.1)"

    def __init__(self, problem: str, klass: int) -> None:
        self.problem, self.klass = problem, klass

    def read(self, index: int) -> Instance:
        """Solomon's instance, downloaded and verified."""
        return read_instance(fetch("solomon/100", self.problem.lower()))

    def instance_name(self, index: int, source: Instance | None) -> str:
        """``<problem>-class<class>-<index>``."""
        return f"{self.problem}-class{self.klass}-{index}"

    def fleet(self, parts, rng):
        """The offline solution's vehicles plus two."""
        count = round(OFFLINE[self.problem][self.klass]) + 2
        return {"vehicle_types": [{"capacity": parts["source"].capacity, "count": count}]}

    def probabilities(self, label: int, rng: np.random.Generator) -> tuple[float, ...]:
        """The probability of a call in each period, for a region with this label."""
        if label < 2:
            return ((1.0,), (0.5, 0.5))[label]
        # Class 3: each region follows class 1 or class 2, with probability 1/2 each.
        return LABEL_2[int(rng.integers(1, 3)) if self.klass == 3 else self.klass]

    def dynamics(self, instance, rng):
        """One possible call per region and period."""
        coords, windows, service = instance.coords, instance.time_windows, instance.service_times
        assert coords is not None
        assert windows is not None
        assert service is not None
        third = windows[0, 1] / 3
        calls = []
        for c in range(1, instance.n_nodes):
            away = float(np.hypot(*(coords[c] - coords[0])))
            closes = windows[c, 1]
            back = 3 * third - service[c] - 2 * away
            latest = min(closes - away, back)
            label = int(np.ceil(closes / third)) - 1  # the third in which the window closes
            for k, p in enumerate(self.probabilities(label, rng)):
                span = ((k - 1) * third, min(latest, k * third - 1)) if k else (0.0, 0.0)
                calls.append((c, *map(float, span), p))
        node, start, end, p = map(list, zip(*calls, strict=True))
        table = {"node": node, "start": start, "end": end, "probability": p}
        return {"arrivals": {"process": "per_customer", **table}}


def write_bent(root: str | Path, seed: int = 0) -> dict[str, InstanceSet]:
    """Write the 12 settings as sets ``<root>/<problem>-class<class>``."""
    return {
        f"{problem}-class{klass}": BentDays(problem, klass).generate(
            5 if klass == 3 else 1,  # only class 3 draws its probabilities
            seed=seed,
            folder=Path(root) / f"{problem}-class{klass}",
            name=f"Partially dynamic VRPTW {problem}, class {klass}",
            reference="Bent and Van Hentenryck (2004), Section 6.1; customers by Solomon (1987)",
            overwrite=True,
        )
        for problem, classes in OFFLINE.items()
        for klass in classes
    }
