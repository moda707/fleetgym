"""Days of the EURO Meets NeurIPS 2022 competition (Kool et al. 2023), from its static instances.

The official environment (github.com/ortec/euro-neurips-vrp-2022-quickstart) derives the dispatch
epochs of a day from the static instance: the first and last epochs are those in which the
earliest- and latest-opening customers could first be dispatched, vehicles leave one hour after
their epoch, and 100 candidate orders arrive per epoch. The static instances are downloaded from
ORTEC's repository (CC BY-NC 4.0) and checked against checksums.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from fleetgym.data import DynamicGenerator, Instance, InstanceSet, read_instance
from fleetgym.data.download import fetch

HOUR = 3600.0  # EPOCH_DURATION and MARGIN_DISPATCH of the official environment
PER_EPOCH = 100  # MAX_REQUESTS_PER_EPOCH


class EuroDays(DynamicGenerator):
    """The static instance, with the hourly batches of orders of its day."""

    source_label = "examples/19 (Kool et al. 2023)"

    def __init__(self, names: Sequence[str]) -> None:
        self.names = list(names)

    def read(self, index: int) -> Instance:
        """The competition's static instance, downloaded and verified."""
        return read_instance(fetch("euro-neurips/2022", self.names[index]))

    def instance_name(self, index: int, source: Instance | None) -> str:
        """The static instance's name."""
        assert source is not None
        return source.name

    def epochs(self, instance: Instance) -> tuple[int, int]:
        """The first and last epoch with orders (``start_epoch``, ``end_epoch``)."""
        assert instance.time_windows is not None
        opens = instance.time_windows[1:, 0]
        first, last = (max((t - HOUR) // HOUR, 0) for t in (opens.min(), opens.max()))
        return int(first), int(last)

    def fields(self, parts, rng):
        """No order after the last epoch; its vehicles leave one hour later."""
        return {
            **super().fields(parts, rng),
            "cutoff": HOUR * (self.epochs(parts["source"])[1] + 1),
        }

    def dynamics(self, instance, rng):
        """100 candidate orders per hour, from the first epoch."""
        offset = HOUR * (self.epochs(instance)[0] + 1)
        batches = {"process": "batch", "per_period": PER_EPOCH, "period": HOUR, "offset": offset}
        return {"arrivals": batches}


def write_euro(folder: str | Path, names: Sequence[str]) -> InstanceSet:
    """Write the days of the static instances ``names`` as one set."""
    return EuroDays(names).generate(
        len(names),
        seed=0,
        folder=folder,
        name="EURO Meets NeurIPS 2022, dynamic VRPTW",
        reference="Kool et al. (2023), Sections 2-3; instances by ORTEC, CC BY-NC 4.0",
        overwrite=True,
    )
