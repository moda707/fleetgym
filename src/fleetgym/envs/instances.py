"""Where the episodes' instances come from: the ``instances`` argument of the environments."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from fleetgym.data.generation import InstanceGenerator
from fleetgym.data.instance import Instance
from fleetgym.data.instance_set import InstanceSet, read_instance_set
from fleetgym.errors import ConfigError

__all__ = ["InstancesLike", "Pool"]

#: A generator (a new instance every episode), or instances to choose from.
InstancesLike = InstanceGenerator | InstanceSet | Sequence[Instance] | str | Path

_PROBES = 20


class Pool:
    """Draws the instance of each episode.

    A generator builds a new instance per episode. From a list, an instance set or its folder, one
    instance is chosen at random. The draw depends on the episode's seed only.
    """

    def __init__(self, instances: InstancesLike) -> None:
        self.generator: InstanceGenerator | None = None
        if isinstance(instances, InstanceGenerator):
            self.generator = instances
            self.examples = instances.instances(_PROBES, seed=0)
        elif isinstance(instances, type) and issubclass(instances, InstanceGenerator):
            raise ConfigError(
                f"pass an object, not the class: `instances={instances.__name__}(...)`"
            )
        elif isinstance(instances, str | Path):
            self.examples = list(read_instance_set(instances))
        else:
            self.examples = list(instances)
        if not self.examples or not all(isinstance(i, Instance) for i in self.examples):
            raise ConfigError(
                "`instances` must be an instance generator, a list of instances, an instance set "
                "or its folder, and not empty"
            )

    def largest(self) -> Instance:
        """The instance with the most nodes.

        Raises
        ------
        ConfigError
            If a generator's instances differ in size: the largest one is then not known.
        """
        sizes = sorted({i.n_nodes for i in self.examples})
        if self.generator is not None and len(sizes) > 1:
            raise ConfigError(
                f"the instances of {type(self.generator).__name__} differ in size ({sizes[0]} to "
                f"{sizes[-1]} nodes in {_PROBES} draws): pass `max_nodes=` with the largest "
                "number of nodes that can occur, depot included"
            )
        return max(self.examples, key=lambda i: i.n_nodes)

    def draw(self, rng: np.random.Generator) -> Instance:
        """The instance of an episode."""
        if self.generator is not None:
            return self.generator.instances(1, seed=int(rng.integers(2**31)))[0]
        return self.examples[int(rng.integers(len(self.examples)))]
