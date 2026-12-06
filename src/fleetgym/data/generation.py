"""Instance generators: one structure for every way of producing instances (ADR 0034).

A generator builds instances (data, distribution parameters, request tables) and writes them as
an instance set. Subclass the class closest to your data and override its hooks:

* `InstanceGenerator`: the pipeline (`read`, `build`, `write`, `generate`); subclass it to build
  instances any way you like.
* `DeterministicGenerator`: builds an instance from hooks, in this order: `nodes`, `demands`,
  `fleet`, `time_windows`, `service_times`, `fields`; then `extend`.
* `StochasticGenerator`: adds the instance's ``distributions`` (`distributions` hook).
* `DynamicGenerator`: adds arrivals and request distributions, or a request table to replay
  (`dynamics` hook).

Stochastic and dynamic combine by inheriting both (``class Day(StochasticGenerator,
DynamicGenerator)``): `extend` is cooperative, so both blocks are added.

A **transform** reads an existing instance (`read`, for example a Solomon file) and changes some
of its fields: the hooks of `DeterministicGenerator` keep the read instance's values unless you
override them. Without a read instance, `nodes`, `demands` and `fleet` must be overridden:
FleetGym chooses no numbers for you.

Randomness: one seed per call to `generate` (or `instances`); instance ``i`` and hook ``h`` draw
from their own stream keyed by ``(i, h)``, so overriding one hook leaves the draws of the others
unchanged.

Examples
--------
>>> import numpy as np
>>> class Square(DeterministicGenerator):
...     def __init__(self, customers: int, capacity: float) -> None:
...         self.customers, self.capacity = customers, capacity
...     def nodes(self, parts, rng):
...         points = rng.uniform(0, 100, size=(self.customers, 2))
...         return {"coords": np.vstack([[50.0, 50.0], points])}
...     def demands(self, parts, rng):
...         return np.concatenate([[0.0], rng.integers(1, 10, size=self.customers)])
...     def fleet(self, parts, rng):
...         return {"vehicle_types": [{"capacity": self.capacity}]}
>>> instances = Square(customers=5, capacity=30.0).instances(2, seed=0)
>>> [inst.n_nodes for inst in instances]
[6, 6]
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from fleetgym.data.instance import Instance
from fleetgym.data.instance_set import InstanceSet, write_instance_set
from fleetgym.errors import ConfigError, InstanceError

__all__ = [
    "DeterministicGenerator",
    "DynamicGenerator",
    "InstanceGenerator",
    "StochasticGenerator",
    "Streams",
]

_UINT32 = 2**32


def _hook_id(name: str) -> int:
    """Stable 32-bit identifier of a hook name (the scheme of `fleetgym.uncertainty.streams`)."""
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:4], "little")


class Streams:
    """The random streams of one instance: ``streams("demands")`` is the generator of a hook.

    Parameters
    ----------
    seed
        The seed of the call to `InstanceGenerator.generate` (non-negative).
    index
        The instance's position in the set (0-based).
    """

    def __init__(self, seed: int, index: int) -> None:
        if seed < 0:
            raise ValueError(f"seeds must be non-negative, got {seed}")
        self.seed, self.index = int(seed), int(index)

    def __call__(self, hook: str) -> np.random.Generator:
        """A fresh generator for ``hook`` of this instance (the same hook gives the same stream)."""
        sequence = np.random.SeedSequence(
            entropy=self.seed, spawn_key=(self.index % _UINT32, _hook_id(hook))
        )
        return np.random.Generator(np.random.PCG64(sequence))


class InstanceGenerator(ABC):
    """The pipeline every generator follows: read, build, validate, write.

    Subclasses set `schema` (the instance schema their instances follow) and implement `build`.
    The generator's public attributes are its parameters: they are written to the set's manifest
    (`params`), so they must be JSON-serializable.
    """

    schema: ClassVar[str] = "fleetgym/core/1"

    def read(self, index: int) -> Instance | None:
        """The input instance of instance ``index`` (default: none; a transform returns one)."""
        return None

    @abstractmethod
    def build(self, source: Instance | None, streams: Streams, index: int) -> Instance:
        """Instance ``index``, from the read instance (if any) and the instance's streams."""

    def instance_name(self, index: int, source: Instance | None) -> str:
        """The name of instance ``index`` (default: source or class name, 1-based index)."""
        stem = source.name if source is not None else type(self).__name__.lower()
        return f"{stem}-{index + 1:04d}"

    def params(self) -> dict[str, Any]:
        """The generator's parameters: its public attributes (written to the manifest).

        Raises
        ------
        ConfigError
            If a parameter is not JSON-serializable.
        """
        out = {k: v for k, v in vars(self).items() if not k.startswith("_")}
        try:
            json.dumps(out, default=_json_default)
        except TypeError as exc:
            raise ConfigError(
                f"{type(self).__name__}: generator parameters must be JSON-serializable ({exc}); "
                "keep other attributes private (`_name`) or override `params`"
            ) from None
        return json.loads(json.dumps(out, default=_json_default))

    def apply(self, source: Instance | None = None, *, seed: int = 0, index: int = 0) -> Instance:
        """Build one instance from ``source`` (a transform of an instance you already have)."""
        return self.build(source, Streams(seed, index), index)

    def instances(self, n: int, seed: int) -> list[Instance]:
        """Build ``n`` instances from ``seed`` (validated against `schema`, not written).

        Raises
        ------
        InstanceError
            If an instance is invalid; the message names the generator and the instance.
        """
        out = []
        for index in range(n):
            source = self.read(index)
            try:
                instance = self.build(source, Streams(seed, index), index)
            except InstanceError as exc:
                raise InstanceError(f"{type(self).__name__}, instance {index}: {exc}") from None
            if instance.schema != self.schema:
                raise InstanceError(
                    f"{type(self).__name__}, instance {index}: follows {instance.schema!r}, the "
                    f"generator declares {self.schema!r}"
                )
            out.append(instance)
        return out

    def write(
        self,
        instances: Sequence[Instance],
        folder: str | Path,
        *,
        name: str,
        reference: str = "",
        seed: int | None = None,
        overwrite: bool = False,
    ) -> InstanceSet:
        """Write ``instances`` as a set, with the generator's class, parameters and seed."""
        cls = type(self)
        try:
            version = metadata.version("fleetgym")
        except metadata.PackageNotFoundError:  # pragma: no cover - running from a source tree
            version = "unknown"
        return write_instance_set(
            instances,
            folder,
            name=name,
            reference=reference,
            produced_by=f"{cls.__module__}.{cls.__qualname__}",
            overwrite=overwrite,
            generator={
                "class": f"{cls.__module__}.{cls.__qualname__}",
                "params": self.params(),
                "seed": seed,
                "fleetgym_version": version,
            },
        )

    def generate(
        self,
        n: int,
        seed: int,
        folder: str | Path,
        *,
        name: str | None = None,
        reference: str = "",
        overwrite: bool = False,
    ) -> InstanceSet:
        """Build ``n`` instances from ``seed`` and write them as a set in ``folder``."""
        return self.write(
            self.instances(n, seed),
            folder,
            name=name or type(self).__name__,
            reference=reference,
            seed=seed,
            overwrite=overwrite,
        )


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"{type(value).__name__} is not JSON-serializable")


#: Keys `DeterministicGenerator.nodes` may return.
NODE_KEYS = ("coords", "distance_matrix", "n_depots", "edge_weight_type")
#: Keys `DeterministicGenerator.fleet` may return.
FLEET_KEYS = ("capacity", "n_vehicles", "vehicle_types")


class DeterministicGenerator(InstanceGenerator):
    """An instance built from hooks, each with its own stream (see the module docstring).

    Each hook receives ``parts`` (a dict: ``source``, the read instance or None, and what the
    earlier hooks returned) and its random generator. A hook may also store values in ``parts``
    for later hooks (for example the cluster of each customer, for a node field). Without a read
    instance, `nodes`, `demands` and `fleet` must be overridden; the other hooks default to
    absent. With one, every hook keeps the read instance's values unless overridden.
    """

    #: What the ``source`` field of built instances says (default: the class name).
    source_label: ClassVar[str] = ""

    def nodes(self, parts: dict[str, Any], rng: np.random.Generator) -> Mapping[str, Any]:
        """The nodes: ``coords`` and/or ``distance_matrix``, ``n_depots``, ``edge_weight_type``.

        ``coords`` is N x 2, ``distance_matrix`` N x N; ``edge_weight_type`` (optional) is the
        VRPLIB distance convention.
        """
        source = self._source(parts, "nodes")
        return {
            "coords": source.coords,
            "distance_matrix": source.distance_matrix,
            "n_depots": source.n_depots,
            "edge_weight_type": source.edge_weight_type,
        }

    def demands(self, parts: dict[str, Any], rng: np.random.Generator) -> NDArray[np.float64]:
        """Demand per node (0 at depots)."""
        return self._source(parts, "demands").demands

    def fleet(self, parts: dict[str, Any], rng: np.random.Generator) -> Mapping[str, Any]:
        """The fleet: ``vehicle_types`` (a list of mappings), or ``capacity`` and ``n_vehicles``."""
        source = self._source(parts, "fleet")
        return {"vehicle_types": [dict(vt) for vt in source.vehicle_types]}

    def time_windows(
        self, parts: dict[str, Any], rng: np.random.Generator
    ) -> NDArray[np.float64] | None:
        """``[open, close]`` per node (default: the read instance's, else none)."""
        source = parts.get("source")
        return source.time_windows if source is not None else None

    def service_times(
        self, parts: dict[str, Any], rng: np.random.Generator
    ) -> NDArray[np.float64] | None:
        """Service time per node (default: the read instance's, else none)."""
        source = parts.get("source")
        return source.service_times if source is not None else None

    def fields(self, parts: dict[str, Any], rng: np.random.Generator) -> Mapping[str, Any]:
        """Other schema fields: global values, node arrays (default: the read instance's)."""
        source = parts.get("source")
        if source is None:
            return {}
        return {k: v for k, v in source.extra.items() if not k.startswith("_")}

    def extend(self, instance: Instance, streams: Streams) -> Instance:
        """Add to the built instance (cooperative: subclasses call ``super().extend`` first)."""
        return instance

    def build(self, source: Instance | None, streams: Streams, index: int) -> Instance:
        """Run the hooks in order, build the instance (validated) and `extend` it."""
        parts: dict[str, Any] = {"source": source}
        nodes = dict(self.nodes(parts, streams("nodes")))
        _check_keys(self, "nodes", nodes, NODE_KEYS)
        parts.update(nodes)
        parts["demands"] = np.asarray(self.demands(parts, streams("demands")), dtype=float)
        fleet = dict(self.fleet(parts, streams("fleet")))
        _check_keys(self, "fleet", fleet, FLEET_KEYS)
        parts.update(fleet)
        parts["time_windows"] = self.time_windows(parts, streams("time_windows"))
        parts["service_times"] = self.service_times(parts, streams("service_times"))
        fields = dict(self.fields(parts, streams("fields")))
        instance = Instance(
            name=self.instance_name(index, source),
            source=self.source_label or type(self).__name__,
            demands=parts["demands"],
            coords=nodes.get("coords"),
            distance_matrix=nodes.get("distance_matrix"),
            edge_weight_type=nodes.get("edge_weight_type"),
            n_depots=int(nodes.get("n_depots", 1)),
            capacity=fleet.get("capacity"),
            n_vehicles=fleet.get("n_vehicles"),
            vehicle_types=tuple(dict(vt) for vt in fleet.get("vehicle_types", ())),
            time_windows=parts["time_windows"],
            service_times=parts["service_times"],
            extra=fields,
            schema=self.schema,
            meta=dict(source.meta) if source is not None else {},
            distributions=dict(source.distributions) if source is not None else {},
        )
        return self.extend(instance, streams)

    def _source(self, parts: dict[str, Any], hook: str) -> Instance:
        source = parts.get("source")
        if source is None:
            raise NotImplementedError(
                f"{type(self).__name__}: override `{hook}` (there is no read instance to copy)"
            )
        return source


def _check_keys(gen: object, hook: str, value: Mapping[str, Any], keys: Sequence[str]) -> None:
    unknown = sorted(set(value) - set(keys))
    if unknown:
        raise ConfigError(f"{type(gen).__name__}.{hook} returned {unknown}; known: {list(keys)}")


class StochasticGenerator(DeterministicGenerator):
    """Adds the instance's ``distributions`` (the uncertain values' distributions)."""

    @abstractmethod
    def distributions(
        self, instance: Instance, rng: np.random.Generator
    ) -> Mapping[str, Mapping[str, Any]]:
        """Distributions by source (``{"demand": {"dist": "poisson", "mean": "demand"}}``)."""

    def extend(self, instance: Instance, streams: Streams) -> Instance:
        """Merge `distributions` into the instance's ``distributions`` block."""
        instance = super().extend(instance, streams)
        block = dict(self.distributions(instance, streams("distributions")))
        return dataclasses.replace(instance, distributions={**instance.distributions, **block})


class DynamicGenerator(DeterministicGenerator):
    """Adds the requests of the day: arrivals and request distributions, or a request table."""

    @abstractmethod
    def dynamics(
        self, instance: Instance, rng: np.random.Generator
    ) -> Mapping[str, Mapping[str, Any]]:
        """The dynamic part of the ``distributions`` block.

        ``arrivals``, ``request.location``, ``request.demand``, ... and ``cancellation``, or
        ``requests`` (a table to replay).
        """

    def extend(self, instance: Instance, streams: Streams) -> Instance:
        """Merge `dynamics` into the instance's ``distributions`` block."""
        instance = super().extend(instance, streams)
        block = dict(self.dynamics(instance, streams("dynamics")))
        return dataclasses.replace(instance, distributions={**instance.distributions, **block})
