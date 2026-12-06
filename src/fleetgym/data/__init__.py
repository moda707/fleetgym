"""Instances: the `Instance` container, schemas, file formats, instance sets and solutions (L1).

Instances come from files, instance sets or benchmark collections, or from generators you write
by subclassing the classes of `fleetgym.data.generation` (ADR 0034); FleetGym ships no numbers.
"""

from fleetgym.data.generation import (
    DeterministicGenerator,
    DynamicGenerator,
    InstanceGenerator,
    StochasticGenerator,
    Streams,
)
from fleetgym.data.instance import Instance
from fleetgym.data.instance_set import InstanceSet, read_instance_set, write_instance_set
from fleetgym.data.readers import READERS, read_instance, write_instance
from fleetgym.data.schema import (
    CORE_SCHEMA,
    FieldSpec,
    InstanceSchema,
    get_schema,
    load_schema,
    register_schema,
)
from fleetgym.data.solution import Solution, read_solution

__all__ = [
    "CORE_SCHEMA",
    "READERS",
    "DeterministicGenerator",
    "DynamicGenerator",
    "FieldSpec",
    "Instance",
    "InstanceGenerator",
    "InstanceSchema",
    "InstanceSet",
    "Solution",
    "StochasticGenerator",
    "Streams",
    "get_schema",
    "load_schema",
    "read_instance",
    "read_instance_set",
    "read_solution",
    "register_schema",
    "write_instance",
    "write_instance_set",
]
