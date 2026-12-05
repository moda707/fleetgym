"""Pydantic models for each section of a `ProblemSpec`."""

from fleetgym.spec.models.base import FrozenModel, InstanceRef, NoParams
from fleetgym.spec.models.distributions import DistSpec, Revelation, UncertainSpec
from fleetgym.spec.models.problem import ENV_ID_PATTERN, ProblemSpec
from fleetgym.spec.models.sections import (
    AgentsSpec,
    ArrivalSpec,
    CollectionSource,
    ConstraintsSpec,
    DecisionsSpec,
    DynamicsSpec,
    FilesSource,
    FleetSpec,
    Meta,
    NetworkSpec,
    ObjectiveSpec,
    RecourseRuleSpec,
    RecourseSpec,
    RequestClassSpec,
    RequestDecisions,
    RequestRuleRef,
    RoutingDecisions,
    RoutingRuleRef,
    VehicleTypeSpec,
)
from fleetgym.spec.registries import PluginEntry

__all__ = [
    "ENV_ID_PATTERN",
    "AgentsSpec",
    "ArrivalSpec",
    "CollectionSource",
    "ConstraintsSpec",
    "DecisionsSpec",
    "DistSpec",
    "DynamicsSpec",
    "FilesSource",
    "FleetSpec",
    "FrozenModel",
    "InstanceRef",
    "Meta",
    "NetworkSpec",
    "NoParams",
    "ObjectiveSpec",
    "PluginEntry",
    "ProblemSpec",
    "RecourseRuleSpec",
    "RecourseSpec",
    "RequestClassSpec",
    "RequestDecisions",
    "RequestRuleRef",
    "Revelation",
    "RoutingDecisions",
    "RoutingRuleRef",
    "UncertainSpec",
    "VehicleTypeSpec",
]
