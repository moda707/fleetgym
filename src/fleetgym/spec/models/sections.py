"""Models of the sections of a `ProblemSpec` other than uncertainty.

Sections: ``meta``, ``instance_source``, ``network``, ``fleet``, ``constraints``, ``dynamics``,
``decisions``, ``recourse``, ``objective`` and ``agents``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping
from typing import Annotated, Any, ClassVar, Literal

from pydantic import (
    Field,
    GetJsonSchemaHandler,
    ValidationError,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema

from fleetgym.spec.models.base import (
    FlatPluginModel,
    FrozenJSON,
    FrozenMap,
    FrozenModel,
    InstanceRef,
    NonNegativeOrRef,
    NoParams,
    PositiveOrRef,
    ReservedParams,
    StatusLiteral,
    reraise_nested,
    validate_plugin_params,
)
from fleetgym.spec.models.distributions import DistSpec
from fleetgym.spec.registries import (
    ARRIVAL_PROCESSES,
    CONSTRAINTS,
    COST_COMPONENTS,
    DECISION_LAYERS,
    FAILURE_TYPES,
    INTERFACES,
    LAYER_RULES,
    NETWORKS,
    OBSERVATIONS,
    PLAN_GENERATORS,
    RECOURSE_RULES,
    REQUEST_RULES,
    REQUEST_SAMPLERS,
    ROUTING_DECISIONS,
    ROUTING_RULES,
    PluginEntry,
)

__all__ = [
    "LEXICOGRAPHIC_BASE",
    "REVENUE_COMPONENTS",
    "AgentsSpec",
    "ArrivalSpec",
    "CollectionSource",
    "DecisionsSpec",
    "DynamicsSpec",
    "FilesSource",
    "FleetSpec",
    "InstanceSourceSpec",
    "Meta",
    "NetworkSpec",
    "ObjectiveSpec",
    "RecourseRuleSpec",
    "RequestClassSpec",
    "SplitParams",
    "VehicleTypeSpec",
]

PositiveFloat = Annotated[float, Field(gt=0.0)]
NonNegativeFloat = Annotated[float, Field(ge=0.0)]
PositiveInt = Annotated[int, Field(gt=0)]


_NoParams = NoParams


# --------------------------------------------------------------------------- meta


class Meta(FrozenModel):
    """Documentation and replication data. Not hashed and never inherited through ``extends``.

    Attributes
    ----------
    status
        ``stable``: passes the replication suite. ``experimental``: implemented, not yet
        replicated. ``planned``: validates against the schema but cannot be made into an
        environment in this version.
    name
        Display name.
    description
        One-paragraph description.
    references
        Citation keys of the defining papers.
    instances
        Benchmark instances used for replication (free-form).
    expected
        Replication targets (free-form until the replication suite defines its schema).
    """

    name: str | None = None
    description: str | None = None
    status: StatusLiteral = "experimental"
    references: tuple[str, ...] = ()
    instances: FrozenJSON = None
    expected: FrozenJSON = None


# --------------------------------------------------------------------------- instance source


class FilesSource(FrozenModel):
    """Load instances from files or instance sets (relative paths resolve against the config file).

    A path may be an instance file (FleetGym JSON, VRPLIB or Solomon) or the folder of an instance
    set (`fleetgym.data.read_instance_set`); each episode draws one instance among all of them.

    Attributes
    ----------
    type
        `files`.
    paths
        Instance files or instance-set folders (relative paths resolve against the config file);
        each episode draws one instance among all of them.
    format
        File format: `fleetgym`, `vrplib` or `solomon` (none: recognized from the file).
    """

    type: Literal["files"] = "files"
    paths: tuple[str, ...] = Field(min_length=1)
    format: Literal["fleetgym", "vrplib", "solomon"] | None = None


class CollectionSource(FrozenModel):
    """One instance of a benchmark collection with a shipped manifest, downloaded and verified.

    Attributes
    ----------
    type
        ``collection``.
    collection
        Collection name: ``cvrplib/X`` or ``solomon/100`` (listed in the spec reference).
    name
        Instance name in the collection's manifest, for example ``r101``.
    first_customers
        Keep only the first ``n`` customers (in file order), as papers that use subsets do.
    drop
        Instance fields to remove (``time_windows``, ``service_times``), for problems that ignore
        them.
    """

    type: Literal["collection"] = "collection"
    collection: str
    name: str
    first_customers: PositiveInt | None = None
    drop: tuple[Literal["time_windows", "service_times"], ...] = ()

    @model_validator(mode="after")
    def _known(self) -> CollectionSource:
        from fleetgym.data.download import load_collection
        from fleetgym.errors import InstanceError

        try:
            load_collection(self.collection).info(self.name)
        except InstanceError as exc:
            raise ValueError(str(exc)) from None
        if len(set(self.drop)) != len(self.drop):
            raise ValueError("`drop` lists a field twice")
        return self


InstanceSourceSpec = Annotated[FilesSource | CollectionSource, Field(discriminator="type")]


# --------------------------------------------------------------------------- network


class EuclideanParams(FrozenModel):
    """Euclidean distances between instance coordinates.

    Attributes
    ----------
    rounding
        ``none`` keeps double precision. ``nearest_int`` rounds each arc to the nearest integer,
        as in the TSPLIB ``EUC_2D`` convention. ``from_instance``: the instance's convention, its
        global ``edge_weight_type`` (``EUC_2D`` rounds to the nearest integer; no value or
        ``EXACT_2D`` keeps double precision).
    speed
        Travel time equals distance divided by ``speed``.
    time_rounding
        ``none`` keeps travel times as computed. ``ceil`` rounds each travel time up to a whole
        time unit (Ulmer et al.: Euclidean kilometers at 25 km/h, rounded up to whole minutes).
        Distances are not affected.
    time_model
        Reserved for time-dependent travel (not in this version).
    """

    rounding: Literal["none", "nearest_int", "from_instance"] = "none"
    speed: PositiveFloat = 1.0
    time_rounding: Literal["none", "ceil"] = "none"
    time_model: FrozenJSON = None


class MatrixParams(FrozenModel):
    """Explicit distance (and optional time) matrices taken from the instance.

    Attributes
    ----------
    speed
        Travel time = distance / speed when the instance gives no travel-time matrix.
    """

    speed: PositiveFloat = 1.0


NETWORKS.register("euclidean", PluginEntry(EuclideanParams, description="Euclidean coordinates"))
NETWORKS.register("matrix", PluginEntry(MatrixParams, description="Explicit matrices"))


class NetworkSpec(FlatPluginModel):
    """The travel network, written flat in YAML: ``{type: euclidean, rounding: none}``."""

    discriminator: ClassVar[str] = "type"
    registry = NETWORKS


# --------------------------------------------------------------------------- fleet


class VehicleTypeSpec(FrozenModel):
    """One vehicle type.

    Attributes
    ----------
    name
        Type name, unique in the fleet.
    capacity
        Vehicle capacity; ``from_instance`` reads the instance's capacity.
    count
        Number of vehicles; required for ``fixed`` and ``limited`` fleets, forbidden for
        ``unlimited`` ones. ``from_instance`` reads the instance's vehicle count.
    fixed_cost
        Cost charged once per vehicle used. Not built in this version: a positive value raises
        `NotInScopeError` when the environment is built (use the ``vehicles`` objective weight).
    """

    name: str = Field(min_length=1)
    capacity: PositiveOrRef | None = None
    count: PositiveInt | InstanceRef | None = None
    fixed_cost: NonNegativeFloat = 0.0


class FleetSpec(FrozenModel):
    """The fleet: vehicle types, sizing mode and shift.

    Attributes
    ----------
    sizing
        ``fixed``: exactly ``count`` vehicles per type are available. ``limited``: at most
        ``count`` may be used. ``unlimited``: as many as needed.
    types
        ``from_instance`` (the default): the instance's ``vehicle_types`` (capacity, count, fixed
        cost). Or explicit types, for quick experiments.
    shift
        Start and end of the working day: two numbers, ``from_instance`` (the instance's
        ``shift_start``, 0 if absent, and ``shift_end``), or ``None`` for no shift limits.
    multi_trip
        A vehicle that returns to the depot during the day reloads and its route goes on (it may
        leave again); a full vehicle may only go to the depot. ``false``: returning to the depot
        ends the route (recourse trips excepted). Not given: ``false``, except that vehicles the
        agent routes reload when requests arrive during the day (ADR 0015).
    reload_time
        Time a reload at the depot takes: a number, or ``from_instance`` (the instance's global
        ``reload_time``). ``None``: reloading is instantaneous.
    end_route
        ``anytime``: a vehicle at the depot may end its day whenever it wants (with requests of the
        day: while another vehicle still works, or when nothing is left to do).
        ``while_others_work``: that rule, also without requests of the day, so the last vehicle
        serves every customer it can.
        ``when_nothing_reachable``: only when no customer is feasible for it.
    """

    sizing: Literal["fixed", "limited", "unlimited"] = "unlimited"
    types: tuple[VehicleTypeSpec, ...] = ()
    """Empty (or ``from_instance``) means the instance's types; dumped as ``from_instance``."""
    shift: tuple[float, float] | Literal["from_instance"] | None = None
    multi_trip: bool | None = None
    reload_time: NonNegativeOrRef | None = None
    end_route: Literal["anytime", "while_others_work", "when_nothing_reachable"] = "anytime"

    @field_validator("types", mode="before")
    @classmethod
    def _from_instance(cls, value: Any) -> Any:
        return () if value == "from_instance" else value

    @field_serializer("types")
    def _types_out(self, value: tuple[VehicleTypeSpec, ...]) -> Any:
        return "from_instance" if not value else [t.model_dump(mode="json") for t in value]

    @classmethod
    def __get_pydantic_json_schema__(
        cls, core_schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        schema = handler.resolve_ref_schema(handler(core_schema))
        types = schema["properties"]["types"]
        schema["properties"]["types"] = {
            "anyOf": [
                {k: v for k, v in types.items() if k != "default"},
                {"const": "from_instance"},
            ],
            "default": "from_instance",
            "description": "The instance's vehicle types (from_instance), or explicit types",
        }
        return schema

    @model_validator(mode="after")
    def _consistent(self) -> FleetSpec:
        if isinstance(self.shift, tuple) and not self.shift[0] < self.shift[1]:
            raise ValueError(f"`shift` must be (start, end) with start < end, got {self.shift}")
        names = [t.name for t in self.types]
        if len(set(names)) != len(names):
            raise ValueError(f"vehicle type names must be unique, got {names}")
        for t in self.types:
            if self.sizing == "unlimited" and t.count is not None:
                raise ValueError(
                    f"vehicle type {t.name!r}: `count` is not allowed with unlimited sizing"
                )
            if self.sizing != "unlimited" and t.count is None:
                raise ValueError(
                    f"vehicle type {t.name!r}: `count` is required with {self.sizing} sizing"
                )
        return self

    @property
    def from_instance(self) -> bool:
        """True when the vehicle types come from the instance."""
        return not self.types

    def explicit_types(self) -> tuple[VehicleTypeSpec, ...]:
        """The spec's own vehicle types (empty when they come from the instance)."""
        return self.types


# --------------------------------------------------------------------------- constraints


class CapacityParams(FrozenModel):
    """Vehicle capacity (single dimension)."""


class TimeWindowsParams(FrozenModel):
    """Customer time windows (values from the instance's ``tw_open`` and ``tw_close``).

    Attributes
    ----------
    mode
        ``hard``: windows are masked. ``soft``: lateness is allowed and reported as the
        ``lateness`` cost component (priced by ``objective.lateness``). ``soft: true`` is accepted
        for ``mode: soft``.
    waiting
        Whether a vehicle arriving early may wait for the window to open.
    early
        Soft windows only. ``wait``: service starts when the window opens (with ``waiting:
        allowed``). ``serve``: service starts on arrival, and the time before the window opens is
        charged as ``earliness`` (Taş et al. 2012: no waiting, early and late service penalized).
    depot
        ``enforce``: routes end before the depot's window closes (hard windows). ``ignore``: the
        depot has no time window, routes may end at any time (Errico et al. 2018). Customer
        windows apply either way.
    breaks
        ``none``: no breaks. ``from_instance``: the instance's ``service_breaks`` (a list of
        ``[start, end)`` intervals, such as a lunch hour): no service starts during a break; a
        vehicle that would start one waits until the break ends (with ``waiting: allowed``).
    """

    mode: Literal["hard", "soft"] = "hard"
    waiting: Literal["allowed", "forbidden"] = "allowed"
    early: Literal["wait", "serve"] = "wait"
    depot: Literal["enforce", "ignore"] = "enforce"
    breaks: Literal["none", "from_instance"] = "none"

    @model_validator(mode="after")
    def _early(self) -> TimeWindowsParams:
        if self.early == "serve" and self.mode != "soft":
            raise ValueError("`early: serve` needs soft windows (`mode: soft`)")
        return self

    @model_validator(mode="before")
    @classmethod
    def _legacy_soft(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and "soft" in data:
            if "mode" in data:
                raise ValueError("give `mode`, not both `mode` and `soft`")
            rest = {k: v for k, v in data.items() if k != "soft"}
            return {**rest, "mode": "soft" if data["soft"] else "hard"}
        return data


class RouteDurationParams(FrozenModel):
    """Maximum route duration.

    Attributes
    ----------
    mode
        ``hard``: customers that would make the route too long are masked. ``soft``: the excess is
        reported as the ``overtime`` cost component when the route ends.
    max
        The limit: ``from_instance`` (the default, the instance's ``max_route_duration``), a number,
        or ``depot_due_time`` (the closing time of the depot's time window).
    """

    mode: Literal["hard", "soft"] = "hard"
    max: PositiveOrRef | Literal["depot_due_time"] = Field(default_factory=InstanceRef)


class OutsourcingParams(FrozenModel):
    """Outsourcing of requests to a third party at a cost (semantics finalized at Gate 2).

    Attributes
    ----------
    cost
        `per_customer` or `per_request`; recorded for VRP-SDO (out of scope), it does not change the
        charge in this version.
    value
        Cost of outsourcing one request: a number, or per node from the instance (bare
        `from_instance` reads `outsourcing_costs`).
    """

    cost: Literal["per_customer", "per_request"]
    value: NonNegativeOrRef


for _name, _model, _description in (
    ("capacity", CapacityParams, "Vehicle capacity"),
    ("time_windows", TimeWindowsParams, "Hard or soft time windows"),
    ("route_duration", RouteDurationParams, "Maximum route duration"),
    ("outsourcing", OutsourcingParams, "Outsourcing at a cost"),
):
    CONSTRAINTS.register(_name, PluginEntry(_model, description=_description))
CONSTRAINTS.register(
    "energy",
    PluginEntry(ReservedParams, reserved=True, description="Battery and energy (EV module)"),
)


def _validate_keyed_plugins(registry: Any, data: Any, title: str) -> dict[str, FrozenModel]:
    """Validate a map ``{plugin_name: params}`` against ``registry``, keeping error locations."""
    if not isinstance(data, Mapping):
        raise ValueError(f"expected a mapping of {registry.kind} names to parameters")
    out: dict[str, FrozenModel] = {}
    errors: list[ValidationError] = []
    for key, params in data.items():
        if isinstance(params, FrozenModel):
            out[key] = params
            continue
        try:
            out[key] = validate_plugin_params(
                registry, key, params if params is not None else {}, title=title, loc=(key,)
            )
        except ValidationError as exc:
            errors.append(exc)
    if errors:
        details = [d for e in errors for d in reraise_nested(e, title).errors()]
        raise ValidationError.from_exception_data(title, details)  # pyright: ignore[reportArgumentType]
    return out


class ConstraintsSpec(FrozenModel):
    """Constraints keyed by name: ``{capacity: {}, time_windows: {soft: false}}``."""

    items: FrozenMap[str, FrozenModel] = Field(default_factory=dict)

    @model_validator(mode="wrap")
    @classmethod
    def _keyed(cls, data: Any, handler: Callable[[Any], Any]) -> Any:
        if isinstance(data, ConstraintsSpec):
            return data
        if data is None:
            data = {}
        return handler({"items": _validate_keyed_plugins(CONSTRAINTS, data, cls.__name__)})

    @model_serializer(mode="plain")
    def _out(self) -> dict[str, Any]:
        return {k: v.model_dump(mode="json") for k, v in self.items.items()}

    def __contains__(self, name: object) -> bool:
        return name in self.items

    def __getitem__(self, name: str) -> FrozenModel:
        return self.items[name]

    def names(self) -> tuple[str, ...]:
        """Names of the configured constraints, in config order."""
        return tuple(self.items)

    @classmethod
    def __get_pydantic_json_schema__(
        cls, core_schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        properties: dict[str, JsonSchemaValue] = {}
        for name, entry in CONSTRAINTS.items():
            schema = handler.resolve_ref_schema(handler(entry.params.__pydantic_core_schema__))
            properties[name] = {**schema, "description": entry.description}
        return {"type": "object", "properties": properties, "additionalProperties": False}


# --------------------------------------------------------------------------- dynamics


class PoissonArrivalParams(FrozenModel):
    """Homogeneous Poisson arrivals with ``rate`` requests per time unit.

    Attributes
    ----------
    rate
        Expected requests per time unit, positive.
    """

    rate: PositiveFloat


class RateProfile(FrozenModel):
    """Piecewise-constant rate: ``rates[i]`` applies on ``[breaks[i], breaks[i+1])``."""

    breaks: tuple[float, ...] = Field(min_length=2)
    rates: tuple[NonNegativeFloat, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _shape(self) -> RateProfile:
        if len(self.breaks) != len(self.rates) + 1:
            raise ValueError(
                "`breaks` needs one more entry than `rates` "
                f"({len(self.breaks)} vs {len(self.rates)})"
            )
        if any(b >= c for b, c in zip(self.breaks, self.breaks[1:], strict=False)):
            raise ValueError("`breaks` must be strictly increasing")
        return self


class NHPPArrivalParams(FrozenModel):
    """Nonhomogeneous Poisson arrivals with a piecewise-constant rate profile.

    Attributes
    ----------
    profile
        Piecewise-constant rate: `breaks` (strictly increasing times, one more than `rates`) and
        `rates` (requests per time unit on `[breaks[i], breaks[i+1])`, non-negative). No request
        arrives outside the profile.
    """

    profile: RateProfile


ARRIVAL_PROCESSES.register(
    "poisson", PluginEntry(PoissonArrivalParams, description="Homogeneous Poisson process")
)
ARRIVAL_PROCESSES.register(
    "nhpp", PluginEntry(NHPPArrivalParams, description="Nonhomogeneous Poisson process")
)


class BatchArrivalParams(FrozenModel):
    """Requests arriving in batches at fixed times (ADR 0030).

    Attributes
    ----------
    period
        Time between batches, positive. Batches arrive at ``offset + k * period`` (k = 0, 1, ...)
        inside the arrival window, so the schedule does not depend on when sampling starts.
    per_period
        Requests in each batch, a positive integer.
    offset
        Time of the first batch on the grid (default 0).
    """

    period: PositiveFloat
    per_period: PositiveInt
    offset: float = 0.0


class PerCustomerArrivalParams(FrozenModel):
    """Each customer calls with its own probability, in its own part of the day (ADR 0041).

    A table with one entry per possible call in each column: customer ``node`` calls with
    ``probability``, at a time uniform on ``[start, end]``, independently of the other entries. A
    customer may have several entries (for example one per period of the day), so it may call
    never, once or several times. ``start`` equal to ``end`` is a call at that time; at the start
    of the day it is known from the beginning. The request copies the customer's record: node,
    demand, service time and time window. Usually given by the instance
    (``distributions.arrivals``).

    Attributes
    ----------
    node
        The customer of each possible call (an instance node).
    start
        Earliest time of the call.
    end
        Latest time of the call, at least ``start``. Entries of one customer may not overlap.
    probability
        Probability that the call is made, in [0, 1].
    """

    node: tuple[PositiveInt, ...] = Field(min_length=1)
    start: tuple[float, ...]
    end: tuple[float, ...]
    probability: tuple[Annotated[float, Field(ge=0, le=1)], ...]

    @model_validator(mode="after")
    def _table(self) -> PerCustomerArrivalParams:
        if not len(self.node) == len(self.start) == len(self.end) == len(self.probability):
            raise ValueError("`node`, `start`, `end` and `probability` need equal lengths")
        calls = sorted(zip(self.node, self.start, self.end, strict=True))
        if any(a > b for _, a, b in calls):
            raise ValueError("`start` must not be after `end`")
        for (n, a, b), (m, c, d) in itertools.pairwise(calls):
            if n == m and (c < b or (a, b) == (c, d)):
                raise ValueError(f"the calls of customer {n} overlap: [{a}, {b}] and [{c}, {d}]")
        return self


ARRIVAL_PROCESSES.register(
    "per_customer",
    PluginEntry(
        PerCustomerArrivalParams,
        description="Each customer calls with its own probability in its own period",
    ),
)
ARRIVAL_PROCESSES.register(
    "batch",
    PluginEntry(BatchArrivalParams, description="A fixed number of requests every `period`"),
)
ARRIVAL_PROCESSES.register(
    "replay",
    PluginEntry(
        NoParams,
        description="The instance's table of requests (`distributions.requests`), replayed "
        "exactly: release times, sites and attributes; no randomness",
    ),
)


class ArrivalSpec(FlatPluginModel):
    """Request arrival process, flat in YAML: ``{process: poisson, rate: 0.3}``."""

    discriminator: ClassVar[str] = "process"
    registry = ARRIVAL_PROCESSES


class AttributesSamplerParams(FrozenModel):
    """Each attribute of a request drawn from its own distribution (``sample: attributes``).

    Attributes
    ----------
    location
        Where a request is: a point (`kde`, `uniform` on a square, `normal_mixture`; Euclidean
        networks) or an instance node (`nodes`; any network).
    demand
        Its demand: a scalar distribution (0 when not given).
    time_window_width
        Its window opens at release and closes this long after (capped at the depot's closing time);
        none: it closes with the depot. Used with the `time_windows` constraint.
    service_time
        Its service time: a scalar distribution (0 when not given).
    """

    location: DistSpec | None = None
    demand: DistSpec | None = None
    time_window_width: DistSpec | None = None
    service_time: DistSpec | None = None


class WindowWidth(FrozenModel):
    """A window that opens at release and stays open ``width`` (``{width: <dist>}``).

    Attributes
    ----------
    width
        The window's width: a scalar distribution.
    """

    width: DistSpec


class RowsSamplerParams(FrozenModel):
    """Requests drawn from the customer records of the instance (ADR 0030).

    Attributes
    ----------
    fields
        ``together``: a request copies one customer, drawn equally likely: its node (the request's
        site), demand, service time and time window. ``independent``: each of the four comes from
        a customer drawn on its own (the EURO-NeurIPS 2022 environment).
    infeasible
        What happens to a request no vehicle could serve, leaving the depot at release: service
        cannot start within its window, the vehicle cannot be back before the depot closes (or the
        shift ends), or its demand exceeds every vehicle's capacity. ``keep``: it arrives anyway.
        ``redraw``: it is drawn again (`InstanceError` after 1,000 draws in a row), so the number
        of requests does not change. ``drop``: it never arrives (and does not count for
        ``max_requests``), so fewer requests arrive than the arrival process gives.
    time_window
        ``from_row``: a customer's own window (absolute times). ``{width: <dist>}``: the window
        opens at release and stays open a drawn width (capped at the depot's closing time).
    """

    fields: Literal["together", "independent"] = "together"
    infeasible: Literal["keep", "redraw", "drop"] = "keep"
    time_window: Literal["from_row"] | WindowWidth = "from_row"

    @model_validator(mode="before")
    @classmethod
    def _renamed(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and "filter" in data:
            raise ValueError("`filter` is now `infeasible: keep | redraw | drop` (ADR 0030)")
        return data


REQUEST_SAMPLERS.register(
    "attributes",
    PluginEntry(
        AttributesSamplerParams,
        description="Each attribute from its own distribution (location, demand, window width, "
        "service time)",
    ),
)
REQUEST_SAMPLERS.register(
    "rows",
    PluginEntry(RowsSamplerParams, description="Whole customer records of the instance"),
)


class RequestClassSpec(FlatPluginModel):
    """How the attributes of a request arriving during the day are drawn (ADR 0030).

    ``sample`` names the request sampler: ``attributes`` (the default: one distribution per
    attribute), ``rows`` (whole customer records) or one registered with
    `fleetgym.register_request_sampler`; the other keys are its parameters.

    YAML forms::

        request_class:
          location: {dist: kde, data: from_instance}
          demand: {dist: poisson, mean: 5}
        request_class: {sample: rows, infeasible: redraw, time_window: from_row}
    """

    discriminator: ClassVar[str] = "sample"
    registry = REQUEST_SAMPLERS

    @classmethod
    def _preprocess(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and "sample" not in data and "name" not in data:
            return {"sample": "attributes", **data}
        return data

    def attribute(self, name: str) -> DistSpec | None:
        """The distribution of attribute ``name`` with ``sample: attributes`` (else None)."""
        return getattr(self.params, name, None) if self.name == "attributes" else None


class DynamicsSpec(FrozenModel):
    """Requests arriving during the day.

    The model declares that requests arrive and how they are handled; the numbers may come from
    each instance (ADR 0023): the instance's ``distributions`` block gives ``arrivals`` (the
    process, written like the spec's), ``request.location``, ``request.demand``,
    ``request.time_window_width``, ``request.service_time`` and ``cancellation``, and its global
    ``cutoff`` field the cutoff. What the spec gives is used first.

    Attributes
    ----------
    arrivals
        The arrival process, ``{process: poisson, rate: ...}`` or ``{process: nhpp, profile:
        ...}`` (none: the instance's ``distributions.arrivals``).
    request_class
        How a request's attributes are drawn: ``sample`` names the request sampler (``attributes``,
        the default: one distribution per attribute, or the instance's
        ``distributions.request.*``; ``rows``: whole customer records), the other keys are its
        parameters.
    cutoff
        Time after which no requests arrive. Left out: the instance's ``cutoff``, if it has one.
    max_requests
        Upper bound on the number of requests released during the day (the customers known at
        the start do not count); observations are padded to it. It does not cut the arrival
        process: a day with more arrivals is handled by ``overflow``.
    cancellations
        A 0/1 distribution (for example ``{dist: bernoulli, p: 0.1}``): whether a request cancels;
        it cancels at a time uniform between its release and its deadline. None: no
        cancellations (or the instance's ``distributions.cancellation``).
    overflow
        What happens if a scenario has more requests than ``max_requests``: ``error`` raises,
        ``reject`` rejects the extra requests automatically (logged and charged as rejected).
    initial_requests
        ``instance``: the instance's customers are requests known at the start, decided like any
        other request. ``mandatory``: the same requests, but they must be served: they are
        accepted at the start, in node order, by the routing rule (an instance whose initial
        requests do not fit raises `InstanceError`); with interfaces that route
        themselves (``next_node``) it is the same as ``instance``. ``none``: only requests
        arriving during the day (the instance's customers serve as data, for example for the
        location distribution).
    initial_infeasible
        What happens when mandatory initial requests do not fit within the time limits. ``error``
        raises `InstanceError`. ``serve_all``: they are planned without the closing times, the
        route may end late, and no other request is accepted that day (Ulmer, Mattfeld and
        Koester 2017, Section 3.1); the log records an ``initial_overtime`` row. Only time limits
        are relaxed: requests that exceed the capacity still raise.
    """

    arrivals: ArrivalSpec | None = None
    request_class: RequestClassSpec = Field(
        default_factory=lambda: RequestClassSpec.model_validate({"sample": "attributes"})
    )
    cutoff: NonNegativeFloat | None = None
    cancellations: DistSpec | None = None
    max_requests: PositiveInt
    overflow: Literal["error", "reject"] = "error"
    initial_requests: Literal["instance", "mandatory", "none"] = "instance"
    initial_infeasible: Literal["error", "serve_all"] = "error"

    @field_validator("cutoff", mode="before")
    @classmethod
    def _cutoff(cls, value: Any) -> Any:
        if value == "from_instance":
            raise ValueError("leave `cutoff` out to use the instance's `cutoff`, or give a number")
        return value

    @model_validator(mode="after")
    def _initial(self) -> DynamicsSpec:
        if self.initial_infeasible != "error" and self.initial_requests != "mandatory":
            raise ValueError("`initial_infeasible` applies to `initial_requests: mandatory` only")
        return self


# --------------------------------------------------------------------------- decisions


class InterfaceParams(FrozenModel):
    """Marker for action interfaces (parameters are given in ``decisions``)."""


for _name, _description, _reserved in (
    ("next_node", "Next node for the vehicle that triggered the epoch", False),
    ("accept_reject", "Accept, reject or outsource each new request", False),
    ("assign", "Vehicle for each new request", False),
    ("vehicle_node", "Vehicle and next node jointly", True),
    ("plan", "Full set of routes", True),
    ("operator", "Local-search operator selection", True),
    ("wait_reposition", "Wait or reposition idle vehicles", True),
    ("charge", "Charging decisions (EV module)", True),
    ("ev_route", "Next node and target battery level of an EV (ev.shortest_path)", False),
):
    INTERFACES.register(
        _name, PluginEntry(InterfaceParams, reserved=_reserved, description=_description)
    )
ROUTING_RULES.register(
    "cheapest_insertion",
    PluginEntry(_NoParams, description="Insert at the cheapest feasible position"),
)

OBSERVATIONS.register(
    "padded_graph",
    PluginEntry(_NoParams, description="Padded node, vehicle and global feature arrays"),
)


class ObservationSpec(FlatPluginModel):
    """Observation builder, flat in YAML: ``{builder: padded_graph}``."""

    discriminator: ClassVar[str] = "builder"
    registry = OBSERVATIONS


#: Shorthand interfaces whose routing is done by a rule (``decisions.routing`` names it).
INTERFACES_NEEDING_ROUTING = frozenset({"accept_reject", "assign"})


class RoutingRuleRef(FlatPluginModel):
    """A routing rule, flat in YAML: ``{rule: cheapest_insertion, **params}``."""

    discriminator: ClassVar[str] = "rule"
    registry = ROUTING_RULES


class RequestRuleRef(FlatPluginModel):
    """A request rule, flat in YAML: ``{rule: <name>, **params}``."""

    discriminator: ClassVar[str] = "rule"
    registry = REQUEST_RULES


class PlanGeneratorRef(FlatPluginModel):
    """A plan generator, flat in YAML: ``{name: cheapest_insertions, **params}``."""

    discriminator: ClassVar[str] = "name"
    registry = PLAN_GENERATORS


PLAN_GENERATORS.register(
    "cheapest_insertions",
    PluginEntry(
        _NoParams,
        description="The K cheapest feasible insertions of the request into the current plans",
    ),
)


class RoutingDecisionRef(FlatPluginModel):
    """A routing decision of the user's own: its name, or ``{name: <name>, **params}``."""

    discriminator: ClassVar[str] = "name"
    registry = ROUTING_DECISIONS

    @classmethod
    def __get_pydantic_json_schema__(
        cls, core_schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        return {
            "type": ["string", "object"],
            "description": "A routing decision of your own, by the name it is registered under",
        }


class RequestDecisions(FrozenModel):
    """What happens to a released request (ADR 0028, 0036).

    Attributes
    ----------
    decide
        What is decided: ``accept_reject`` (accept, reject, or outsource with the ``outsourcing``
        constraint) or ``assign`` (the request's vehicle, or reject). Leaving ``requests`` out
        accepts every request.
    by
        Who decides: ``agent``, or a registered request rule ``{rule: <name>, **params}``.
    when
        When: ``on_release`` (as soon as the request is released), ``on_vehicle_arrival`` (at the
        next arrival of a vehicle at a node, the requests released since then one by one in
        release order, Ulmer et al.; while a vehicle waits with nothing planned, at once) or
        ``periodic`` (every ``period``; reserved: not built in this version).
    period
        Time between decisions; with ``when: periodic`` only.
    """

    decide: Literal["accept_reject", "assign"]
    by: Literal["agent"] | RequestRuleRef = "agent"
    when: Literal["on_release", "on_vehicle_arrival", "periodic"] = "on_release"
    period: PositiveFloat | None = None

    @model_validator(mode="after")
    def _consistent(self) -> RequestDecisions:
        if (self.when == "periodic") != (self.period is not None):
            raise ValueError("`requests.period` is required with `when: periodic` and only then")
        return self


#: What a routing decision decides (``decisions.routing.decide``), and its default ``when``.
ROUTING_DECIDE = {
    "next_node": "vehicle_free",
    "plan_choice": None,
    "dispatch": "periodic",
    "ev_route": "vehicle_free",
    "insertion": None,
}


class RoutingDecisions(FrozenModel):
    """How vehicles are routed (ADR 0028, 0036).

    Attributes
    ----------
    decide
        What is decided. With ``by: agent``: ``next_node`` (the next node of a vehicle),
        ``plan_choice`` (one of the candidate plans a generator proposes for a new request, ADR
        0029), ``dispatch`` (which pending requests leave now; ``builder`` routes them) or
        ``ev_route`` (the EV module's next station and target battery level), or a decision of
        your own by its registered name (a class that inherits from `fleetgym.NextNode`), for
        example the next customer "directly or through the depot"; it has the same settings as
        ``next_node``. With a rule:
        ``insertion`` (the rule inserts each accepted request into a vehicle's planned route).
        Default: ``next_node`` with the agent, ``insertion`` with a rule.
    by
        Who decides: ``agent``, or a registered routing rule ``{rule: cheapest_insertion,
        **params}``.
    when
        When the agent decides: ``vehicle_free`` (each time a vehicle is free to move; vehicles
        move at the same time; the default for ``next_node``), ``sequential`` (one vehicle builds
        its whole route, then the next starts; static problems, ``next_node``) or ``periodic``
        (every ``period``; ``dispatch``). Not given with a rule (it acts whenever needed) nor with
        ``plan_choice`` (the plan is chosen with the request decision, at ``requests.when``).
    period
        Time between decisions; with ``when: periodic`` only.
    candidates
        ``plan_choice`` only: K, the most candidate plans offered for a request.
    generator
        ``plan_choice`` only: the plan generator (default ``cheapest_insertions``).
    builder
        ``dispatch`` only: the routing rule that builds routes from the dispatched requests
        (default ``cheapest_insertion``).
    departure
        Planned routes (``insertion``, ``plan_choice``) only: when a vehicle leaves for the next
        stop of its plan. ``drive_first`` (the default): at once, waiting there for the window to
        open. ``wait_first``: it waits where it is and leaves just in time for the start of
        service, so the rest of its plan stays open to change for longer.
    wait
        ``next_node`` with requests of the day: what the wait action does. ``next_event`` (the
        default): the vehicle is asked again when something happens (a request arrives or cancels,
        another vehicle arrives or finishes a service). A number: it waits exactly that long, then
        decides again; to wait longer, it waits again. ``from_instance``: the instance's ``wait``.
        Limits on waiting are custom constraints (``Constraint.allow_wait``). Without requests of
        the day a vehicle waits only if a length is given and ``recourse.capacity_failure`` leaves
        remainders open: it may then wait while another vehicle is on its way to a customer, whose
        remainder it could take.
    wait_at
        Where a vehicle may wait: ``anywhere`` (the default) or ``depot``.
    """

    decide: (
        Literal["next_node", "plan_choice", "dispatch", "ev_route", "insertion"]
        | RoutingDecisionRef
    ) = "next_node"
    by: Literal["agent"] | RoutingRuleRef = "agent"
    when: Literal["vehicle_free", "sequential", "periodic"] | None = "vehicle_free"
    period: PositiveFloat | None = None
    candidates: PositiveInt | None = None
    generator: PlanGeneratorRef | None = None
    builder: RoutingRuleRef | None = None
    departure: Literal["drive_first", "wait_first"] | None = None
    wait: Literal["next_event"] | PositiveOrRef | None = None
    wait_at: Literal["anywhere", "depot"] | None = None

    @model_validator(mode="before")
    @classmethod
    def _defaults(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        out = dict(data)
        if "action" in out:
            raise ValueError("`routing.action` is now `routing.decide` (ADR 0036)")
        if "decide" not in out:
            out["decide"] = "next_node" if out.get("by", "agent") == "agent" else "insertion"
        decide = out["decide"]
        if not isinstance(decide, str) or decide not in ROUTING_DECIDE:
            decide = "next_node"  # a decision of the user's own has the settings of `next_node`
        if "when" not in out:
            out["when"] = ROUTING_DECIDE[decide]
        if decide == "plan_choice" and out.get("generator") is None:
            out["generator"] = {"name": "cheapest_insertions"}
        if decide in ("insertion", "plan_choice") and out.get("departure") is None:
            out["departure"] = "drive_first"
        waits = decide == "next_node" and out["when"] == "vehicle_free"
        if out.get("wait") in (None, "next_event"):  # the default follows the decision
            out["wait"] = "next_event" if waits else None
        if out.get("wait_at") in (None, "anywhere"):
            out["wait_at"] = "anywhere" if waits else None
        if decide == "dispatch" and out.get("builder") is None:
            out["builder"] = {"rule": "cheapest_insertion"}
        return out

    @field_validator("decide", mode="before")
    @classmethod
    def _own_decision(cls, value: Any) -> Any:
        if not isinstance(value, str) or value in ROUTING_DECIDE:
            return value
        own = ROUTING_DECISIONS.names()
        if value not in own:
            raise ValueError(
                f"unknown routing decision {value!r}; built in: {', '.join(ROUTING_DECIDE)}; "
                f"registered: {', '.join(own) or 'none'}. Your own must be registered first: "
                "import the module that does it (command line: `--plugins FILE`)"
            )
        return {"name": value}

    @model_validator(mode="after")
    def _consistent(self) -> RoutingDecisions:
        decide, when = "next_node" if self.custom is not None else self.decide, self.when
        assert isinstance(decide, str)
        if self.by == "agent" and decide == "insertion":
            raise ValueError("`routing.decide: insertion` is done by a rule: `by: {rule: <name>}`")
        if self.by != "agent" and decide != "insertion":
            raise ValueError(
                f"`routing.decide: {decide}` is an agent decision (`by: agent`); a rule decides "
                "`insertion`"
            )
        allowed = {
            "next_node": ("vehicle_free", "sequential"),
            "plan_choice": (None,),
            "dispatch": ("periodic",),
            "ev_route": ("vehicle_free",),
            "insertion": (None,),
        }[decide]
        if when not in allowed:
            if allowed == (None,):
                raise ValueError(
                    f"`routing.decide: {decide}` takes no `when` ("
                    + (
                        "the plan is chosen with the request, at `requests.when`)"
                        if decide == "plan_choice"
                        else "a rule acts whenever needed)"
                    )
                )
            raise ValueError(
                f"`routing.decide: {decide}` needs `when: "
                + " | ".join(str(a) for a in allowed)
                + "`"
            )
        if (when == "periodic") != (self.period is not None):
            raise ValueError("`routing.period` is required with `when: periodic` and only then")
        choice = decide == "plan_choice"
        if choice and self.candidates is None:
            raise ValueError("`routing.decide: plan_choice` needs `candidates` (K)")
        if not choice and (self.candidates is not None or self.generator is not None):
            raise ValueError("`candidates` and `generator` apply to `decide: plan_choice` only")
        if decide not in ("insertion", "plan_choice") and self.departure is not None:
            raise ValueError("`departure` applies to `decide: insertion | plan_choice` only")
        waits = (self.wait, self.wait_at) != (None, None)
        if waits and (decide, when) != ("next_node", "vehicle_free"):
            raise ValueError(
                "`wait` and `wait_at` apply to `decide: next_node` with `when: vehicle_free` only "
                "(the agent routes the vehicles)"
            )
        if decide != "dispatch" and self.builder is not None:
            raise ValueError("`builder` applies to `decide: dispatch` only")
        return self

    @property
    def custom(self) -> RoutingDecisionRef | None:
        """The user's own routing decision, if ``decide`` names one."""
        return self.decide if isinstance(self.decide, RoutingDecisionRef) else None

    @property
    def action(self) -> str | None:
        """The agent's routing action, or None when a rule routes.

        A decision of the user's own is a variant of ``next_node``.
        """
        if isinstance(self.decide, RoutingDecisionRef):
            return "next_node"
        return None if self.decide == "insertion" else self.decide

    @property
    def rule(self) -> RoutingRuleRef | None:
        """The routing rule, if a rule routes."""
        return None if self.by == "agent" else self.by


#: Reserved routing actions (implemented in later milestones).
RESERVED_ROUTING_ACTIONS: frozenset[str] = frozenset()


class LayerRuleRef(FlatPluginModel):
    """A layer rule, flat in YAML: ``{rule: <name>, **params}``."""

    discriminator: ClassVar[str] = "rule"
    registry = LAYER_RULES


class LayerParams(FrozenModel):
    """Parameters every decision layer has (ADR 0043); a layer's own parameters subclass it.

    Attributes
    ----------
    by
        Who decides: ``agent``, or a registered layer rule ``{rule: <name>, **params}`` (the agent
        then sees routing decisions only).
    when
        ``vehicle_free``: just before each routing decision of a vehicle (the only value).
    """

    by: Literal["agent"] | LayerRuleRef = "agent"
    when: Literal["vehicle_free"] = "vehicle_free"


class LayersSpec(FrozenModel):
    """Decision layers keyed by name, in the order they decide: ``{loading: {by: agent}}``."""

    items: FrozenMap[str, FrozenModel] = Field(default_factory=dict)

    @model_validator(mode="wrap")
    @classmethod
    def _keyed(cls, data: Any, handler: Callable[[Any], Any]) -> Any:
        if isinstance(data, LayersSpec):
            return data
        return handler(
            {"items": _validate_keyed_plugins(DECISION_LAYERS, data or {}, cls.__name__)}
        )

    @model_serializer(mode="plain")
    def _out(self) -> dict[str, Any]:
        return {k: v.model_dump(mode="json") for k, v in self.items.items()}

    def names(self) -> tuple[str, ...]:
        """Names of the layers, in config order."""
        return tuple(self.items)

    @classmethod
    def __get_pydantic_json_schema__(
        cls, core_schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        # Every layer is a plugin: the schema knows only what all of them share.
        when = {"enum": ["vehicle_free"], "default": "vehicle_free"}
        return {
            "type": "object",
            "description": "Your own decision layers, by the name they are registered under",
            "additionalProperties": {"type": "object", "properties": {"when": when, "by": {}}},
        }


class DecisionsSpec(FrozenModel):
    """Who decides what, and when (ADR 0028, 0036).

    Each decision says what is decided (``decide``), who decides (``by``: ``agent`` or a rule)
    and when (``when``)::

        decisions:
          requests: {decide: accept_reject, by: agent, when: on_release}
          routing: {decide: insertion, by: {rule: cheapest_insertion}}

    A decision epoch is any moment a decision of the agent falls due; its kind (``requests``,
    ``routing`` or ``recourse``, for ``recourse: {remainder: ask}``) is in the observation.

    Attributes
    ----------
    requests
        Decisions on released requests; absent: every released request is accepted (the routing
        decides whether it is served).
    routing
        Who routes the vehicles, what the agent decides and when (default: the agent picks the
        next node of each vehicle when it is free).
    layers
        Your own decisions tied to the routing (``next_node``), for example which parcels a vehicle
        loads before it leaves. Each is a registered `fleetgym.DecisionLayer`, with who decides
        (``by``) and when (``when``).
    commitment
        What a decision fixes: ``next_stop`` (the next destination; planned routes may move
        requests between vehicles), ``vehicle`` (a request stays with the vehicle it was accepted
        for: required by ``decide: assign`` with agent routing, optional with planned routing),
        ``route`` (a dispatched route is fixed in full: ``dispatch``); ``diversion`` (the EV
        module's en-route changes).
    observation
        Observation builder (``padded_graph`` by default; custom builders: ADR 0032).
    """

    requests: RequestDecisions | None = None
    routing: RoutingDecisions = Field(default_factory=RoutingDecisions)
    layers: LayersSpec = Field(default_factory=LayersSpec)
    commitment: Literal["next_stop", "vehicle", "route", "diversion"] = "next_stop"
    observation: ObservationSpec = Field(
        default_factory=lambda: ObservationSpec.model_validate({"builder": "padded_graph"})
    )

    @model_validator(mode="before")
    @classmethod
    def _removed_keys(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        moved = {
            "interface": "write `requests` and `routing` with `decide`, `by` and `when`",
            "request_epochs": "use `requests.when`",
            "epochs": "use `routing.when` (`vehicle_free`, `sequential` or `periodic`)",
            "period": "use `routing.period`",
        }
        for key, hint in moved.items():
            if key in data:
                raise ValueError(f"`decisions.{key}` was removed (ADR 0036): {hint}")
        if isinstance(data.get("routing"), str):
            raise ValueError(
                "`routing: <rule>` was removed (ADR 0036): use "
                "`routing: {decide: insertion, by: {rule: <rule>}}`"
            )
        return data

    @model_validator(mode="after")
    def _consistent(self) -> DecisionsSpec:
        requests, routing = self.requests, self.routing
        if routing.by != "agent" and (requests is None or requests.by != "agent"):
            raise ValueError(
                "no decision is taken by the agent: give `requests` or `routing` to the agent"
            )
        if routing.custom is not None and (self.layers.items or requests is not None):
            raise ValueError(
                f"`routing.decide: {routing.custom.name}` (a decision of your own) cannot be "
                "combined with `requests` or `layers` yet"
            )
        if self.layers.items and routing.decide != "next_node":
            raise ValueError("`layers` need `routing: {decide: next_node, by: agent}`")
        if routing.decide == "ev_route" and requests is not None:
            raise ValueError("the EV module (`routing.decide: ev_route`) has no request decisions")
        if routing.decide == "plan_choice" and (
            requests is None or requests.by != "agent" or requests.decide != "accept_reject"
        ):
            raise ValueError(
                "`routing.decide: plan_choice` needs `requests: {decide: accept_reject, by: agent}`"
                " (a candidate plan accepts the request; action 0 keeps the plans and rejects it)"
            )
        if routing.decide == "dispatch":
            if requests is not None or self.commitment != "route":
                raise ValueError(
                    "`routing.decide: dispatch` needs no `requests` (every request is served) and "
                    "`commitment: route`"
                )
        elif self.commitment == "route":
            raise ValueError("`commitment: route` applies to `routing.decide: dispatch` only")
        if routing.decide == "next_node" and requests is not None and requests.by == "agent":
            # Assigning commits the vehicle; accepting commits nothing beyond the next stop.
            want = "vehicle" if requests.decide == "assign" else "next_stop"
            if self.commitment != want:
                raise ValueError(
                    f"`requests.decide: {requests.decide}` with agent routing needs "
                    f"`commitment: {want}`"
                )
        return self

    # Views of the composition used by the simulators (ADR 0028, M18a).

    @property
    def epochs(self) -> str:
        """The simulators' epoch mode: ``sequential``, ``periodic`` or ``on_event``."""
        when = self.routing.when
        return when if when in ("sequential", "periodic") else "on_event"

    @property
    def period(self) -> float | None:
        """Time between periodic routing decisions (``routing.period``)."""
        return self.routing.period

    @property
    def interface(self) -> str:
        """The name of this setting, after the action interface that implements it.

        ``next_node``, ``accept_reject``, ``assign``, ``ev_route``, ``plan_choice``, ``dispatch``,
        ``accept_reject+next_node`` and ``assign+next_node`` (the agent decides on requests and
        routes), or ``composed`` for compositions not built in this version. A label for code and
        messages, not a YAML key.
        """
        requests, routing = self.requests, self.routing
        if routing.action == "ev_route":
            return "ev_route"
        if routing.action in ("plan_choice", "dispatch"):
            return routing.action
        if routing.action == "next_node" and requests is not None and requests.by == "agent":
            return f"{requests.decide}+next_node"
        if routing.action == "next_node" and (
            requests is None or (requests.by != "agent" and requests.decide == "accept_reject")
        ):
            return "next_node"
        if requests is not None and requests.by == "agent" and routing.by != "agent":
            return requests.decide
        return "composed"

    @property
    def routing_rule(self) -> RoutingRuleRef | None:
        """The routing rule, when a rule routes."""
        return self.routing.rule

    @property
    def request_rule(self) -> RequestRuleRef | None:
        """The request rule, when a rule decides on requests."""
        if self.requests is None or self.requests.by == "agent":
            return None
        return self.requests.by

    @property
    def request_epochs(self) -> str:
        """When requests are decided (``on_release`` without request decisions)."""
        return "on_release" if self.requests is None else self.requests.when


# --------------------------------------------------------------------------- recourse


for _name, _description in (
    ("capacity_failure", "Demand revealed at a customer exceeds the remaining load"),
    (
        "time_window_failure",
        "A vehicle arrives after a hard time window closes (random times or forced trips): "
        "rules skip, serve_late, outsource, agent_decides",
    ),
):
    FAILURE_TYPES.register(_name, PluginEntry(_NoParams, description=_description))
for _name, _description in (("energy_failure", "Battery shortfall (EV module)"),):
    FAILURE_TYPES.register(_name, PluginEntry(_NoParams, reserved=True, description=_description))


class ReturnToDepotParams(FrozenModel):
    """Classical detour-to-depot recourse (docs/recourse.md).

    Attributes
    ----------
    partial_service
        ``True``: serve what fits, restock at the depot, come back and finish. ``False``: restock
        first, then come back and serve (demand above capacity still needs several trips).
    on_exact_depletion
        ``continue``: a vehicle emptied exactly by a customer continues, and fails at the next
        customer with positive demand. ``restock``: it restocks at the depot right away (when
        customers are still pending) and decides its next customer from there.
    """

    partial_service: bool = True
    on_exact_depletion: Literal["continue", "restock"] = "continue"


class _OutsourceCosts(FrozenModel):
    """Costs of outsourcing demand.

    Attributes
    ----------
    per_customer
        Fixed cost per outsourced customer (a number, or read from the instance).
    per_unit
        Cost per unit of demand outsourced (a number, or read from the instance).
    """

    per_customer: NonNegativeOrRef = 0.0
    per_unit: NonNegativeOrRef = 0.0

    def _require_costs(self) -> None:
        if not {"per_customer", "per_unit"} & self.model_fields_set:
            raise ValueError(
                "outsourcing needs its cost: give `per_customer` and/or `per_unit` (provisional "
                "until the VRP-SDO model is fixed at Gate 2)"
            )


class OutsourceParams(_OutsourceCosts):
    """Outsource the demand that does not fit; the vehicle continues its route.

    The cost (component ``outsourcing``) is ``per_customer + per_unit * quantity`` for each
    outsourced customer.

    Attributes
    ----------
    partial_service
        ``True``: serve what fits and outsource the rest. ``False``: outsource the whole remaining
        demand of the failing customer.
    """

    partial_service: bool = True

    @model_validator(mode="after")
    def _costs(self) -> OutsourceParams:
        self._require_costs()
        return self


class AgentDecidesParams(_OutsourceCosts):
    """Hand each failure to the policy at a recourse decision epoch.

    Attributes
    ----------
    options
        What the policy may choose. Capacity failures: ``return_to_depot`` (restock and come back)
        and/or ``outsource`` (priced like the ``outsource`` rule). Time-window failures: ``skip``
        and one of ``serve_late`` and ``outsource`` (the depot action skips, the customer's action
        takes the other option).
    partial_service
        Serve what fits before the recourse epoch.
    """

    options: tuple[Literal["return_to_depot", "outsource", "skip", "serve_late"], ...] = Field(
        default=("return_to_depot", "outsource"), min_length=1
    )
    partial_service: bool = True

    @model_validator(mode="after")
    def _costs(self) -> AgentDecidesParams:
        if len(set(self.options)) != len(self.options):
            raise ValueError("`options` lists an option twice")
        if "outsource" in self.options:
            self._require_costs()
        return self


class SplitParams(FrozenModel):
    """Split delivery (Dastpak, Errico and Jabali): serve what fits, the rest stays open.

    The customer is pending again with the demand left, for any vehicle. Combine with
    ``fleet.multi_trip`` (reload at the depot and continue) and, for the paper's rule that a vehicle
    ends its day only when nothing is reachable, ``fleet.end_route: when_nothing_reachable``.
    """


class SkipParams(FrozenModel):
    """Time-window failure: the customer is left unserved (charged as ``unserved``).

    The vehicle is free at the customer and chooses its next move.
    """


class ServeLateParams(FrozenModel):
    """Time-window failure: the customer is served anyway, late.

    The lateness (service start minus the window's close) is charged as ``lateness``.
    """


for _name, _model, _description in (
    ("skip", SkipParams, "Time window missed: leave the customer unserved"),
    ("serve_late", ServeLateParams, "Time window missed: serve anyway, the lateness is charged"),
    ("return_to_depot", ReturnToDepotParams, "Restock at the depot and come back"),
    ("outsource", OutsourceParams, "Outsource the demand that does not fit"),
    ("agent_decides", AgentDecidesParams, "The policy chooses at a recourse decision epoch"),
    ("split", SplitParams, "Serve what fits; the rest stays open for any vehicle"),
):
    RECOURSE_RULES.register(_name, PluginEntry(_model, description=_description))


#: ``remainder`` values of the recourse grammar and the rules they stand for.
_REMAINDERS = {
    "come_back": "return_to_depot",
    "open": "split",
    "outsource": "outsource",
    "ask": "agent_decides",
}


def _translate_recourse(data: Mapping[str, Any]) -> dict[str, Any]:
    """``{serve, remainder, ...}`` to ``{rule, ...}`` (the stored, hashed form)."""
    out = {k: v for k, v in data.items() if k not in ("serve", "remainder")}
    remainder = data["remainder"]
    serve = data.get("serve", "what_fits")
    if serve not in ("what_fits", "none"):
        raise ValueError(f"`serve` must be what_fits or none, got {serve!r}")
    rule = _REMAINDERS.get(remainder, remainder)
    out["rule"] = rule
    if rule == "split":
        if serve != "what_fits":
            raise ValueError("`remainder: open` needs `serve: what_fits`")
    elif "serve" in data:
        out["partial_service"] = serve == "what_fits"
    return out


class RecourseRuleSpec(FlatPluginModel):
    """A recourse rule, in one of three forms.

    * ``{serve: what_fits | none, remainder: come_back | open | outsource | ask | <custom rule>,
      <params>}``: the documented form. ``serve`` is what the vehicle delivers before the rest is
      resolved; ``remainder`` is what happens to the rest: the vehicle restocks at the depot and
      comes back (``come_back``), the rest stays open for any vehicle (``open``), a third party
      takes it (``outsource``), or the policy chooses at a recourse epoch (``ask``).
    * ``{rule: <name>, <params>}`` or just ``<name>``: the registered rule directly (the stored
      form; the two forms of the same rule have the same hash).
    """

    discriminator: ClassVar[str] = "rule"
    registry = RECOURSE_RULES

    @classmethod
    def _preprocess(cls, data: Any) -> Any:
        if isinstance(data, str):
            return {"rule": data}
        if isinstance(data, Mapping) and "remainder" in data:
            if "rule" in data:
                raise ValueError("give either `rule` or `remainder`, not both")
            return _translate_recourse(data)
        return data

    @model_serializer(mode="wrap")
    def _flatten_out(self, handler: Callable[[Any], Any]) -> Any:
        params = self.params.model_dump(mode="json")
        return self.name if not params else {"rule": self.name, **params}


class RecourseSpec(FrozenModel):
    """Recourse rules keyed by failure type: ``{capacity_failure: return_to_depot}``."""

    rules: FrozenMap[str, RecourseRuleSpec] = Field(default_factory=dict)

    @model_validator(mode="wrap")
    @classmethod
    def _keyed(cls, data: Any, handler: Callable[[Any], Any]) -> Any:
        if isinstance(data, RecourseSpec):
            return data
        if data is None:
            data = {}
        if not isinstance(data, Mapping):
            raise ValueError("expected a mapping of failure types to recourse rules")
        unknown = [k for k in data if k not in FAILURE_TYPES]
        if unknown:
            raise ValueError(
                f"unknown failure type(s) {unknown}; known: {', '.join(FAILURE_TYPES.names())}"
            )
        return handler({"rules": data})

    @model_serializer(mode="plain")
    def _out(self) -> dict[str, Any]:
        return {k: v.model_dump(mode="json") for k, v in self.rules.items()}

    @classmethod
    def __get_pydantic_json_schema__(
        cls, core_schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        rule = {"anyOf": [{"enum": list(RECOURSE_RULES.names())}, {"type": "object"}]}
        return {
            "type": "object",
            "properties": dict.fromkeys(FAILURE_TYPES.names(), rule),
            "additionalProperties": False,
        }


# --------------------------------------------------------------------------- objective


for _name, _description in (
    ("distance", "Total travel distance"),
    ("time", "Total travel time"),
    ("vehicles", "Number of vehicles used"),
    ("lateness", "Total lateness under soft time windows"),
    ("earliness", "Total time served before windows open (soft windows, `early: serve`)"),
    ("waiting", "Total time vehicles wait at customers for a window to open"),
    ("idle", "Total time of wait actions (`decisions.routing.wait` with a fixed length)"),
    ("unserved", "Requests left unserved"),
    ("overtime", "Route time beyond a soft duration limit"),
    ("rejected", "Requests rejected"),
    ("outsourcing", "Outsourcing cost"),
    ("served_demand", "Demand delivered (a revenue: give it a negative weight)"),
    ("drive", "EV driving time (ev.shortest_path)"),
    ("wait", "EV waiting time at charging stations (ev.shortest_path)"),
    ("charge", "EV charging time (ev.shortest_path)"),
):
    COST_COMPONENTS.register(_name, PluginEntry(_NoParams, description=_description))

#: Components that count something gained; only these may have a negative weight.
REVENUE_COMPONENTS = frozenset({"served_demand"})
for _name, _description in (
    ("energy", "Energy cost (EV module)"),
    ("charging_time", "Time spent charging (EV module)"),
    ("emissions", "Emissions"),
    ("imbalance", "Workload imbalance"),
):
    COST_COMPONENTS.register(_name, PluginEntry(_NoParams, reserved=True, description=_description))


LEXICOGRAPHIC_BASE = 1e6
"""Weight ratio between consecutive levels of a lexicographic objective (ADR 0009)."""


class ObjectiveSpec(FrozenModel):
    """The objective: a weighted sum of cost components, or a lexicographic order.

    YAML forms::

        objective: {distance: 1.0, rejected: 50.0}
        objective: {lexicographic: [vehicles, distance]}

    Weights must be finite and non-negative, except for revenue components (``served_demand``),
    whose negative weight turns them into rewards: ``{served_demand: -1}`` maximizes the delivered
    demand, rewarded when it is delivered. Revenue components cannot be lexicographic levels.
    Exactly one form is used.
    """

    weights: FrozenMap[str, float] = Field(default_factory=dict)
    lexicographic: tuple[str, ...] | None = None

    @model_validator(mode="before")
    @classmethod
    def _flat_in(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and "weights" not in data:
            weights = {k: v for k, v in data.items() if k != "lexicographic"}
            out: dict[str, Any] = {"weights": weights}
            if "lexicographic" in data:
                out["lexicographic"] = data["lexicographic"]
            return out
        return data

    @model_validator(mode="after")
    def _consistent(self) -> ObjectiveSpec:
        if self.lexicographic is not None and self.weights:
            raise ValueError("use either weights or `lexicographic`, not both")
        if self.lexicographic is None and not self.weights:
            raise ValueError("the objective needs at least one weighted cost component")
        components = list(self.weights) + list(self.lexicographic or ())
        lex = self.lexicographic
        if lex is not None and len(set(lex)) != len(lex):
            raise ValueError("`lexicographic` components must be unique")
        unknown = [c for c in components if c not in COST_COMPONENTS]
        if unknown:
            raise ValueError(
                f"unknown cost component(s) {unknown}; known: {', '.join(COST_COMPONENTS.names())}"
            )
        if any(not math.isfinite(w) for w in self.weights.values()):
            raise ValueError("weights must be finite")
        negative = [c for c, w in self.weights.items() if w < 0 and c not in REVENUE_COMPONENTS]
        if negative:
            raise ValueError(
                f"weights must be non-negative (only {', '.join(sorted(REVENUE_COMPONENTS))} may "
                f"be negative); got negative weights for {negative}"
            )
        if lex is not None and REVENUE_COMPONENTS & set(lex):
            raise ValueError("revenue components cannot be lexicographic levels")
        return self

    @model_serializer(mode="plain")
    def _flat_out(self) -> dict[str, Any]:
        if self.lexicographic is not None:
            return {"lexicographic": list(self.lexicographic)}
        return dict(self.weights)

    def scalar_weights(self) -> dict[str, float]:
        """Weights of the scalar objective; lexicographic levels use powers of the base."""
        if self.lexicographic is not None:
            levels = self.lexicographic
            return {c: LEXICOGRAPHIC_BASE ** (len(levels) - 1 - k) for k, c in enumerate(levels)}
        return dict(self.weights)

    def components(self) -> tuple[str, ...]:
        """Cost components used by the objective, in config order."""
        return tuple(self.lexicographic) if self.lexicographic is not None else tuple(self.weights)

    @classmethod
    def __get_pydantic_json_schema__(
        cls, core_schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        names = list(COST_COMPONENTS.names())
        return {
            "type": "object",
            "properties": {
                **{
                    n: {"type": "number"}
                    if n in REVENUE_COMPONENTS
                    else {"type": "number", "minimum": 0}
                    for n in names
                },
                "lexicographic": {"type": "array", "items": {"enum": names}, "uniqueItems": True},
            },
            "additionalProperties": False,
        }


# --------------------------------------------------------------------------- agents


class AgentsSpec(FrozenModel):
    """Single- or multi-agent setup.

    Attributes
    ----------
    mode
        ``single``: one agent decides for every vehicle. ``multi``: one agent per vehicle
        (PettingZoo).
    api
        ``aec``: agents act one at a time. ``parallel``: every vehicle that needs a decision acts
        at once.
    reward
        ``global``: every agent receives the total reward. ``individual``: each agent receives its
        own costs. ``mixed``: ``reward_mix * global + (1 - reward_mix) * individual``.
    reward_mix
        Weight of the global reward, in [0, 1]; required with ``reward: mixed`` and only then.
    conflict
        Parallel API, two vehicles choosing the same customer at once: ``priority`` (the lowest
        vehicle index wins), ``distance`` (the nearest wins), ``lottery`` (a random winner) or
        ``reject`` (no decision of that step is applied; every agent is penalized).
    """

    mode: Literal["single", "multi"] = "single"
    api: Literal["aec", "parallel"] = "aec"
    reward: Literal["global", "individual", "mixed"] = "global"
    reward_mix: Annotated[float, Field(ge=0.0, le=1.0)] | None = None
    conflict: Literal["priority", "distance", "lottery", "reject"] = "priority"

    @model_validator(mode="after")
    def _mix(self) -> AgentsSpec:
        if (self.reward == "mixed") != (self.reward_mix is not None):
            raise ValueError("`reward_mix` is required with mixed rewards and only then")
        return self
