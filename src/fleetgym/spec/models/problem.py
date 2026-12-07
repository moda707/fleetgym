"""The `ProblemSpec`: one immutable description of a routing problem."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import yaml
from pydantic import Field, PrivateAttr, field_validator, model_validator

from fleetgym._hashing import content_hash, short_hash
from fleetgym.spec.models.base import FrozenJSON, FrozenMap, FrozenModel, SourceRef
from fleetgym.spec.models.distributions import AffineContextParams, Revelation, UncertainSpec
from fleetgym.spec.models.sections import (
    RESERVED_ROUTING_ACTIONS,
    AgentsSpec,
    ConstraintsSpec,
    DecisionsSpec,
    DynamicsSpec,
    FleetSpec,
    InstanceSourceSpec,
    Meta,
    NetworkSpec,
    ObjectiveSpec,
    RecourseSpec,
)
from fleetgym.spec.registries import (
    CONSTRAINTS,
    COST_COMPONENTS,
    FAILURE_TYPES,
    RECOURSE_RULES,
    UNCERTAINTY_SOURCES,
)

__all__ = ["ENV_ID_PATTERN", "ProblemSpec"]

#: Environment IDs: a name followed by ``-v<version>``, for example ``DVRP-v1``.
ENV_ID_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]*-v\d+$")


def _default_network() -> NetworkSpec:
    return NetworkSpec.model_validate({"type": "euclidean"})


#: The scope of each built-in source (a source of your own is ``global``).
NATURAL_SCOPES = {"demand": "node", "service_time": "node", "travel_time": "arc"}


def uncertainty_scope_hint(name: str) -> str:
    """Why a built-in source has its scope."""
    return {
        "demand": "one value per customer",
        "service_time": "one value per customer",
        "travel_time": "one value per arc",
    }.get(name, "")


def _references(dist: Any) -> list[tuple[str, str, Any]]:
    """``(parameter, kind, value)`` of every context reference of a distribution (and its noise).

    ``kind`` is ``source`` for a ``{source: <name>}`` parameter and ``context`` for
    ``affine_context``'s context.
    """
    if dist is None:
        return []
    out: list[tuple[str, str, Any]] = []
    for key, value in dist.params:
        if isinstance(value, SourceRef):
            out.append((key, "source", value.source))
        elif key == "context" and dist.name == "affine_context":
            out.append((key, "context", value))
        elif key == "noise" and value is not None:
            out += [(f"noise.{k}", kind, v) for k, kind, v in _references(value)]
    return out


def check_source_references(sources: Mapping[str, UncertainSpec]) -> None:
    """Check context references: they name global sources, fit their sizes, and form no cycle.

    Raises
    ------
    ValueError
        Naming the key path of the first problem.
    """
    context = {k: u for k, u in sources.items() if u.scope == "global"}
    graph: dict[str, list[str]] = {}
    for name, uncertain in sources.items():
        graph[name] = []
        dist = uncertain.dist
        for param, kind, target in _references(dist):
            path = f"uncertainty.{name}.{param}"
            if target not in context:
                raise ValueError(
                    f"{path}: {target!r} is not a global source; parameters may use sources with "
                    "`scope: global` (references between per-node sources are not built in this "
                    "version)"
                )
            size = context[target].size or 1
            if kind == "source" and size != 1:
                raise ValueError(
                    f"{path}: {target!r} has {size} values; a `{{source: ...}}` parameter takes "
                    "one value (use `affine_context` for a vector)"
                )
            if kind == "context":
                assert dist is not None
                params = dist.params
                assert isinstance(params, AffineContextParams)
                coef, n_terms = params.coef, params.n_terms(size)
                what = "values" if params.terms == "linear" else "products"
                if isinstance(coef, tuple):
                    rows: tuple[Any, ...] = coef if params.rows else (coef,)
                    wrong = [len(row) for row in rows if len(row) != n_terms]
                    if wrong:
                        raise ValueError(
                            f"uncertainty.{name}.coef: {wrong[0]} coefficients for {n_terms} "
                            f"{what} of {target!r}"
                        )
                elif n_terms != 1:
                    raise ValueError(
                        f"uncertainty.{name}.coef: {target!r} has {n_terms} {what}; give one "
                        f"coefficient per {what[:-1]}"
                    )
                lower = params.lower
                if name in NATURAL_SCOPES and lower is None:
                    raise ValueError(
                        f"uncertainty.{name}.lower: {name} cannot be negative; give `lower` "
                        "(for example 0)"
                    )
            graph[name].append(target)
    state: dict[str, int] = {}

    def visit(node: str, trail: list[str]) -> None:
        if state.get(node) == 1:
            cycle = [*trail[trail.index(node) :], node]
            raise ValueError(
                "context sources depend on each other in a cycle: "
                + " -> ".join(f"uncertainty.{n}" for n in cycle)
            )
        if state.get(node) == 2:
            return
        state[node] = 1
        for target in graph.get(node, []):
            visit(target, [*trail, node])
        state[node] = 2

    for node in graph:
        visit(node, [])


def sampling_order(sources: Mapping[str, UncertainSpec]) -> list[str]:
    """The global sources in an order where every source comes after those it uses."""
    context = {k: u for k, u in sources.items() if u.scope == "global"}
    order: list[str] = []

    def add(name: str) -> None:
        if name in order:
            return
        for _, _, target in _references(context[name].dist):
            add(target)
        order.append(name)

    for name in context:
        add(name)
    return order


class ProblemSpec(FrozenModel):
    """Immutable specification of a routing problem.

    Usually loaded from YAML with `fleetgym.spec.load_spec`. Every field is deeply immutable.
    The content hash covers every field except ``meta``, with defaults included.

    Attributes
    ----------
    id
        Environment ID, for example ``CVRP-v1``. Optional for ad-hoc specs.
    meta
        Documentation and replication data (not hashed).
    instance_source
        Where instances come from when none is passed to the environment.
    network
        How distances and travel times are computed (``{type: euclidean}`` by default).
    fleet
        The vehicles: types, sizing (``fixed``, ``limited``, ``unlimited``) and shift.
    constraints
        Constraints by name (capacity, time windows, route duration, outsourcing, your own).
    uncertainty
        Uncertain parameters by source (``demand``, ``service_time``, ``travel_time``): their
        distribution and when they are revealed. Absent: everything is known.
    dynamics
        Requests released during the day. Absent: every request is known at the start.
    decisions
        When decisions are taken, who takes which (the agent or a rule) and what they commit.
    recourse
        What happens on a failure (``capacity_failure``), by failure type.
    objective
        Weighted cost components, or a lexicographic order.
    agents
        Single agent, or one agent per vehicle.
    ev
        Reserved for the EV module (not in this version).
    """

    id: str | None = None
    meta: Meta = Field(default_factory=Meta)
    instance_source: InstanceSourceSpec | None = None
    network: NetworkSpec = Field(default_factory=_default_network)
    fleet: FleetSpec
    constraints: ConstraintsSpec = Field(default_factory=ConstraintsSpec)
    uncertainty: FrozenMap[str, UncertainSpec] = Field(default_factory=dict)
    dynamics: DynamicsSpec | None = None
    decisions: DecisionsSpec = Field(default_factory=DecisionsSpec)
    recourse: RecourseSpec = Field(default_factory=RecourseSpec)
    objective: ObjectiveSpec
    agents: AgentsSpec = Field(default_factory=AgentsSpec)
    ev: FrozenJSON = None

    _source: str | None = PrivateAttr(default=None)

    @field_validator("id")
    @classmethod
    def _id_format(cls, value: str | None) -> str | None:
        if value is not None and not ENV_ID_PATTERN.match(value):
            raise ValueError(
                f"environment IDs look like `Name-v0` (letters, digits, `_.-`), got {value!r}"
            )
        return value

    @field_validator("uncertainty")
    @classmethod
    def _known_sources(cls, value: Any) -> Any:
        unknown = [
            k for k, u in value.items() if k not in UNCERTAINTY_SOURCES and u.scope != "global"
        ]
        if unknown:
            raise ValueError(
                f"unknown uncertainty source(s) {unknown}; known: "
                f"{', '.join(UNCERTAINTY_SOURCES.names())}; a source of your own (a context such "
                "as the weather) needs `scope: global`"
            )
        for name, uncertain in value.items():
            natural = NATURAL_SCOPES.get(name)
            if natural is not None and uncertain.scope not in (None, natural):
                raise ValueError(
                    f"`uncertainty.{name}` has `scope: {natural}` ({uncertainty_scope_hint(name)})"
                )
        return value

    @property
    def local_uncertainty(self) -> dict[str, UncertainSpec]:
        """The uncertainty sources with one value per node or arc (not ``scope: global``)."""
        return {k: u for k, u in self.uncertainty.items() if u.scope != "global"}

    @property
    def context_sources(self) -> dict[str, UncertainSpec]:
        """The global uncertainty sources (``scope: global``), in declaration order."""
        return {k: u for k, u in self.uncertainty.items() if u.scope == "global"}

    @model_validator(mode="after")
    def _recourse_rules_fit_their_failures(self) -> ProblemSpec:
        allowed = {
            "time_window_failure": {"skip", "serve_late", "outsource", "agent_decides"},
            "capacity_failure": None,  # any rule but the time-window ones
        }
        for failure, rule in self.recourse.rules.items():
            names = allowed.get(failure)
            if failure == "capacity_failure" and rule.name in ("skip", "serve_late"):
                raise ValueError(
                    f"recourse.capacity_failure: {rule.name!r} is a time-window rule; use "
                    "return_to_depot, outsource, split or agent_decides"
                )
            if names is not None and rule.name not in names:
                raise ValueError(
                    f"recourse.{failure}: use skip, serve_late, outsource or agent_decides, not "
                    f"{rule.name!r}"
                )
            options = getattr(rule.params, "options", None)
            if failure == "time_window_failure" and options is not None:
                bad = set(options) - {"skip", "serve_late", "outsource"}
                taking = set(options) & {"serve_late", "outsource"}
                if bad or len(taking) > 1 or "options" not in rule.params.model_fields_set:
                    raise ValueError(
                        f"recourse.{failure}.options: give `skip` and at most one of "
                        "`serve_late` and `outsource` (the depot action skips, the customer's "
                        "action takes the other)"
                    )
            if failure == "capacity_failure" and set(options or ()) & {"skip", "serve_late"}:
                raise ValueError(
                    f"recourse.{failure}.options: `skip` and `serve_late` are time-window options"
                )
        return self

    @model_validator(mode="after")
    def _source_references(self) -> ProblemSpec:
        check_source_references(self.uncertainty)
        return self

    @property
    def is_ev_shortest_path(self) -> bool:
        """True for the EV shortest path with occupancy indicators (``ev.shortest_path``)."""
        from collections.abc import Mapping

        return isinstance(self.ev, Mapping) and set(self.ev) == {"shortest_path"}

    @model_validator(mode="after")
    def _ev_section(self) -> ProblemSpec:
        if self.is_ev_shortest_path:
            from fleetgym.spec.models.ev import ev_shortest_path

            try:
                ev_shortest_path(self.ev)
            except ValueError as error:
                raise ValueError(f"ev.shortest_path: {error}") from None
            if self.decisions.interface != "ev_route":
                raise ValueError("`ev.shortest_path` needs `decisions.routing.decide: ev_route`")
        elif self.decisions.interface == "ev_route":
            raise ValueError("`routing.decide: ev_route` needs the `ev.shortest_path` section")
        return self

    @model_validator(mode="after")
    def _cross_section_rules(self) -> ProblemSpec:
        if self.decisions.epochs == "sequential" and self.dynamics is not None:
            raise ValueError("`routing.when: sequential` is only allowed without `dynamics`")
        fixed_wait = self.decisions.routing.wait not in (None, "next_event")
        failure = self.recourse.rules.get("capacity_failure")
        opens = failure is not None and failure.name == "split"
        if fixed_wait and self.dynamics is None and not opens:
            raise ValueError(
                "`routing.wait` needs something to wait for: requests of the day (`dynamics`), or "
                "remainders that other vehicles leave open (`capacity_failure: {serve: what_fits, "
                "remainder: open}`)"
            )
        if "idle" in self.objective.components() and not fixed_wait:
            raise ValueError("the `idle` cost needs a wait of a fixed length (`routing.wait: 1`)")
        reserved = self.reserved_features()
        if reserved and self.meta.status != "planned":
            raise ValueError(
                "uses features not implemented in this version: "
                f"{', '.join(reserved)}; set `meta.status: planned`"
            )
        return self

    # ----------------------------------------------------------------------- queries

    @property
    def offers_wait(self) -> bool:
        """Whether agent-routed vehicles have a wait action."""
        if self.decisions.routing.action != "next_node":
            return False
        return self.dynamics is not None or self.decisions.routing.wait not in (None, "next_event")

    def reserved_features(self) -> tuple[str, ...]:
        """Dotted paths of every reserved (not yet implemented) feature this spec uses."""
        found: list[str] = []
        if self.ev is not None and not self.is_ev_shortest_path:
            found.append("ev")
        if self.network.reserved:
            found.append("network")
        if getattr(self.network.params, "time_model", None) is not None:
            found.append("network.time_model")
        found += [
            f"constraints.{n}" for n in self.constraints.names() if CONSTRAINTS.get(n).reserved
        ]
        found += [
            f"uncertainty.{n}"
            for n in self.local_uncertainty
            if UNCERTAINTY_SOURCES.get(n).reserved
        ]
        found += [
            f"uncertainty.{n}.revealed"
            for n, u in self.context_sources.items()
            if u.revealed != Revelation.A_PRIORI
        ]
        found += [
            f"recourse.{n}"
            for n, rule in self.recourse.rules.items()
            if FAILURE_TYPES.get(n).reserved or RECOURSE_RULES.get(rule.name).reserved
        ]
        decisions = self.decisions
        if decisions.routing.decide in RESERVED_ROUTING_ACTIONS:
            found.append("decisions.routing.decide")
        elif decisions.interface == "composed":
            found.append("decisions")  # compositions not built in this version
        if decisions.requests is not None and decisions.requests.when == "periodic":
            found.append("decisions.requests.when")
        vehicle_ok = decisions.interface in (
            "assign+next_node",
            "accept_reject",
            "assign",
            "plan_choice",
        )
        if (decisions.commitment == "vehicle" and not vehicle_ok) or (
            decisions.commitment == "diversion" and not self.is_ev_shortest_path
        ):
            found.append("decisions.commitment")
        found += [
            f"objective.{c}" for c in self.objective.components() if COST_COMPONENTS.get(c).reserved
        ]
        return tuple(found)

    def __eq__(self, other: object) -> bool:
        """Compare fields only; the config file a spec came from does not matter."""
        if not isinstance(other, ProblemSpec):
            return NotImplemented
        return self.__dict__ == other.__dict__

    def __hash__(self) -> int:
        return hash(self.content_hash())

    @property
    def source(self) -> str | None:
        """The config file this spec was loaded from, if any (not part of the hash)."""
        return self._source

    def hashable_dict(self) -> dict[str, Any]:
        """Return the JSON-compatible data covered by the content hash (all but ``meta``)."""
        return self.model_dump(mode="json", exclude={"meta"})

    def content_hash(self) -> str:
        """Versioned SHA-256 hash of the spec without ``meta``, defaults included."""
        return content_hash(self.hashable_dict())

    def short_hash(self) -> str:
        """First 12 hex digits of `content_hash`, for display."""
        return short_hash(self.content_hash())

    def to_dict(self) -> dict[str, Any]:
        """Full JSON-compatible data, defaults included, in YAML form."""
        return self.model_dump(mode="json")

    def to_yaml(self) -> str:
        """Fully resolved YAML, defaults included. Loading it gives a spec with the same hash."""
        return yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)

    def with_source(self, source: str | None) -> ProblemSpec:
        """Return this spec annotated with the config file it came from."""
        self._source = source
        return self
