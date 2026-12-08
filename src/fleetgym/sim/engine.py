"""The `Simulator`: advances events and stops at decision epochs.

Semantics
------------------------------
* A vehicle starts idle at the depot at the shift start (``fleet.shift[0]``, else 0).
* ``Dispatch(v, j)`` departs immediately: distance and travel time are charged at departure, the
  ``vehicles`` cost (1) on a vehicle's first departure, and request ``j`` becomes ``ASSIGNED``.
* On arrival at a customer, service starts at ``max(arrival, open)`` when time windows allow
  waiting (``waiting`` cost = the wait), otherwise at arrival.
* At service start the vehicle delivers the customer's remaining (true) demand. If it does not fit
  in the free capacity, that is a **capacity failure**, handled by ``recourse.capacity_failure``
  (`fleetgym.sim.recourse`): serve what fits (or nothing), then restock at the depot and come back,
  outsource the rest, or ask the policy at a recourse epoch. Each service with a positive quantity
  takes the customer's service time. The request is ``SERVED`` once nothing is left to deliver.
* Arrival at the depot ends the route, except on a restock trip: the load is reset to 0 and the
  vehicle goes back to the customer it came from, or (preventive restock) waits for a decision at
  the depot; choosing the depot there ends the route.
* Epochs: with ``sequential`` epochs one vehicle routes until it returns, then the next starts at
  the shift start; with ``on_event`` epochs vehicles act concurrently in time order (ties by index).
* A vehicle at the depot needs a decision only if some pending customer is feasible for it;
  otherwise it retires (or, after a restock, ends its route) automatically. For an unlimited fleet
  this also stops the creation of new vehicles (they are identical), so the episode ends.
* Uncertain values come from the episode's `Scenario`; they are revealed to the agent per the
  spec's ``revealed`` setting (``reveal`` rows in the log).
* At the end, every pending request becomes ``UNSERVED`` and costs 1 ``unserved``.
* With the objective component ``served_demand``, each service records the quantity delivered
  (a revenue: its negative weight turns it into a reward when the demand is delivered).

Split recourse
-------------------------
* At a capacity failure the vehicle serves what fits; the customer is pending again with the demand
  left (``failure`` row with component ``split``), for any vehicle.
* The rule never forces travel, so it may be combined with route-duration and shift limits.

Fleet behaviors
--------------------------
* ``fleet.multi_trip``: a trip to the depot during the day reloads the vehicle and its route goes
  on; a full vehicle may only go to the depot.
* ``fleet.reload_time``: a reload takes this long. It is paid before the vehicle leaves the
  depot again (its next departure is delayed; masks include it); a vehicle that ends its route
  after returning pays nothing.
* ``fleet.end_route: when_nothing_reachable``: a vehicle at the depot may end its day only when no
  customer is feasible for it.

Dynamic requests with ``next_node``
-----------------------------------------------
* Requests are released at their arrival time and become pending customers (accepted
  automatically); a cancellation removes a pending request; a vehicle driving to a cancelled request
  arrives, serves nothing, and decides again.
* ``Wait(v)`` with ``routing.wait: next_event``: the vehicle is asked again at the next event (a
  request arrives or cancels, a vehicle arrives or finishes a service) or at its wake-up time: the
  earlier of the end of the arrival
  window and its latest departure for the depot (depot closing time, shift end, route duration).
  Waiting is allowed before that time only, so it depends on known information only. With a fixed
  length, the vehicle is asked again exactly then, whatever happens meanwhile; waiting is allowed
  while requests can still arrive and the vehicle could be back in time after it.
* Requests that arrive or cancel at one moment are all processed before a decision at that moment.
* Returning to the depot during the day reloads the vehicle (``restock``); at the depot it may leave
  again, wait, or end its route (``EndRoute``), which is allowed only while another vehicle is still
  working or when nothing is left to do.
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from fleetgym.constraints.base import CONSTRAINT_CLASSES, Constraint
from fleetgym.data.instance import Instance
from fleetgym.errors import (
    ConfigError,
    FleetGymError,
    InfeasibleActionError,
    InstanceError,
    NotInScopeError,
)
from fleetgym.eventlog import EventLog
from fleetgym.network.base import Network
from fleetgym.plugins import PluginError
from fleetgym.sim.costs import make_cost_components
from fleetgym.sim.decisions import (
    Accept,
    Assign,
    Decision,
    Dispatch,
    EndRoute,
    LayerChoice,
    OutsourceRequest,
    RecourseChoice,
    Reject,
    Wait,
)
from fleetgym.sim.events import EXOGENOUS, Event, EventKind
from fleetgym.sim.info_state import DEPOT, InformationState, TimingRules
from fleetgym.sim.layers import DecisionLayer, make_layers
from fleetgym.sim.recourse import RECOURSE_CLASSES, CapacityFailure, RecourseAction, RecourseRule
from fleetgym.sim.request_rules import make_request_rule
from fleetgym.sim.state import RequestStatus, SimState, VehicleState, VehicleStatus
from fleetgym.spec.binding import BoundProblem
from fleetgym.spec.models import ProblemSpec, Revelation
from fleetgym.uncertainty.requests import arrival_window
from fleetgym.uncertainty.revelation import AT_START, check_revelations
from fleetgym.uncertainty.sampling import (
    context_values,
    deterministic_values,
    distributions,
    expected_arc_times,
    per_arc,
    realize,
)
from fleetgym.uncertainty.scenario import Scenario

__all__ = ["Epoch", "RecourseLoopError", "Simulator", "Transition"]

_TOL = 1e-9


def _hard_duration(spec: Any) -> bool:
    """True if the spec has a hard route-duration limit."""
    duration = spec.constraints.items.get("route_duration")
    return duration is not None and duration.model_dump()["mode"] == "hard"


#: Node fields of an instance's initial plans.
PLAN_FIELDS = ("plan_vehicle", "plan_order")


def instance_plans(instance: Instance) -> list[list[int]] | None:
    """The instance's initial plan of each vehicle, ordered by ``plan_order`` (None: no plans).

    ``plan_vehicle`` gives each node's vehicle (-1: not planned) and ``plan_order`` its position;
    ties keep node order.

    Raises
    ------
    InstanceError
        If only one of the two fields is given, a depot is planned, or a vehicle index is negative
        other than -1.
    """
    if "plan_vehicle" not in instance.extra and "plan_order" not in instance.extra:
        return None
    if "plan_vehicle" not in instance.extra or "plan_order" not in instance.extra:
        raise InstanceError(f"instance {instance.name!r}: give `plan_vehicle` and `plan_order`")
    vehicle = np.asarray(instance.extra["plan_vehicle"], dtype=float)
    order = np.asarray(instance.extra["plan_order"], dtype=float)
    if np.any((vehicle < 0) & (vehicle != -1)) or np.any(vehicle != np.round(vehicle)):
        raise InstanceError(f"instance {instance.name!r}: `plan_vehicle` must be -1 or a vehicle")
    if np.any(vehicle[: instance.n_depots] >= 0):
        raise InstanceError(f"instance {instance.name!r}: depots cannot be in a plan")
    planned = np.flatnonzero(vehicle >= 0)
    if planned.size == 0:
        return None
    plans: list[list[int]] = [[] for _ in range(int(vehicle.max()) + 1)]
    for node in sorted(planned, key=lambda n: (order[n], n)):
        plans[int(vehicle[node])].append(int(node))
    return plans


class RecourseLoopError(FleetGymError):
    """A recourse rule would restock an empty vehicle, which repeats forever (a rule bug)."""


@dataclass(frozen=True)
class Epoch:
    """A decision epoch at ``time``.

    ``kind`` is ``"routing"`` (``vehicle`` chooses its next move), ``"recourse"`` (``vehicle``
    resolves the capacity failure at ``node``) or ``"requests"`` (decide on request ``node``; no
    vehicle), or the name of a decision layer.
    """

    time: float
    kind: str
    vehicle: int | None
    node: int | None = None


@dataclass(frozen=True)
class Transition:
    """Result of applying a decision.

    Attributes
    ----------
    epoch
        The next decision epoch, or ``None`` if the episode ended.
    costs
        Costs realized since the previous epoch, by component.
    """

    epoch: Epoch | None
    costs: dict[str, float]
    vehicle_costs: dict[int, dict[str, float]] = field(default_factory=dict)

    @property
    def terminated(self) -> bool:
        """True if the episode ended."""
        return self.epoch is None


def check_prices(spec: ProblemSpec) -> None:
    """Refuse an objective that leaves out something the problem allows to happen.

    It would be free, and policies would be rewarded for it. A weight of 0 says so on purpose.

    Raises
    ------
    ConfigError
        Naming the missing weight.
    """
    given = set(spec.objective.components())

    def fail(message: str) -> ConfigError:
        return ConfigError(message, source=spec.source, key_path="objective")

    agent_routes = spec.decisions.routing.by == "agent" and spec.decisions.interface not in (
        "plan_choice",
        "dispatch",
    )
    if (
        agent_routes  # a rule serves what was accepted
        and spec.fleet.sizing != "unlimited"
        and not {"unserved", "served_demand"} & given
        and "outsourcing" not in spec.constraints
    ):
        raise fail(
            f"a {spec.fleet.sizing} fleet can leave requests unserved; give the objective an "
            "`unserved` weight, reward `served_demand`, or use outsourcing"
        )
    for name, component, what in (
        ("time_windows", "lateness", "late service"),
        ("route_duration", "overtime", "overtime"),
    ):
        if getattr(spec.constraints.items.get(name), "mode", None) != "soft":
            continue
        if component not in given:
            raise fail(
                f"`constraints.{name}: {{mode: soft}}` allows {what}; give the objective a "
                f"`{component}` weight (0 if it is meant to be free)"
            )
    dyn = spec.dynamics
    if dyn is not None and dyn.overflow == "reject" and "rejected" not in given:
        raise fail(
            "`dynamics.overflow: reject` turns away the requests beyond `max_requests`; give the "
            "objective a `rejected` weight (0 if it is meant to be free), or raise `max_requests`"
        )


class Simulator:
    """Discrete-event simulator of one episode.

    ``option_constraints`` lists spec constraints that are decision options rather than feasibility
    rules (for example ``outsourcing`` with planned routing); they get no runtime class.

    Parameters
    ----------
    problem
        The bound problem.
    network
        Its network.
    log
        Event log to record into (a fresh one if omitted).
    scenario
        Realized values of the spec's uncertainty sources (required when the spec has any).

    Raises
    ------
    NotInScopeError
        For features that are not available in this version.
    ConfigError
        For unsupported combinations, such as an unlimited fleet with ``on_event`` epochs.
    ScenarioMismatchError
        If ``scenario`` belongs to another spec or instance.
    """

    option_constraints: frozenset[str] = frozenset()
    #: Whether the simulator starts from plans given by the instance (``plan_vehicle``).
    supports_instance_plans: bool = False

    def __init__(
        self,
        problem: BoundProblem,
        network: Network,
        *,
        log: EventLog | None = None,
        scenario: Scenario | None = None,
    ) -> None:
        spec = problem.spec
        self.problem = problem
        self.network = network
        self.log = log if log is not None else EventLog()
        self.custom_costs = make_cost_components(spec.objective.components())
        request_rule = spec.decisions.request_rule
        self.request_rule = make_request_rule(request_rule) if request_rule is not None else None
        if self.request_rule is not None and "rejected" not in spec.objective.components():
            raise ConfigError(
                "a request rule can reject requests; give the objective a `rejected` weight",
                source=spec.source,
                key_path="objective",
            )
        requests = spec.decisions.requests
        #: The agent decides on requests and routes.
        self.agent_requests = (
            requests is not None and requests.by == "agent" and spec.decisions.routing.by == "agent"
        )
        self.assign_mode = (
            self.agent_requests and requests is not None and requests.decide == "assign"
        )
        if self.agent_requests:
            self._check_agent_requests()
        if instance_plans(problem.instance) and not self.supports_instance_plans:
            raise NotInScopeError(
                "plans in the instance (`plan_vehicle`, `plan_order`) need planned routes "
                "(`routing.decide: insertion` or `plan_choice`)"
            )
        self._check_scope()
        self.mode: Literal["sequential", "on_event"] = (
            "sequential" if spec.decisions.epochs == "sequential" else "on_event"
        )
        self.unlimited = spec.fleet.sizing == "unlimited"
        tw = spec.constraints.items.get("time_windows")
        tw_params = tw.model_dump() if tw is not None else {}
        serve_early = tw_params.get("early") == "serve"
        waiting = tw_params.get("waiting", "allowed") == "allowed" and not serve_early
        self.timing = TimingRules(
            use_time_windows=tw is not None,
            waiting_allowed=waiting,
            serve_early=serve_early,
            breaks=self._breaks(tw_params, waiting),
        )
        self.travel_uncertain = "travel_time" in spec.uncertainty
        #: The user's decision layers, and the rules of those the agent does not decide.
        self.layers, self.layer_rules = make_layers(problem)
        self.constraints: list[Constraint] = []
        for name in spec.constraints.names():
            if name in self.option_constraints:
                continue
            if name not in CONSTRAINT_CLASSES:
                raise NotInScopeError(f"constraint {name!r} is not implemented in this version")
            self.constraints.append(CONSTRAINT_CLASSES.get(name)(problem, spec.constraints[name]))
        self.capacity_on = "capacity" in spec.constraints
        self.shift_start = problem.shift[0] if problem.shift is not None else 0.0
        self.shift_end = problem.shift[1] if problem.shift is not None else None
        self.recourse: RecourseRule | None = None
        if "capacity_failure" in spec.recourse.rules:
            rule = spec.recourse.rules["capacity_failure"]
            self.recourse = RECOURSE_CLASSES.get(rule.name)(
                problem, rule.params, "recourse.capacity_failure"
            )
        #: The rule for a vehicle that arrives after a hard window closes.
        self.tw_recourse: RecourseRule | None = None
        if "time_window_failure" in spec.recourse.rules:
            rule = spec.recourse.rules["time_window_failure"]
            self.tw_recourse = RECOURSE_CLASSES.get(rule.name)(
                problem, rule.params, "recourse.time_window_failure"
            )
        self._check_time_recourse(spec.constraints.items.get("time_windows"))
        self.reward_service = "served_demand" in spec.objective.components()
        self.scenario = scenario
        self._truth, self._forecasts = self._values(scenario)
        self._context = context_values(scenario) if scenario is not None else {}
        self.state: SimState = self._initial_state()
        self.constraint_states: list[Any] = []
        self._info = self._make_info()
        self.dynamic = spec.dynamics is not None
        # A trip to the depot during the day restocks and the route goes on (dynamic requests, and
        # recourse rules such as split); otherwise a trip to the depot ends the route.
        fleet = spec.fleet
        self.multi_trip = fleet.multi_trip
        self.reload_time = (
            float(problem.value("fleet.reload_time")) if fleet.reload_time is not None else 0.0
        )
        self.end_when_nothing_reachable = fleet.end_route == "when_nothing_reachable"
        self._restock_trips = self.dynamic if self.multi_trip is None else self.multi_trip
        #: Length of one wait (``decisions.routing.wait``); ``None``: until the next event.
        self.wait_length: float | None = None
        if spec.offers_wait and spec.decisions.routing.wait not in (None, "next_event"):
            self.wait_length = float(problem.value("decisions.routing.wait"))
            if not self.wait_length > 0:
                raise ConfigError(
                    f"the length of a wait must be positive, got {self.wait_length}",
                    source=spec.source,
                    key_path="decisions.routing.wait",
                )
        self.wait_at_depot = spec.decisions.routing.wait_at == "depot"
        #: Vehicles wait for the remainders of others; they are on duty from the start of the day.
        self.static_wait = self.wait_length is not None and not self.dynamic
        self.charge_idle = "idle" in spec.objective.components()
        self.last_serves = fleet.end_route == "while_others_work"
        self._init_requests(scenario)

    # ------------------------------------------------------------------ setup

    def _check_scope(self) -> None:
        spec = self.problem.spec
        if spec.dynamics is not None:
            if "travel_time" in spec.uncertainty:
                raise NotInScopeError("random travel times with dynamic requests")
            if spec.decisions.epochs != "on_event" or spec.fleet.sizing == "unlimited":
                raise ConfigError(
                    "dynamic requests need `decisions.routing.when: vehicle_free` and a fixed or "
                    "limited fleet",
                    source=spec.source,
                    key_path="decisions.routing.when",
                )
        if spec.decisions.epochs not in ("sequential", "on_event"):
            raise NotInScopeError(f"`routing.when: {spec.decisions.epochs}` with next_node")
        check_revelations(spec)
        tw = spec.constraints.items.get("time_windows")
        hard_time = (
            (tw is not None and tw.model_dump()["mode"] != "soft")
            or _hard_duration(spec)
            or self.problem.shift is not None
        )
        late_demand = (
            "demand" in spec.uncertainty and spec.uncertainty["demand"].revealed not in AT_START
        )
        if late_demand and "capacity" in spec.constraints and not spec.recourse.rules:
            raise ConfigError(
                "demand revealed after dispatch can exceed the free capacity; give "
                "`recourse.capacity_failure` (for example return_to_depot)",
                source=spec.source,
                key_path="recourse",
            )
        if "travel_time" in spec.uncertainty:
            self._check_travel_time(hard_time)
        if tw is not None and tw.model_dump()["depot"] == "ignore" and spec.dynamics is not None:
            raise NotInScopeError(
                "`time_windows.depot: ignore` with dynamic requests is not supported in this "
                "version (requests close with the depot)"
            )
        if spec.fleet.sizing == "unlimited":
            if len(self.problem.vehicle_types) != 1:
                raise ConfigError(
                    "an unlimited fleet must have exactly one vehicle type",
                    source=spec.source,
                    key_path="fleet.types",
                )
            if spec.decisions.epochs != "sequential":
                raise ConfigError(
                    "an unlimited fleet needs `decisions.routing.when: sequential` (with "
                    "`vehicle_free` every vehicle would be free at once); give `count` for a fixed "
                    "fleet",
                    source=spec.source,
                    key_path="decisions.routing.when",
                )
        check_prices(spec)
        if any(vt.fixed_cost for vt in self.problem.vehicle_types):
            raise NotInScopeError(
                "vehicle fixed costs arrive with heterogeneous fleets (after v0.1)"
            )

    def _check_time_recourse(self, tw: Any) -> None:
        """What realized times can break, and what the spec must say about it.

        A vehicle can arrive after a hard window closes when travel times are random or a
        capacity recourse forces a trip (a come-back); it can return after a hard limit (the
        depot's closing time, a hard duration, the shift end) when service or travel times are
        random or a trip is forced. The first needs `recourse.time_window_failure`, the second an
        `overtime` weight (the excess is charged).
        """
        spec = self.problem.spec
        local = spec.local_uncertainty
        random_times = "travel_time" in local or (
            "service_time" in local and local["service_time"].revealed not in AT_START
        )
        forced = self.recourse is not None and not type(self.recourse).no_forced_travel
        windows = self.problem.instance.time_windows
        self.tw_hard = tw is not None and tw.model_dump()["mode"] != "soft" and windows is not None
        depot_closes = (
            self.tw_hard
            and tw is not None
            and tw.model_dump()["depot"] == "enforce"
            and windows is not None
            and bool(np.isfinite(windows[0, 1]))
        )
        limits = depot_closes or _hard_duration(spec) or self.problem.shift is not None
        #: Realized times can bring a vehicle back after a hard limit (charged as overtime).
        self.late_returns = (random_times or forced) and bool(limits)
        components = set(spec.objective.components())
        if self.late_returns and "overtime" not in components:
            raise ConfigError(
                "realized times can bring a vehicle back after the depot closes, the route's "
                "duration limit or the shift end; give the objective an `overtime` weight (the "
                "excess is charged)",
                source=spec.source,
                key_path="objective",
            )
        windows_missable = self.tw_hard and ("travel_time" in local or forced)
        if windows_missable and self.tw_recourse is None:
            raise ConfigError(
                "with random travel times or forced trips a vehicle can arrive after a hard "
                "window closes; say what happens in `recourse.time_window_failure` (skip, "
                "serve_late, outsource or agent_decides)",
                source=spec.source,
                key_path="recourse",
            )
        if self.tw_recourse is None:
            return
        if not self.tw_hard:
            raise ConfigError(
                "`recourse.time_window_failure` needs hard time windows "
                "(`time_windows.mode: hard`)",
                source=spec.source,
                key_path="recourse.time_window_failure",
            )
        name = self.tw_recourse.name
        options = set(getattr(self.tw_recourse.params, "options", ()) or ())
        needs = {
            "unserved": name == "skip" or "skip" in options,
            "lateness": name == "serve_late" or "serve_late" in options,
            "outsourcing": name == "outsource" or "outsource" in options,
        }
        for component, needed in needs.items():
            if needed and component not in components:
                raise ConfigError(
                    f"`recourse.time_window_failure` can charge `{component}`; give the objective "
                    f"a `{component}` weight",
                    source=spec.source,
                    key_path="objective",
                )

    def _breaks(self, tw_params: dict[str, Any], waiting: bool) -> tuple[tuple[float, float], ...]:
        """The service breaks of the instance, when the time windows use them."""
        if tw_params.get("breaks", "none") == "none":
            return ()
        spec, instance = self.problem.spec, self.problem.instance
        if "service_breaks" not in instance.extra:
            raise ConfigError(
                f"`time_windows.breaks: from_instance` needs the instance's `service_breaks`; "
                f"instance {instance.name!r} has none",
                source=spec.source,
                key_path="constraints.time_windows.breaks",
            )
        if not waiting:
            raise NotInScopeError(
                "service breaks need vehicles that wait (`waiting: allowed`, `early: wait`)"
            )
        pairs = np.asarray(instance.extra["service_breaks"], dtype=float).reshape(-1, 2)
        return tuple((float(a), float(b)) for a, b in pairs)

    def _check_travel_time(self, hard_time: bool) -> None:
        """Stochastic travel times: the supported setting."""
        spec = self.problem.spec
        path = "uncertainty.travel_time"
        dist = self.problem.distributions["travel_time"]
        if spec.uncertainty["travel_time"].revealed != Revelation.ON_ARRIVAL:
            raise ConfigError(
                "a travel time is revealed when the vehicle arrives (`revealed: on_arrival`)",
                source=spec.source,
                key_path=f"{path}.revealed",
            )
        network = spec.network.params.model_dump()
        if network.get("time_rounding", "none") != "none":
            raise ConfigError(
                "stochastic travel times cannot be rounded (`network.time_rounding: none`)",
                source=spec.source,
                key_path="network.time_rounding",
            )
        if dist.name != "gamma_per_distance":
            return  # each arc's mean is its expected time
        params = dist.params.model_dump()
        mean_per_distance = float(params["shape"]) * float(params["scale"])
        if abs(mean_per_distance * float(network["speed"]) - 1.0) > 1e-9:
            raise ConfigError(
                f"the expected travel time per unit distance is {mean_per_distance}, but the "
                f"network's is 1 / speed = {1 / float(network['speed'])}; make shape * scale "
                "= 1 / speed (masks and observations use the expected times)",
                source=spec.source,
                key_path=path,
            )
        if spec.dynamics is not None:
            raise NotInScopeError("stochastic travel times with dynamic requests")

    def _values(
        self, scenario: Scenario | None
    ) -> tuple[dict[str, NDArray[np.float64]], dict[str, NDArray[np.float64]]]:
        """True values (scenario or instance) and forecasts of the uncertain sources."""
        problem = self.problem
        spec = problem.spec
        truth = {s: deterministic_values(problem, s) for s in ("demand", "service_time")}
        forecasts: dict[str, NDArray[np.float64]] = {}
        if not spec.uncertainty:
            return truth, forecasts
        if scenario is None:
            raise ValueError("this spec has uncertain parameters: pass the episode's scenario")
        n = problem.instance.n_nodes
        scenario.check(
            spec_hash=problem.spec_hash,
            # an episode with requests of the day was sampled for its base instance
            instance_hash=str(
                problem.instance.extra.get("_base_instance_hash", problem.instance_hash)
            ),
            sources=[
                *spec.local_uncertainty,
                *(f"context.{c}" for c in spec.context_sources),
                *(s for s in scenario.sources if s.startswith("request.")),
            ],
            n_nodes=n,
        )
        dists = distributions(problem, context_values(scenario))
        for name, uncertain in spec.local_uncertainty.items():
            truth[name] = np.asarray(scenario[name], dtype=float)
            if name == "travel_time":  # per arc; masks use the expected times
                truth[name] = truth[name].reshape(n, n).copy()  # forks redraw arcs in progress
                if dists[name].name != "gamma_per_distance":  # its mean is the network's time
                    forecasts[name] = expected_arc_times(problem, dists[name])
                continue
            if uncertain.forecast == "mean":
                forecasts[name] = realize(problem, name, dists[name].mean(n))
            else:
                forecasts[name] = np.zeros(n)
                forecasts[name][: problem.instance.n_depots] = deterministic_values(problem, name)[
                    : problem.instance.n_depots
                ]
        return truth, forecasts

    def _initial_state(self) -> SimState:
        instance = self.problem.instance
        n = instance.n_nodes
        status = np.full(n, RequestStatus.PENDING, dtype=np.int8)
        status[: instance.n_depots] = RequestStatus.NOT_A_REQUEST
        vehicles: list[VehicleState] = []
        if not self.unlimited:
            initial = (
                VehicleStatus.WAITING_TO_START if self.mode == "sequential" else VehicleStatus.IDLE
            )
            for type_index, vt in enumerate(self.problem.vehicle_types):
                assert vt.count is not None
                for _ in range(vt.count):
                    vehicles.append(self._new_vehicle(len(vehicles), type_index, initial))
        revealed: dict[str, NDArray[np.bool_]] = {}
        known: dict[str, NDArray[np.float64]] = {}
        for name, uncertain in self.problem.spec.local_uncertainty.items():
            if name == "travel_time":  # per arc, row-major; revealed when driven
                revealed[name] = np.zeros(n * n, dtype=bool)
                known[name] = np.full(n * n, np.nan)
                continue
            at_start = uncertain.revealed in AT_START
            revealed[name] = np.full(n, at_start, dtype=bool)
            revealed[name][: instance.n_depots] = True
            known[name] = np.where(revealed[name], self._truth[name], np.nan)
        return SimState(
            time=self.shift_start,
            vehicles=vehicles,
            request_status=status,
            service_start=np.full(n, np.nan),
            served_by=np.full(n, -1, dtype=np.int64),
            remaining_demand=self._truth["demand"].copy(),
            outsourced=np.zeros(n),
            revealed=revealed,
            known_values=known,
            assigned_to=np.full(n, -1, dtype=np.int64),
        )

    def _make_info(self) -> InformationState:
        return InformationState(
            self.problem,
            self.network,
            self.state,
            self.timing,
            self._forecasts,
            self._context,
            self.layers,
        )

    def _init_requests(self, scenario: Scenario | None) -> None:
        """Release and cancellation times of requests (all at the start without dynamics)."""
        instance = self.problem.instance
        n = instance.n_nodes
        extra = instance.extra
        self.release = np.asarray(extra.get("_release", np.full(n, self.shift_start)), dtype=float)
        self.cancel = np.asarray(extra.get("_cancel", np.full(n, np.inf)), dtype=float)
        self.overflow = (
            np.asarray(scenario["request.overflow"], dtype=float)
            if scenario is not None and "request.overflow" in scenario.values
            else np.zeros(0)
        )
        self.window_end = (
            arrival_window(self.problem)[1] if self.problem.spec.dynamics is not None else -np.inf
        )
        if scenario is not None and "request.release" in scenario.values:
            base_hash = extra.get("_base_instance_hash")
            if scenario.instance_hash != base_hash or scenario.spec_hash != self.problem.spec_hash:
                from fleetgym.errors import ScenarioMismatchError

                raise ScenarioMismatchError("the scenario belongs to another spec or instance")
        status = self.state.request_status
        late = ~(self.release <= self.shift_start + _TOL)
        status[late] = RequestStatus.NOT_RELEASED
        status[: instance.n_depots] = RequestStatus.NOT_A_REQUEST

    def _push_exogenous(self, now: float, *, strict: bool) -> None:
        """Schedule request arrivals, cancellations and overflow rejections after ``now``."""
        queue = self.state.queue
        status = self.state.request_status
        for node in range(self.problem.instance.n_depots, self.release.size):
            t = float(self.release[node])
            if status[node] == RequestStatus.NOT_RELEASED and np.isfinite(t) and t > now:
                queue.push(t, EventKind.REQUEST_ARRIVAL, -1, node)
            c = float(self.cancel[node])
            live = status[node] in (
                RequestStatus.NOT_RELEASED,
                RequestStatus.PENDING,
                RequestStatus.ASSIGNED,
            )
            if live and np.isfinite(c) and (c > now if strict else c >= now):
                queue.push(c, EventKind.CANCELLATION, -1, node)
        for k, t in enumerate(self.overflow):
            if t > now:
                queue.push(float(t), EventKind.OVERFLOW_ARRIVAL, -1, k)

    def reschedule_exogenous(self, now: float) -> None:
        """Replace future arrival, overflow and cancellation events with this scenario's.

        Used after restoring a snapshot into a simulator with a redrawn future (a fork). The demand
        still to deliver of requests not released yet is reset to the new scenario's.
        """
        import heapq

        queue = self.state.queue
        queue.heap = [e for e in queue.heap if e.kind not in EXOGENOUS]
        heapq.heapify(queue.heap)
        future = self.state.request_status == RequestStatus.NOT_RELEASED
        self.state.remaining_demand[future] = self._truth["demand"][future]
        self._push_exogenous(now, strict=True)

    def _check_agent_requests(self) -> None:
        """Scope of agent request decisions with agent routing."""
        spec = self.problem.spec
        requests = spec.decisions.requests
        assert requests is not None
        if spec.dynamics is None:
            raise NotInScopeError("request decisions with agent routing need `dynamics`")
        if requests.when != "on_release":
            raise NotInScopeError(
                "with agent routing, requests are decided on release only "
                f"(`requests.when: {requests.when}` is not supported)"
            )
        if "outsourcing" in spec.constraints:
            raise NotInScopeError("outsourcing requests with agent routing is not supported yet")
        if self.assign_mode and spec.dynamics.initial_requests == "mandatory":
            raise NotInScopeError(
                "mandatory initial requests with `decide: assign` and agent routing"
            )
        if "rejected" not in spec.objective.components():
            raise ConfigError(
                "requests can be rejected; give the objective a `rejected` weight",
                source=spec.source,
                key_path="objective",
            )

    def _release(self, node: int, time: float) -> None:
        self.state.request_status[node] = RequestStatus.PENDING
        self.state.releases += 1
        self.log.append("request", time=time, node=node)
        if self.agent_requests:
            dyn = self.problem.spec.dynamics
            mandatory = dyn is not None and dyn.initial_requests == "mandatory"
            if mandatory and time <= self.shift_start + _TOL:
                self.log.append("accept", time=time, node=node)  # must be served
            else:
                self.state.request_queue.append(node)
        if self.request_rule is not None and not self.request_rule.accept(self.info, node):
            self.state.request_status[node] = RequestStatus.REJECTED
            self.log.append("reject", time=time, node=node, component="rule")
            self._charge(time, "rejected", 1.0, node=node)

    def latest_departure(self, vehicle: int) -> float:
        """Latest time ``vehicle`` can leave for the depot without breaking a hard limit."""
        v = self.state.vehicles[vehicle]
        travel = float(self._info.travel_times[v.node, DEPOT])
        limits = [np.inf]
        tw = self.problem.instance.time_windows
        tw_spec = self.problem.spec.constraints.items.get("time_windows")
        if tw is not None and tw_spec is not None:
            params = tw_spec.model_dump()
            if params["mode"] != "soft" and params["depot"] == "enforce":
                limits.append(float(tw[DEPOT, 1]) - travel)
        if self.shift_end is not None:
            limits.append(self.shift_end - travel)
        start = self.shift_start if self.static_wait else v.route_start
        if _hard_duration(self.problem.spec) and start is not None:
            limits.append(
                start + float(self.problem.value("constraints.route_duration.max")) - travel
            )
        return float(min(limits))

    def _wake_time(self, vehicle: int) -> float:
        if self.wait_length is not None:
            return self.state.time + self.wait_length
        return min(self.window_end, self.latest_departure(vehicle))

    def can_wait(self, vehicle: int) -> bool:
        """Whether ``vehicle`` may wait now (dynamic requests; see the module docstring)."""
        return self._time_to_wait(vehicle) and self._wait_refused_by(vehicle) is None

    def _time_to_wait(self, vehicle: int) -> bool:
        v = self.state.vehicles[vehicle]
        if not (self.dynamic or self.static_wait) or v.awaiting_recourse is not None:
            return False
        if self.wait_at_depot and v.node != DEPOT:
            return False
        if self.static_wait:
            # Something can only change when another vehicle reaches a customer.
            coming = any(
                w.index != vehicle
                and w.status in (VehicleStatus.TRAVELING, VehicleStatus.SERVING)
                and (w.node != DEPOT or w.recourse_target is not None)
                for w in self.state.vehicles
            )
            return coming and self._wake_time(vehicle) <= self.latest_departure(vehicle) + _TOL
        if self.wait_length is None:
            return self.state.time < self._wake_time(vehicle) - _TOL
        return (
            self.state.time < self.window_end - _TOL
            and self._wake_time(vehicle) <= self.latest_departure(vehicle) + _TOL
        )

    def _wait_refused_by(self, vehicle: int) -> str | None:
        """The constraint that forbids waiting now, if the vehicle has something else to do."""
        refusing = [
            c.name
            for c, cstate in zip(self.constraints, self.constraint_states, strict=True)
            if not c.allow_wait(cstate, self._info, vehicle)
        ] + [
            la.name
            for la in self.layers
            if not la.allow_wait(self.state.layers[la.name], self._info, vehicle)
        ]
        if not refusing:
            return None
        other = self.mask(vehicle)
        if self.state.vehicles[vehicle].node == DEPOT:
            other = other[1:]  # ending the day is no alternative to waiting for work
        return refusing[0] if other.any() else None

    def why_cannot_wait(self, vehicle: int) -> str:
        """Why ``vehicle`` may not wait now."""
        name = self._wait_refused_by(vehicle) if self._time_to_wait(vehicle) else None
        if name is not None:
            return f"vehicle {vehicle} cannot wait now: {name} forbids it"
        if self.wait_at_depot and self.state.vehicles[vehicle].node != DEPOT:
            return f"vehicle {vehicle} cannot wait now: vehicles wait at the depot only"
        return (
            f"vehicle {vehicle} cannot wait now: nothing more can come (requests, or the remainder "
            "of a customer another vehicle visits), or it could not be back in time"
        )

    def _work_left(self) -> bool:
        """Customers are pending, or requests can still arrive (known: the arrival window)."""
        return bool(self.state.pending_mask().any()) or self.state.time < self.window_end - _TOL

    def _can_end(self, v: VehicleState) -> bool:
        """With dynamic requests: another vehicle still works, or nothing is left to do."""
        if not self._work_left():
            return True
        return any(
            w.index != v.index and w.status != VehicleStatus.DONE for w in self.state.vehicles
        )

    def _new_vehicle(self, index: int, type_index: int, status: VehicleStatus) -> VehicleState:
        capacity = self.problem.vehicle_types[type_index].capacity
        return VehicleState(
            index=index,
            type_index=type_index,
            capacity=float(capacity) if capacity is not None else float("inf"),
            status=status,
            node=DEPOT,
            time=self.shift_start,
        )

    # ------------------------------------------------------------------ public API

    @property
    def info(self) -> InformationState:
        """Read-only view of what is known now."""
        return self._info

    def start(self) -> Epoch | None:
        """Start the episode and run until the first decision epoch."""
        self.constraint_states = [c.init_state(self._info) for c in self.constraints]
        self.log.append("episode_start", time=self.state.time)
        if self.mode == "on_event":
            for v in self.state.vehicles:
                self._log_activation(v)
        if self.dynamic:
            for node in range(self.problem.instance.n_depots, self.release.size):
                if self.release[node] <= self.shift_start + _TOL:
                    self._release(node, self.shift_start)
            self._push_exogenous(self.shift_start, strict=False)
        self.state.layers = {la.name: la.init_state(self._info) for la in self.layers}
        return self._advance()

    def mask(self, vehicle: int) -> NDArray[np.bool_]:
        """Feasible next nodes for ``vehicle`` (length ``n_nodes``); depot = return or end.

        At a recourse epoch, the mask has the depot (``return_to_depot``) and the failing customer
        (``outsource``) as allowed by the rule's options; see `recourse_options`.
        """
        v = self.state.vehicles[vehicle]
        n = self.problem.instance.n_nodes
        mask = np.zeros(n, dtype=bool)
        if v.awaiting_recourse is not None:
            options = self.recourse_options(vehicle)
            mask[DEPOT] = self.recourse_choice(vehicle, depot=True) in options
            mask[v.awaiting_recourse] = self.recourse_choice(vehicle, depot=False) in options
            return mask
        candidates = np.flatnonzero(self.state.pending_mask()).astype(np.int64)
        if self.assign_mode:  # only the assigned vehicle may serve a request
            candidates = candidates[self.state.assigned_to[candidates] == vehicle]
        if self.multi_trip and v.node != DEPOT and self.capacity_on and v.load >= v.capacity:
            candidates = candidates[:0]  # full: only the depot
        if candidates.size:
            ok = self._customer_feasibility(vehicle, candidates)
            mask[candidates[ok]] = True
        depot_allowed = True
        for layer in self.layers:
            mask[DEPOT] = depot_allowed
            mask &= self._layer_allows(layer, vehicle, mask)
            depot_allowed, mask[DEPOT] = bool(mask[DEPOT]), False
        if v.node != DEPOT:
            mask[DEPOT] = True
        elif self.dynamic or self.last_serves:
            mask[DEPOT] = self._can_end(v)
        elif v.used:
            mask[DEPOT] = True
        else:
            mask[DEPOT] = (not self.unlimited) or not mask.any()
        if v.node == DEPOT and mask[DEPOT] and self.end_when_nothing_reachable:
            mask[DEPOT] = not mask[1:].any()
        mask[DEPOT] &= depot_allowed
        return mask

    # ------------------------------------------------------------------ decision layers

    def _layer_allows(
        self, layer: DecisionLayer, vehicle: int, nodes: NDArray[np.bool_]
    ) -> NDArray[np.bool_]:
        allowed = layer.restrict(self.state.layers[layer.name], self._info, vehicle, nodes.copy())
        return self._layer_array(layer, "restrict", allowed)

    def _layer_array(self, layer: DecisionLayer, method: str, value: Any) -> NDArray[np.bool_]:
        array = np.asarray(value)
        n = self.problem.instance.n_nodes
        if array.shape != (n,) or array.dtype != bool:
            raise PluginError(
                f"decision layer {layer.name!r}: `{method}` must return one boolean per node "
                f"({n}), got shape {array.shape} of {array.dtype}"
            )
        return array

    def layer_options(self, name: str, vehicle: int) -> NDArray[np.bool_]:
        """The valid actions of layer ``name`` now, one entry per node."""
        layer = next(la for la in self.layers if la.name == name)
        options = self._layer_array(
            layer, "options", layer.options(self.state.layers[name], self._info, vehicle)
        )
        if not options.any():
            raise PluginError(
                f"decision layer {name!r} is due but has no valid option at time "
                f"{self.state.time:g} (vehicle {vehicle})"
            )
        return options

    def _layer_epoch(self, vehicle: int, time: float) -> Epoch | None:
        """The agent's next layer decision before ``vehicle`` moves; rules decide on the way."""
        for layer in self.layers:
            state = self.state.layers[layer.name]
            self.state.time = time
            decisions = 0
            while layer.due(state, self._info, vehicle):
                rule = self.layer_rules.get(layer.name)
                if rule is None:
                    return Epoch(time, layer.name, vehicle)
                options = self.layer_options(layer.name, vehicle)
                self._decide_layer(
                    layer, vehicle, int(rule.choose(state, self._info, vehicle, options))
                )
                decisions += 1
                if decisions > 10 * options.size:
                    raise PluginError(
                        f"decision layer {layer.name!r} stays due after {decisions} decisions of "
                        f"the rule {rule.name!r}"
                    )
        return None

    def _decide_layer(self, layer: DecisionLayer, vehicle: int, action: int) -> None:
        options = self.layer_options(layer.name, vehicle)
        if not (0 <= action < options.size and options[action]):
            raise InfeasibleActionError(
                f"{action} is not an option of the {layer.name} layer now "
                f"(options: {np.flatnonzero(options).tolist()})"
            )
        now = self.state.time
        self.log.append("layer", time=now, vehicle=vehicle, component=layer.name, action=action)
        layer.apply(self.state.layers[layer.name], self._info, vehicle, action)

    def _apply_layer(self, decision: LayerChoice) -> Transition:
        state = self.state
        layer = next((la for la in self.layers if la.name == decision.layer), None)
        if layer is None:
            raise InfeasibleActionError(f"this spec has no layer {decision.layer!r}")
        if decision.vehicle != state.active_vehicle or not layer.due(
            state.layers[layer.name], self._info, decision.vehicle
        ):
            raise InfeasibleActionError(f"the {layer.name} layer has no pending decision")
        self._decide_layer(layer, decision.vehicle, int(decision.action))
        state.active_vehicle = None
        return self._transition()

    def via_depot_mask(self, vehicle: int) -> NDArray[np.bool_]:
        """Customers ``vehicle``, away from the depot, can serve after reloading there first."""
        v = self.state.vehicles[vehicle]
        mask = np.zeros(self.problem.instance.n_nodes, dtype=bool)
        if v.node == DEPOT or v.awaiting_recourse is not None or not self._restock_trips:
            return mask
        candidates = np.flatnonzero(self.state.pending_mask()).astype(np.int64)
        if not candidates.size:
            return mask
        there = dataclasses.replace(
            v,
            node=DEPOT,
            time=v.time + float(self._info.travel_times[v.node, DEPOT]),
            load=0.0,
            reload_due=self.reload_time,
        )
        self.state.vehicles[vehicle] = there  # constraints judge the vehicle as it will be then
        try:
            ok = self._customer_feasibility(vehicle, candidates)
        finally:
            self.state.vehicles[vehicle] = v
        mask[candidates[ok]] = True
        return mask

    def why_cannot_end(self, vehicle: int) -> str:
        """Why ``vehicle``, at the depot, may not retire or end its route now (see `mask`)."""
        v = self.state.vehicles[vehicle]
        for layer in self.layers:
            everything = np.ones(self.problem.instance.n_nodes, dtype=bool)
            if not self._layer_allows(layer, vehicle, everything)[DEPOT]:
                return f"vehicle {vehicle} cannot end its route: the {layer.name} layer forbids it"
        customers = bool(self.mask(vehicle)[1:].any())
        if self.end_when_nothing_reachable and customers:
            return (
                f"vehicle {vehicle} cannot end its route: with end_route when_nothing_reachable, "
                "a vehicle ends only when no customer is reachable"
            )
        if self.dynamic or self.last_serves:
            return (
                f"vehicle {vehicle} cannot end its route: it is the last vehicle working "
                "while customers are pending or requests can still arrive"
            )
        if not v.used and self.unlimited:
            return (
                f"vehicle {vehicle} cannot retire: the fleet is unlimited and customers are "
                "feasible"
            )
        return f"vehicle {vehicle} cannot retire or end its route now"

    def recourse_options(self, vehicle: int) -> tuple[RecourseAction, ...]:
        """Recourse actions allowed for ``vehicle`` at its recourse epoch."""
        v = self.state.vehicles[vehicle]
        rule = self.tw_recourse if v.awaiting_failure == "time_window" else self.recourse
        if v.awaiting_recourse is None or rule is None:
            return ()
        return rule.options()

    def recourse_choice(self, vehicle: int, *, depot: bool) -> RecourseAction:
        """The option an action takes at ``vehicle``'s recourse epoch.

        The depot action restocks (capacity failure) or skips the customer (time-window
        failure); the customer's action outsources (capacity) or takes the rule's other option,
        ``serve_late`` or ``outsource`` (time window).
        """
        v = self.state.vehicles[vehicle]
        if v.awaiting_failure != "time_window":
            return "return_to_depot" if depot else "outsource"
        if depot:
            return "skip"
        options = self.recourse_options(vehicle)
        return "outsource" if "outsource" in options else "serve_late"

    def apply(self, decision: Decision) -> Transition:
        """Apply a decision for the vehicle of the current epoch and run to the next epoch.

        Raises
        ------
        InfeasibleActionError
            If the decision is not for the current vehicle or violates a hard constraint.
        """
        state = self.state
        if state.terminated:
            raise InfeasibleActionError("the episode has ended")
        if isinstance(decision, (Accept, Assign, Reject, OutsourceRequest)):
            return self._apply_request(decision)
        if isinstance(decision, LayerChoice):
            return self._apply_layer(decision)
        if not isinstance(decision, (Dispatch, EndRoute, RecourseChoice, Wait)):
            raise InfeasibleActionError(f"{type(decision).__name__} is not a decision")
        if state.request_queue:
            raise InfeasibleActionError(
                f"request {state.request_queue[0]} awaits a decision before any vehicle moves"
            )
        vehicle = decision.vehicle
        if vehicle != state.active_vehicle:
            raise InfeasibleActionError(
                f"vehicle {vehicle} has no pending decision (current: {state.active_vehicle})"
            )
        self._execute(decision)
        state.active_vehicle = None
        return self._transition()

    def apply_many(self, decisions: Sequence[Decision]) -> Transition:
        """Apply simultaneous decisions of the vehicles in `ready_epochs`, then advance.

        Decisions are executed in the given order, each against the state left by the previous ones
        (multi-agent Parallel API; conflicts are resolved by the caller).

        Raises
        ------
        InfeasibleActionError
            If a decision is for a vehicle without a decision now, or is infeasible.
        """
        state = self.state
        if state.terminated:
            raise InfeasibleActionError("the episode has ended")
        ready = {e.vehicle for e in self.ready_epochs()}
        for decision in decisions:
            if not isinstance(decision, (Dispatch, EndRoute, RecourseChoice, Wait)):
                raise InfeasibleActionError(f"{type(decision).__name__} is not a vehicle decision")
            if decision.vehicle not in ready:
                raise InfeasibleActionError(f"vehicle {decision.vehicle} has no decision now")
            self._execute(decision)
        state.active_vehicle = None
        return self._transition()

    def _apply_request(self, decision: Accept | Assign | Reject | OutsourceRequest) -> Transition:
        """Decide on the request at the head of the queue and run to the next epoch."""
        state = self.state
        if not self.agent_requests:
            raise InfeasibleActionError(
                f"{type(decision).__name__} decides on a request; this spec has no request "
                "decisions by the agent"
            )
        if not state.request_queue or decision.node != state.request_queue[0]:
            current = state.request_queue[0] if state.request_queue else None
            raise InfeasibleActionError(
                f"request {decision.node} has no pending decision (current: {current})"
            )
        node, now = decision.node, state.time
        if isinstance(decision, OutsourceRequest):
            raise InfeasibleActionError("outsourcing is not available with agent routing")
        if isinstance(decision, Assign) != self.assign_mode:
            kind = "assign" if self.assign_mode else "accept_reject"
            if not isinstance(decision, Reject):
                raise InfeasibleActionError(f"requests are decided with `{kind}` in this spec")
        if isinstance(decision, Assign):
            vehicle = decision.vehicle
            if not 0 <= vehicle < len(state.vehicles):
                raise InfeasibleActionError(f"vehicle {vehicle} does not exist")
            if state.vehicles[vehicle].status == VehicleStatus.DONE:
                raise InfeasibleActionError(f"vehicle {vehicle} has ended its day")
        state.request_queue.pop(0)
        if isinstance(decision, Reject):
            state.request_status[node] = RequestStatus.REJECTED
            self.log.append("reject", time=now, node=node, component="decision")
            self._charge(now, "rejected", 1.0, node=node)
        elif isinstance(decision, Assign):
            state.assigned_to[node] = decision.vehicle
            self.log.append("accept", time=now, node=node, vehicle=decision.vehicle)
        else:
            self.log.append("accept", time=now, node=node)
        state.active_vehicle = None
        return self._transition()

    def ready_epochs(self) -> list[Epoch]:
        """Every vehicle that needs a decision at the current time (in index order).

        `apply`'s epoch is one of them; the Parallel multi-agent API asks all of them at once.
        """
        state = self.state
        out = []
        for v in sorted(state.vehicles, key=lambda v: v.index):
            if v.status != VehicleStatus.IDLE or v.waiting or v.time > state.time + _TOL:
                continue
            if v.awaiting_recourse is not None:
                out.append(Epoch(state.time, "recourse", v.index, v.awaiting_recourse))
            elif v.node != DEPOT or self._depot_vehicle_decides(v):
                out.append(Epoch(state.time, "routing", v.index))
        return out

    def _depot_vehicle_decides(self, v: VehicleState) -> bool:
        if self.dynamic:
            return self._work_left() and bool(self.mask(v.index).any() or self.can_wait(v.index))
        pending = bool(self.state.pending_mask().any())
        return self.can_wait(v.index) or (pending and bool(self.mask(v.index)[1:].any()))

    def _transition(self) -> Transition:
        epoch = self._advance()
        costs, vehicle_costs = self.take_costs()
        return Transition(epoch=epoch, costs=costs, vehicle_costs=vehicle_costs)

    def take_costs(self) -> tuple[dict[str, float], dict[int, dict[str, float]]]:
        """Return and clear the costs realized since the last epoch, in total and per vehicle.

        Custom cost components are charged first, for the event-log rows added since the last
        call.
        """
        state = self.state
        if self.custom_costs:
            info = self.info
            for row in self.log.rows[state.cost_cursor :]:
                if row["kind"] == "cost":
                    continue
                for name, component in self.custom_costs:
                    amount = float(component.cost(row, info))
                    time = row.get("time")
                    self._charge(
                        state.time if time is None else float(time),
                        name,
                        amount,
                        row.get("vehicle"),
                        row.get("node"),
                    )
            state.cost_cursor = len(self.log)
        return state.take_pending_costs(), state.take_pending_vehicle_costs()

    def _execute(self, decision: Decision) -> None:
        """Validate and carry out one vehicle decision (no advancing)."""
        assert isinstance(decision, (Dispatch, EndRoute, RecourseChoice, Wait))
        state = self.state
        vehicle = decision.vehicle
        v = state.vehicles[vehicle]
        if v.awaiting_recourse is not None:
            if not isinstance(decision, RecourseChoice):
                raise InfeasibleActionError(
                    f"vehicle {vehicle} must resolve its capacity failure at node "
                    f"{v.awaiting_recourse} (a RecourseChoice)"
                )
            if decision.action not in self.recourse_options(vehicle):
                raise InfeasibleActionError(
                    f"recourse {decision.action!r} is not allowed (options: "
                    f"{', '.join(self.recourse_options(vehicle))})"
                )
            node = v.awaiting_recourse
            failure = v.awaiting_failure
            v.awaiting_recourse = None
            v.awaiting_failure = None
            if failure == "time_window":
                start = v.late_start
                v.late_start = None
                assert start is not None
                self._resolve_window(v, node, decision.action, start)
            else:
                self._resolve(v, node, decision.action)
        elif isinstance(decision, RecourseChoice):
            raise InfeasibleActionError(f"vehicle {vehicle} has no capacity failure to resolve")
        elif isinstance(decision, Wait):
            if not self.can_wait(vehicle):
                raise InfeasibleActionError(f"vehicle {vehicle} cannot wait now")
            v.time = max(v.time, state.time)
            v.waiting = True
            v.waits += 1
            if self.charge_idle:
                assert self.wait_length is not None
                self._charge(state.time, "idle", self.wait_length, v.index)
            state.queue.push(self._wake_time(vehicle), EventKind.TIMER, v.index, v.node)
        else:
            v.time = max(v.time, state.time)
            if isinstance(decision, Dispatch) and decision.via_depot:
                ok = self.via_depot_mask(vehicle)
                if not (0 <= decision.node < ok.size and ok[decision.node]):
                    raise InfeasibleActionError(
                        f"vehicle {vehicle} cannot serve {decision.node} through the depot now"
                    )
                state.request_status[decision.node] = RequestStatus.ASSIGNED  # reserved
                v.restocking = True
                v.recourse_target = decision.node
                self._travel(v, DEPOT)
                return
            mask = self.mask(vehicle)
            if isinstance(decision, EndRoute):
                if v.node != DEPOT:
                    raise InfeasibleActionError(
                        f"vehicle {vehicle} cannot retire or end its route away from the depot"
                    )
                if not mask[DEPOT]:
                    raise InfeasibleActionError(self.why_cannot_end(vehicle))
                if v.used:
                    self._end_route(v, v.time)
                else:
                    self._retire(v)
            elif decision.node == DEPOT and v.node != DEPOT and self._restock_trips:
                v.restocking = True  # back to the depot to reload; the route goes on
                v.recourse_target = None
                self._travel(v, DEPOT)
            else:
                if not 0 <= decision.node < mask.size:
                    raise InfeasibleActionError(f"node {decision.node} does not exist")
                if decision.node == DEPOT and v.node == DEPOT:
                    raise InfeasibleActionError(
                        "use EndRoute for a vehicle that stays at the depot"
                    )
                if not mask[decision.node]:
                    raise InfeasibleActionError(self._explain(vehicle, decision.node))
                self._dispatch(v, decision.node)

    def snapshot(self) -> tuple[SimState, list[Any]]:
        """Deep copy of the full state (simulator and constraints)."""
        return copy.deepcopy(self.state), copy.deepcopy(self.constraint_states)

    def restore(self, snapshot: tuple[SimState, list[Any]]) -> None:
        """Restore a snapshot taken with `snapshot` (the snapshot itself is not shared)."""
        state, constraint_states = copy.deepcopy(snapshot)
        self.state = state
        self.constraint_states = constraint_states
        self._info = self._make_info()

    def refresh_epoch(self) -> None:
        """Recompute what the current epoch offers after a fork redrew the future (no-op here)."""

    def revealed_masks(self) -> dict[str, NDArray[np.bool_]]:
        """Per uncertain source, a copy of the mask of revealed nodes."""
        return {name: mask.copy() for name, mask in self.state.revealed.items()}

    def replace_scenario(self, scenario: Scenario) -> None:
        """Continue the episode under another scenario that agrees on every revealed value.

        Used by `FleetGymEnv.fork`. Unrevealed demands are reset to the new scenario's values.
        Events already scheduled (a service in progress) keep their times.

        Raises
        ------
        ValueError
            If the new scenario contradicts a revealed value.
        """
        for name, revealed in self.state.revealed.items():
            truth = np.ravel(self._truth[name])
            if not np.array_equal(scenario[name][revealed], truth[revealed]):
                raise ValueError(f"the new scenario changes revealed values of {name!r}")
        self.scenario = scenario
        self._truth, self._forecasts = self._values(scenario)
        self._context = context_values(scenario) if scenario is not None else {}
        if self.travel_uncertain:
            self._reschedule_arrivals()
        if "demand" in self.state.revealed:
            hidden = ~self.state.revealed["demand"]
            self.state.remaining_demand[hidden] = self._truth["demand"][hidden]
        self._info = self._make_info()

    # ------------------------------------------------------------------ feasibility

    def _customer_feasibility(
        self, vehicle: int, candidates: NDArray[np.int64]
    ) -> NDArray[np.bool_]:
        ok = np.ones(candidates.shape, dtype=bool)
        for constraint, cstate in zip(self.constraints, self.constraint_states, strict=True):
            ok &= constraint.mask(cstate, self._info, vehicle, candidates)
        if self.shift_end is not None:
            _, _, end = self._info.projected(vehicle, candidates)
            ok &= end + self._info.travel_times[candidates, DEPOT] <= self.shift_end
        return ok

    def _explain(self, vehicle: int, node: int) -> str:
        status = RequestStatus(int(self.state.request_status[node]))
        if status != RequestStatus.PENDING:
            return f"node {node} cannot be visited: its request is {status.name.lower()}"
        nodes = np.array([node], dtype=np.int64)
        for constraint, cstate in zip(self.constraints, self.constraint_states, strict=True):
            if not constraint.mask(cstate, self._info, vehicle, nodes)[0]:
                return (
                    f"node {node} violates the {constraint.name} constraint for vehicle {vehicle}"
                )
        if not self._customer_feasibility(vehicle, nodes)[0]:
            return f"node {node} is past the end of the shift for vehicle {vehicle}"
        return f"a decision layer does not allow node {node} for vehicle {vehicle}"

    # ------------------------------------------------------------------ revelation

    def _reveal(self, node: int, when: Revelation, vehicle: int | None, time: float) -> None:
        state = self.state
        for name, uncertain in self.problem.spec.local_uncertainty.items():
            if name == "travel_time":  # per arc: revealed on arrival (`_arrive_uncertain`)
                continue
            if uncertain.revealed != when or state.revealed[name][node]:
                continue
            value = float(self._truth[name][node])
            state.revealed[name][node] = True
            state.known_values[name][node] = value
            self.log.append(
                "reveal", time=time, vehicle=vehicle, node=node, component=name, value=value
            )

    # ------------------------------------------------------------------ transitions

    def _dispatch(self, v: VehicleState, node: int) -> None:
        if v.route_start is None:
            v.route_start = self.shift_start if self.static_wait else v.time
            v.route = [DEPOT]
            self.state.add_cost("vehicles", 1.0, v.index)
            self.log.append("cost", time=v.time, vehicle=v.index, component="vehicles", amount=1.0)
        if node != DEPOT:
            self.state.request_status[node] = RequestStatus.ASSIGNED
            self._reveal(node, Revelation.ON_DEPARTURE, v.index, v.time)
        self._travel(v, node)

    def _travel(self, v: VehicleState, node: int) -> None:
        if v.reload_due:
            v.time += v.reload_due  # the reload happens before leaving the depot
            v.reload_due = 0.0
        distance = float(self._info.distances[v.node, node])
        travel = float(self._info.travel_times[v.node, node])
        self.log.append(
            "depart", time=v.time, vehicle=v.index, from_node=v.node, node=node, value=distance
        )
        self._charge(v.time, "distance", distance, v.index)
        arrival = v.time + travel
        if self.travel_uncertain:
            # The realized time is known on arrival: the arrival event uses it, while the
            # vehicle's known time is the expected arrival, and the time cost is charged on
            # arrival (an earlier reward would reveal it).
            v.in_transit = (v.node, float(self._truth["travel_time"][v.node, node]))
            arrival = v.time + v.in_transit[1]
        else:
            self._charge(v.time, "time", travel, v.index)
        v.distance += distance
        v.route.append(node)
        v.status = VehicleStatus.TRAVELING
        v.waits = 0
        v.node = node
        v.time = v.time + travel
        self.state.queue.push(arrival, EventKind.VEHICLE_ARRIVAL, v.index, node)

    def _charge(
        self,
        time: float,
        component: str,
        amount: float,
        vehicle: int | None = None,
        node: int | None = None,
    ) -> None:
        if amount == 0:
            return
        self.state.add_cost(component, amount, vehicle)
        where = {"node": node} if node is not None else {}
        self.log.append(
            "cost", time=time, vehicle=vehicle, component=component, amount=amount, **where
        )

    def _retire(self, v: VehicleState) -> None:
        v.status = VehicleStatus.DONE
        self.log.append("vehicle_retire", time=v.time, vehicle=v.index)

    def _end_route(self, v: VehicleState, time: float) -> None:
        assert v.route_start is not None
        self._late_return(v, time)
        self.log.append(
            "route_end", time=time, vehicle=v.index, node=DEPOT, value=time - v.route_start
        )
        duration = self.problem.spec.constraints.items.get("route_duration")
        if duration is not None and duration.model_dump()["mode"] == "soft":
            limit = float(self.problem.value("constraints.route_duration.max"))
            self._charge(time, "overtime", max(0.0, time - v.route_start - limit), v.index)
        v.status = VehicleStatus.DONE
        v.time = time

    def _process(self, event: Event) -> None:
        state = self.state
        state.time = event.time
        if self.dynamic:
            self._process_dynamic(event)
        elif event.kind == EventKind.TIMER:  # the end of a wait
            v = state.vehicles[event.vehicle]
            v.waiting = False
            v.time = event.time
        else:
            self._process_vehicle(event)

    def _process_dynamic(self, event: Event) -> None:
        state = self.state
        kind = event.kind
        if kind == EventKind.TIMER:
            v = state.vehicles[event.vehicle]
            if self.wait_length is not None:  # nothing else ends a wait: one timer per wait
                v.waiting = False
            elif v.waiting and abs(self._wake_time(v.index) - event.time) <= _TOL * max(
                1.0, event.time
            ):
                v.waiting = False
            return
        if self.wait_length is None:
            for w in state.vehicles:  # any other event wakes the waiting vehicles
                w.waiting = False
        if kind == EventKind.REQUEST_ARRIVAL:
            self._release(event.node, event.time)
        elif kind == EventKind.OVERFLOW_ARRIVAL:
            self.log.append("reject", time=event.time, component="overflow")
            self._charge(event.time, "rejected", 1.0)
        elif kind == EventKind.CANCELLATION:
            node = event.node
            status = RequestStatus(int(state.request_status[node]))
            serving = any(
                w.node == node and w.status == VehicleStatus.SERVING for w in state.vehicles
            )
            if status in (RequestStatus.PENDING, RequestStatus.ASSIGNED) and not serving:
                state.request_status[node] = RequestStatus.CANCELLED
                self.log.append("cancel", time=event.time, node=node)
                if node in state.request_queue:
                    state.request_queue.remove(node)
        elif (
            kind == EventKind.VEHICLE_ARRIVAL
            and event.node != DEPOT
            and state.request_status[event.node] == RequestStatus.CANCELLED
        ):
            v = state.vehicles[event.vehicle]
            self.log.append("arrive", time=event.time, vehicle=v.index, node=event.node)
            v.time = event.time
            v.status = VehicleStatus.IDLE
        else:
            self._process_vehicle(event)

    def _process_vehicle(self, event: Event) -> None:
        state = self.state
        v = state.vehicles[event.vehicle]
        if event.kind == EventKind.VEHICLE_ARRIVAL:
            self.log.append("arrive", time=event.time, vehicle=v.index, node=event.node)
            v.time = event.time
            if v.in_transit is not None:
                self._arrive_uncertain(v, event)
            if event.node == DEPOT:
                if v.restocking:
                    self._restock(v)
                else:
                    self._end_route(v, event.time)
                return
            self._reveal(event.node, Revelation.ON_ARRIVAL, v.index, event.time)
            nodes = np.array([event.node], dtype=np.int64)
            start = float(self._info.service_start(nodes, np.array([event.time]))[0])
            if self._window_closed(event.node, start):
                self._window_missed(v, event.node, event.time, start)
            else:
                self._charge(event.time, "waiting", start - event.time, v.index)
                v.status = VehicleStatus.SERVING
                state.queue.push(start, EventKind.SERVICE_START, v.index, event.node)
        elif event.kind == EventKind.SERVICE_START:
            self._service_start(v, event.node, event.time)
        elif event.kind == EventKind.SERVICE_END:
            self.log.append("service_end", time=event.time, vehicle=v.index, node=event.node)
            v.time = event.time
            self._reveal(event.node, Revelation.ON_COMPLETION, v.index, event.time)
            self._after_service(v, event.node, event.time)
        self._constraint_hooks(v, event)

    def _reschedule_arrivals(self) -> None:
        """Vehicles on the road arrive at the new scenario's time of their (unrevealed) arc.

        A vehicle still on the road at time ``now`` is known to need more than the elapsed time
        ``e``, so the new scenario's draw ``x`` of its arc is mapped to a draw given ``T > e``:
        ``F^-1(F(e) + F(x) (1 - F(e)))``, with ``F`` the arc's gamma distribution.
        """
        import heapq

        from scipy import stats

        queue = self.state.queue
        spec_dist = self.problem.distributions["travel_time"]
        params = spec_dist.params.model_dump()
        n = self.problem.instance.n_nodes
        for v in self.state.vehicles:
            if v.in_transit is None:
                continue
            origin, old = v.in_transit
            depart = v.time - old
            elapsed = max(0.0, self.state.time - depart)
            draw = float(self._truth["travel_time"][origin, v.node])
            if spec_dist.name == "gamma_per_distance":
                dist = stats.gamma(
                    float(params["shape"]) * float(self._info.distances[origin, v.node]),
                    scale=float(params["scale"]),
                )
                floor = float(dist.cdf(elapsed))
                new = float(dist.ppf(floor + float(dist.cdf(draw)) * (1.0 - floor)))
                if not np.isfinite(new):  # a draw at the far tail: keep the old time's ordering
                    new = max(draw, elapsed)
            else:  # rejection: the arc's law given that it takes longer than ``elapsed``
                new = self._redraw_longer(origin * n + v.node, draw, elapsed)
            self._truth["travel_time"][origin, v.node] = new
            v.in_transit = (origin, new)
            for i, e in enumerate(queue.heap):
                if e.kind == EventKind.VEHICLE_ARRIVAL and e.vehicle == v.index:
                    queue.heap[i] = dataclasses.replace(e, time=e.time - old + new)
            heapq.heapify(queue.heap)

    def _redraw_longer(self, arc: int, draw: float, elapsed: float) -> float:
        """A draw of ``arc``'s travel time given that it exceeds ``elapsed``.

        Keeps ``draw`` (the fork's own draw) if it is longer; otherwise draws again from a stream
        keyed by the scenario and the arc, so forks are reproducible.
        """
        if draw > elapsed:
            return draw
        assert self.scenario is not None
        n = self.problem.instance.n_nodes
        dist = per_arc(distributions(self.problem, self._context)["travel_time"])
        key = int.from_bytes(self.scenario.id.encode()[-8:], "little") % 2**32
        rng = np.random.default_rng([key, arc])
        for _ in range(10_000):
            value = float(dist.sample(rng, n * n)[arc])
            if value > elapsed:
                return value
        return elapsed  # practically unreachable: the arc never takes that long

    def _arrive_uncertain(self, v: VehicleState, event: Event) -> None:
        """Reveal the travel time of the arc just driven and charge it."""
        assert v.in_transit is not None
        origin, travel = v.in_transit
        v.in_transit = None
        n = self.problem.instance.n_nodes
        state = self.state
        arc = origin * n + event.node
        state.revealed["travel_time"][arc] = True
        state.known_values["travel_time"][arc] = travel
        self.log.append(
            "reveal",
            time=event.time,
            vehicle=v.index,
            node=event.node,
            from_node=origin,
            component="travel_time",
            value=travel,
        )
        self._charge(event.time, "time", travel, v.index)

    def _constraint_hooks(self, v: VehicleState, event: Event) -> None:
        for i, constraint in enumerate(self.constraints):
            constraint.update(self.constraint_states[i], event)
            for component, amount in constraint.penalty(
                self.constraint_states[i], self._info, event
            ).items():
                self._charge(event.time, component, amount, v.index)

    def _service_start(self, v: VehicleState, node: int, time: float) -> None:
        state = self.state
        remaining = float(state.remaining_demand[node])
        free = v.capacity - v.load if self.capacity_on else float("inf")
        quantity = remaining
        if remaining > free + _TOL:
            if self.recourse is None:  # pragma: no cover - excluded by _check_scope and masks
                raise InfeasibleActionError(f"capacity failure at node {node} without recourse")
            failure = CapacityFailure(v.index, node, time, remaining, free, v.capacity)
            empty = v.load <= _TOL
            quantity = free if empty or self.recourse.serve_first(failure, self._info) else 0.0
        if quantity <= 0 and remaining > 0:
            # Nothing is served now: resolve the failure at once.
            self._after_service(v, node, time)
            return
        v.load += quantity
        state.remaining_demand[node] = remaining - quantity
        if np.isnan(state.service_start[node]):
            state.service_start[node] = time
            state.served_by[node] = v.index
        self.log.append(
            "service_start", time=time, vehicle=v.index, node=node, quantity=quantity, load=v.load
        )
        if self.reward_service:
            self._charge(time, "served_demand", quantity, v.index, node)
        end = time + float(self._truth["service_time"][node])
        state.queue.push(end, EventKind.SERVICE_END, v.index, node)

    def _after_service(self, v: VehicleState, node: int, time: float) -> None:
        state = self.state
        v.time = time
        if state.remaining_demand[node] > _TOL:
            assert self.recourse is not None
            failure = CapacityFailure(
                v.index,
                node,
                time,
                float(state.remaining_demand[node]),
                v.capacity - v.load,
                v.capacity,
            )
            action = self.recourse.on_failure(failure, self._info)
            if action is None:
                v.status = VehicleStatus.IDLE
                v.awaiting_recourse = node
                return
            self._resolve(v, node, action)
            return
        state.remaining_demand[node] = 0.0
        self._complete(v, node)

    def _complete(self, v: VehicleState, node: int) -> None:
        """Customer ``node`` is fully handled; ``v`` is free there."""
        self.state.request_status[node] = RequestStatus.SERVED
        v.status = VehicleStatus.IDLE
        if self.recourse is not None and self.recourse.after_service(v.index, self._info):
            v.restocking = True
            v.recourse_target = None
            self._travel(v, DEPOT)

    def _resolve(self, v: VehicleState, node: int, action: RecourseAction) -> None:
        state = self.state
        remaining = float(state.remaining_demand[node])
        self.log.append(
            "failure",
            time=v.time,
            vehicle=v.index,
            node=node,
            quantity=remaining,
            load=v.load,
            component=action,
        )
        if action == "split":
            state.request_status[node] = RequestStatus.PENDING  # open again, for any vehicle
            v.status = VehicleStatus.IDLE
            return
        if action == "return_to_depot":
            if v.load <= _TOL:
                raise RecourseLoopError(
                    f"vehicle {v.index} would restock while empty at node {node}: the recourse "
                    "rule must serve what fits when the vehicle is empty"
                )
            v.restocking = True
            v.recourse_target = node
            self._travel(v, DEPOT)
            return
        assert self.recourse is not None
        cost = self.recourse.outsourcing_cost(node, remaining)
        self.log.append(
            "outsource", time=v.time, vehicle=v.index, node=node, quantity=remaining, amount=cost
        )
        self._charge(v.time, "outsourcing", cost, v.index, node)
        state.outsourced[node] += remaining
        state.remaining_demand[node] = 0.0
        if np.isnan(state.service_start[node]):
            state.service_start[node] = v.time
            state.served_by[node] = v.index
        self._complete(v, node)

    def _window_closed(self, node: int, start: float) -> bool:
        """A hard window that service at ``node`` would start after (``tw_hard`` only)."""
        if not self.tw_hard or node == DEPOT or self.tw_recourse is None:
            return False
        windows = self.problem.instance.time_windows
        assert windows is not None
        close = float(windows[node, 1])
        return start > close + _TOL * max(1.0, abs(close))

    def _window_missed(self, v: VehicleState, node: int, arrival: float, start: float) -> None:
        """``v`` arrived at ``node`` after its hard window closed: apply the rule."""
        assert self.tw_recourse is not None
        v.time = arrival
        remaining = float(self.state.remaining_demand[node])
        free = v.capacity - v.load if self.capacity_on else float("inf")
        failure = CapacityFailure(v.index, node, arrival, remaining, free, v.capacity)
        action = self.tw_recourse.on_failure(failure, self._info)
        if action is None:  # the policy chooses at a recourse epoch
            v.status = VehicleStatus.IDLE
            v.awaiting_recourse = node
            v.awaiting_failure = "time_window"
            v.late_start = start
            return
        self._resolve_window(v, node, action, start)

    def _resolve_window(
        self, v: VehicleState, node: int, action: RecourseAction, start: float
    ) -> None:
        state = self.state
        windows = self.problem.instance.time_windows
        assert windows is not None
        assert self.tw_recourse is not None
        late = start - float(windows[node, 1])
        self.log.append(
            "window_missed", time=v.time, vehicle=v.index, node=node, value=late, component=action
        )
        if action == "skip":  # the customer is lost for the day
            state.request_status[node] = RequestStatus.UNSERVED
            self.log.append("unserved", time=v.time, node=node)
            self._charge(v.time, "unserved", 1.0, v.index, node)
            v.status = VehicleStatus.IDLE
            return
        if action == "serve_late":
            self._charge(v.time, "lateness", late, v.index, node)
            self._charge(v.time, "waiting", start - v.time, v.index)
            v.status = VehicleStatus.SERVING
            state.queue.push(start, EventKind.SERVICE_START, v.index, node)
            return
        remaining = float(state.remaining_demand[node])
        cost = self.tw_recourse.outsourcing_cost(node, remaining)
        self.log.append(
            "outsource",
            time=v.time,
            vehicle=v.index,
            node=node,
            quantity=remaining,
            amount=cost,
            component="time_window",
        )
        self._charge(v.time, "outsourcing", cost, v.index, node)
        state.outsourced[node] += remaining
        state.remaining_demand[node] = 0.0
        if np.isnan(state.service_start[node]):
            state.service_start[node] = v.time
            state.served_by[node] = v.index
        self._complete(v, node)

    def _late_return(self, v: VehicleState, time: float) -> None:
        """Realized times brought ``v`` back after a hard limit: log and charge the excess."""
        if not self.late_returns:
            return
        assert v.route_start is not None
        spec = self.problem.spec
        excess = [0.0]
        windows = self.problem.instance.time_windows
        tw = spec.constraints.items.get("time_windows")
        if self.tw_hard and tw is not None and tw.model_dump()["depot"] == "enforce":
            assert windows is not None
            excess.append(time - float(windows[DEPOT, 1]))
        if _hard_duration(spec):
            limit = float(self.problem.value("constraints.route_duration.max"))
            excess.append(time - v.route_start - limit)
        if self.problem.shift is not None:
            excess.append(time - self.problem.shift[1])
        over = max(excess)
        if over > _TOL * max(1.0, abs(time)):
            self.log.append("late_return", time=time, vehicle=v.index, node=DEPOT, value=over)
            self._charge(time, "overtime", over, v.index)

    def _restock(self, v: VehicleState) -> None:
        v.restocking = False
        v.load = 0.0
        self.log.append("restock", time=v.time, vehicle=v.index, node=DEPOT, value=self.reload_time)
        v.reload_due = self.reload_time  # paid only if the vehicle leaves the depot again
        target = v.recourse_target
        v.recourse_target = None
        if target is not None and self.state.request_status[target] == RequestStatus.CANCELLED:
            target = None  # cancelled on the way to the depot
        if target is not None:
            self._reveal(target, Revelation.ON_DEPARTURE, v.index, v.time)
            self._travel(v, target)
        else:
            v.status = VehicleStatus.IDLE

    def _advance(self) -> Epoch | None:
        state = self.state
        while True:
            self._process_ties()
            epoch = self._next_epoch()
            if epoch is not None:
                state.active_vehicle = epoch.vehicle
                state.time = epoch.time
                state.epoch_count += 1
                return epoch
            if state.queue:
                self._process(state.queue.pop())
                continue
            if self.mode == "sequential" and self._activate_next():
                continue
            self._terminate()
            return None

    def _process_ties(self) -> None:
        """Process every arrival and cancellation of the current moment before a decision."""
        heap = self.state.queue.heap
        while heap and heap[0].kind in EXOGENOUS and heap[0].time <= self.state.time:
            self._process(self.state.queue.pop())

    def _next_epoch(self) -> Epoch | None:
        if self.state.request_queue:  # requests are decided before vehicles move
            return Epoch(self.state.time, "requests", None, self.state.request_queue[0])
        idle = sorted(
            (v for v in self.state.vehicles if v.status == VehicleStatus.IDLE and not v.waiting),
            key=lambda v: (v.time, v.index),
        )
        for v in idle:
            if v.awaiting_recourse is not None:
                return Epoch(v.time, "recourse", v.index, v.awaiting_recourse)
            if self.dynamic:
                v.time = max(v.time, self.state.time)  # idle until now: masks use the present
            if self.layers and (v.node != DEPOT or self._work_left()):
                epoch = self._layer_epoch(v.index, v.time)
                if epoch is not None:
                    return epoch
            if v.node != DEPOT:
                if self.layers and not (self.mask(v.index).any() or self.can_wait(v.index)):
                    raise PluginError(
                        f"the decision layers ({', '.join(la.name for la in self.layers)}) leave "
                        f"vehicle {v.index} no action at node {v.node}, time {v.time:g}"
                    )
                return Epoch(v.time, "routing", v.index)
            if self.dynamic:
                if self._work_left() and (self.mask(v.index).any() or self.can_wait(v.index)):
                    return Epoch(v.time, "routing", v.index)
                if v.used:
                    self._end_route(v, v.time)
                else:
                    self._retire(v)
                continue
            if self.can_wait(v.index):
                return Epoch(v.time, "routing", v.index)
            if not self.state.pending_mask().any() or not self.mask(v.index)[1:].any():
                if self.unlimited and self.state.pending_mask().any():
                    self.state.fleet_exhausted = True
                if v.used:
                    self._end_route(v, v.time)
                else:
                    self._retire(v)
                continue
            return Epoch(v.time, "routing", v.index)
        return None

    def _activate_next(self) -> bool:
        state = self.state
        if not state.pending_mask().any() or state.fleet_exhausted:
            return False
        if self.unlimited:
            v = self._new_vehicle(len(state.vehicles), 0, VehicleStatus.IDLE)
            state.vehicles.append(v)
        else:
            waiting = [v for v in state.vehicles if v.status == VehicleStatus.WAITING_TO_START]
            if not waiting:
                return False
            v = waiting[0]
            v.status = VehicleStatus.IDLE
        v.time = self.shift_start
        state.time = self.shift_start
        self._log_activation(v)
        return True

    def _log_activation(self, v: VehicleState) -> None:
        self.log.append(
            "vehicle_activate", time=v.time, vehicle=v.index, node=DEPOT, value=v.capacity
        )

    def _terminate(self) -> None:
        state = self.state
        for node in np.flatnonzero(state.pending_mask()):
            state.request_status[node] = RequestStatus.UNSERVED
            self.log.append("unserved", node=int(node))
            self._charge(state.time, "unserved", 1.0)
        state.terminated = True
        state.active_vehicle = None
        self.log.append("episode_end", time=state.time)
