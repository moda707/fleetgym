"""`PlannedRoutingSimulator`: requests arrive during the day; a routing rule drives the vehicles.

Used with the ``accept_reject`` and ``assign`` interfaces (ADR 0014). The agent decides on each
request when it is released (a ``request`` epoch); accepted requests are inserted into a vehicle's
plan by the routing rule (`fleetgym.sim.routing_rules`), and vehicles follow their plans:

* drive first: an idle vehicle with a non-empty plan leaves at once for its next stop (its
  commitment); a vehicle never changes its committed stop;
* an idle vehicle with an empty plan waits where it is (plan Q26), until a request is inserted or
  the day is over (no request can arrive any more), when it returns to the depot (or retires if it
  never left). A vehicle waiting away from the depot leaves at the latest when returning later would
  break the depot's closing time, the shift end or the route duration; its route then ends;
* vehicles driving home are not offered new requests;
* requests known at the start are decided at the start, in node order, before any vehicle moves;
  with ``dynamics.initial_requests: mandatory`` they are accepted by the routing rule instead
  (`InstanceError` if they do not fit; with ``initial_infeasible: serve_all`` they are planned
  without the closing times, an ``initial_overtime`` row is logged, and no other request can be
  accepted that day);
* with ``requests.when: on_vehicle_arrival`` a released request is held until a vehicle
  arrives at a node (or at once while a vehicle waits with nothing planned); the held requests are
  then decided one by one in release order. Requests still held when nothing else can happen are
  decided before the episode ends;
* a cancelled request is dropped from its vehicle's plan; a vehicle already driving to it arrives,
  serves nothing and continues;
* requests beyond ``max_requests`` with ``overflow: reject`` are rejected automatically when they
  arrive (``reject`` row with ``component: overflow``, one ``rejected`` cost each).
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fleetgym.errors import ConfigError, InfeasibleActionError, InstanceError, NotInScopeError
from fleetgym.eventlog import EventLog
from fleetgym.network.base import Network
from fleetgym.plugins import PluginError
from fleetgym.sim.decisions import Accept, Assign, Decision, OutsourceRequest, Reject, SetPlan
from fleetgym.sim.engine import Epoch, Simulator, Transition, instance_plans
from fleetgym.sim.events import EXOGENOUS, Event, EventKind
from fleetgym.sim.info_state import DEPOT, after_breaks
from fleetgym.sim.plan_generators import PlanGenerator, make_plan_generator
from fleetgym.sim.routing_rules import (
    Anchor,
    Insertion,
    RouteRules,
    RoutingRule,
    make_routing_rule,
    plan_feasible,
)
from fleetgym.sim.state import RequestStatus, SimState, VehicleState, VehicleStatus
from fleetgym.spec.binding import BoundProblem
from fleetgym.uncertainty.scenario import Scenario

__all__ = ["PlannedRoutingSimulator"]

_TOL = 1e-9


def _inserted(plans: list[list[int]], insertion: Insertion, node: int) -> list[int]:
    plan = list(plans[insertion.vehicle])
    plan.insert(insertion.position, node)
    return plan


class PlannedRoutingSimulator(Simulator):
    """Simulator for request decisions with built-in routing.

    The ``outsourcing`` constraint is an option here (action ``outsource``), not a feasibility rule.

    Parameters
    ----------
    problem
        The problem bound to the episode instance (see
        `fleetgym.uncertainty.scenario.episode_instance`).
    network
        Its network.
    log
        Event log to record into.
    scenario
        The episode's scenario (release, cancellation and overflow times).
    """

    supports_instance_plans = True

    option_constraints = frozenset({"outsourcing"})

    def __init__(
        self,
        problem: BoundProblem,
        network: Network,
        *,
        log: EventLog | None = None,
        scenario: Scenario | None = None,
    ) -> None:
        super().__init__(problem, network, log=log, scenario=scenario)
        instance = problem.instance
        n = instance.n_nodes
        extra = instance.extra
        self.release = np.asarray(extra.get("_release", np.full(n, self.shift_start)), dtype=float)
        if "_release" not in extra:
            self.release[: instance.n_depots] = self.shift_start
        self.cancel = np.asarray(extra.get("_cancel", np.full(n, np.inf)), dtype=float)
        self.overflow = (
            np.asarray(scenario["request.overflow"], dtype=float)
            if scenario is not None and "request.overflow" in scenario.values
            else np.zeros(0)
        )
        if scenario is not None and "request.release" in scenario.values:
            base_hash = extra.get("_base_instance_hash")
            if scenario.instance_hash != base_hash or scenario.spec_hash != problem.spec_hash:
                from fleetgym.errors import ScenarioMismatchError

                raise ScenarioMismatchError("the scenario belongs to another spec or instance")
        spec = problem.spec
        tw = spec.constraints.items.get("time_windows")
        duration = (
            float(problem.value("constraints.route_duration.max"))
            if "route_duration" in spec.constraints
            else None
        )
        self._rules: tuple[tuple[int, int], RouteRules] | None = None
        self._max_duration = duration
        self._use_windows = tw is not None
        self._hard_windows = tw is not None and tw.model_dump()["mode"] != "soft"
        rule = spec.decisions.routing_rule
        self.routing_rule: RoutingRule | None = (
            make_routing_rule(rule) if rule is not None else None
        )
        routing = spec.decisions.routing
        self.plan_generator: PlanGenerator | None = None
        self.n_candidates = 0
        if routing.action == "plan_choice":
            assert routing.generator is not None
            assert routing.candidates is not None
            self.plan_generator = make_plan_generator(routing.generator)
            self.n_candidates = routing.candidates
            if spec.dynamics is not None and spec.dynamics.initial_requests == "mandatory":
                raise NotInScopeError("mandatory initial requests with `plan_choice`")
        self.outsourcing = spec.constraints.items.get("outsourcing")
        self.state.request_status[np.isinf(self.release)] = RequestStatus.NOT_RELEASED
        late = (self.release > self.shift_start + _TOL) & np.isfinite(self.release)
        self.state.request_status[late] = RequestStatus.NOT_RELEASED
        self.state.request_status[: instance.n_depots] = RequestStatus.NOT_A_REQUEST
        self._decision_queue: list[int] = []
        self._held: list[int] = []  # released, waiting for a vehicle arrival (requests.when)
        self._timers: dict[int, float] = {}
        self.hold_requests = spec.decisions.request_epochs == "on_vehicle_arrival"
        self.mandatory_initial = (
            spec.dynamics is not None and spec.dynamics.initial_requests == "mandatory"
        )
        self.serve_all_initial = (
            spec.dynamics is not None and spec.dynamics.initial_infeasible == "serve_all"
        )
        self.initial_overtime = False  # mandatory requests exceed the time limits: no accepts

    @property
    def rules(self) -> RouteRules:
        """Feasibility rules of a plan, from what is known now."""
        info = self._info
        key = (id(info), self.state.releases)
        if self._rules is not None and self._rules[0] == key:
            return self._rules[1]
        rules = RouteRules(
            distances=info.distances,
            travel_times=info.travel_times,
            demands=info.demands,
            service_times=info.service_times,
            time_windows=info.time_windows if self._use_windows else None,
            hard_windows=self._hard_windows,
            capacity_on=self.capacity_on,
            max_duration=self._max_duration,
            shift_end=self.shift_end,
            breaks=self.timing.breaks,
        )
        self._rules = (key, rules)
        return rules

    # ------------------------------------------------------------------ scope

    def _check_scope(self) -> None:
        spec = self.problem.spec
        fleet = spec.fleet
        windows = spec.constraints.items.get("time_windows")
        if windows is not None and windows.model_dump()["depot"] == "ignore":
            raise NotInScopeError(
                "`time_windows.depot: ignore` is not supported with accept_reject/assign"
            )
        duration = spec.constraints.items.get("route_duration")
        if duration is not None and duration.model_dump()["mode"] == "soft":
            raise NotInScopeError(
                "a soft route-duration limit is not supported with accept_reject/assign in this "
                "version"
            )
        if fleet.multi_trip or fleet.reload_time is not None or fleet.end_route != "anytime":
            raise NotInScopeError(
                "fleet.multi_trip, fleet.reload_time and fleet.end_route are not supported with "
                "accept_reject/assign (planned routing) in this version"
            )
        if spec.uncertainty:
            raise NotInScopeError(
                "uncertain values with a routing rule (insertion, plan_choice, dispatch): the rule "
                "plans with known demands and times (ADR 0039)"
            )
        if spec.recourse.rules:
            raise NotInScopeError("recourse needs the next_node interface in this version")
        if spec.fleet.sizing == "unlimited":
            raise ConfigError(
                f"interface {spec.decisions.interface!r} needs a fixed or limited fleet",
                source=spec.source,
                key_path="fleet.sizing",
            )
        tw = spec.constraints.items.get("time_windows")
        if tw is not None and tw.model_dump()["waiting"] != "allowed":
            raise NotInScopeError("planned routing needs `time_windows.waiting: allowed`")
        if "rejected" not in spec.objective.components() and "outsourcing" not in spec.constraints:
            raise ConfigError(
                "requests can be rejected; give the objective a `rejected` weight",
                source=spec.source,
                key_path="objective",
            )
        if any(vt.fixed_cost for vt in self.problem.vehicle_types):
            raise NotInScopeError("vehicle fixed costs arrive with heterogeneous fleets")

    def _initial_state(self) -> SimState:
        state = super()._initial_state()
        for v in state.vehicles:
            v.status = VehicleStatus.IDLE
        return state

    # ------------------------------------------------------------------ public API

    def start(self) -> Epoch | None:
        """Start the episode, release the initial requests and run to the first epoch."""
        self.constraint_states = [c.init_state(self._info) for c in self.constraints]
        self.log.append("episode_start", time=self.state.time)
        for v in self.state.vehicles:
            self._log_activation(v)
        queue = self.state.queue
        depots = self.problem.instance.n_depots
        for node in range(depots, self.release.size):
            t = float(self.release[node])
            if np.isfinite(t) and t > self.shift_start + _TOL:
                queue.push(t, EventKind.REQUEST_ARRIVAL, -1, node)
            elif np.isfinite(t):
                self._release(node, t, initial=True)
            if np.isfinite(self.cancel[node]):
                queue.push(float(self.cancel[node]), EventKind.CANCELLATION, -1, node)
        for k, t in enumerate(self.overflow):
            queue.push(float(t), EventKind.OVERFLOW_ARRIVAL, -1, k)
        self._start_instance_plans()
        if self.mandatory_initial:
            initial, self._decision_queue = self._decision_queue, []
            unfit = self._first_unfit(initial, self.rules)
            if unfit is not None and not self.serve_all_initial:
                raise InstanceError(
                    f"instance {self.problem.instance.name!r}: request {unfit} is known at "
                    "the start and must be served (`initial_requests: mandatory`), but the "
                    "routing rule finds no feasible insertion for it"
                )
            rules = self.rules
            if unfit is not None:  # serve them all anyway, late; accept nothing else today
                rules = self._relaxed_rules()
                still = self._first_unfit(initial, rules)
                if still is not None:
                    raise InstanceError(
                        f"instance {self.problem.instance.name!r}: request {still} is known at "
                        "the start and must be served, but it does not fit even without time "
                        "limits (`initial_infeasible: serve_all` relaxes only time limits)"
                    )
                self.initial_overtime = True
                self.log.append("initial_overtime", time=self.state.time, node=unfit)
            for node in initial:
                accepted = self._accept(node, None, rules=rules)
                assert accepted, "the dry run found an insertion"
        return self._advance()

    def _start_instance_plans(self) -> None:
        """Accept the customers the instance plans and start each vehicle on its plan (M19b).

        The plans are checked like a submitted plan (`plan_feasible` from each vehicle's start);
        an infeasible plan raises `InstanceError`. They are logged as ``accept`` and ``plan``
        rows, which the validator checks against the instance.
        """
        plans = instance_plans(self.problem.instance)
        if plans is None:
            return
        state = self.state
        name = self.problem.instance.name
        if len(plans) > len(state.vehicles):
            raise InstanceError(
                f"instance {name!r} plans vehicle {len(plans) - 1}; the fleet has "
                f"{len(state.vehicles)} vehicles"
            )
        planned = {n for route in plans for n in route}
        unknown = sorted(n for n in planned if state.request_status[n] != RequestStatus.PENDING)
        if unknown:
            raise InstanceError(f"instance {name!r} plans nodes {unknown} not known at the start")
        for v, route in zip(state.vehicles, plans, strict=False):
            if route and not plan_feasible(self.rules, self._anchor(v), route):
                raise InstanceError(
                    f"instance {name!r}: the plan {route} of vehicle {v.index} is infeasible"
                )
        self._decision_queue = [n for n in self._decision_queue if n not in planned]
        now = state.time
        for v, route in zip(state.vehicles, plans, strict=False):
            for position, node in enumerate(route):
                state.request_status[node] = RequestStatus.ASSIGNED
                self.log.append(
                    "accept", time=now, node=node, vehicle=v.index, value=0.0, action=position
                )
            if route:
                v.plan = list(route)
                self.log.append("plan", time=now, vehicle=v.index)
                for position, node in enumerate(route):
                    self.log.append("plan", time=now, vehicle=v.index, node=node, action=position)

    def accept_options(self, node: int) -> tuple[bool, bool]:
        """Whether request ``node`` can be accepted (a feasible insertion exists) and outsourced."""
        if self.initial_overtime:
            return False, self.outsourcing is not None
        return self.insertion(node) is not None, self.outsourcing is not None

    def insertion(
        self,
        node: int,
        vehicle: int | None = None,
        *,
        rules: RouteRules | None = None,
        plans: list[list[int]] | None = None,
    ) -> Insertion | None:
        """The routing rule's insertion of ``node`` (into ``vehicle`` only, if given)."""
        if self.routing_rule is None:
            raise InfeasibleActionError("this spec routes by plan choice, not by a routing rule")
        anchors = [self._anchor(v) for v in self.state.vehicles]
        if plans is None:
            plans = [v.plan for v in self.state.vehicles]
        active = self._active_vehicles()
        vehicles = active if vehicle is None else [vehicle] if vehicle in active else []
        rules = rules or self.rules
        found = self.routing_rule.insert(self.info, rules, anchors, plans, node, vehicles)
        if found is not None and not (
            found.vehicle in vehicles
            and 0 <= found.position <= len(plans[found.vehicle])
            and plan_feasible(rules, anchors[found.vehicle], _inserted(plans, found, node))
        ):
            raise PluginError(
                f"routing rule {self.routing_rule.name!r} returned an infeasible insertion "
                f"{found} of node {node}"
            )
        return found

    def _active_vehicles(self) -> list[int]:
        """Vehicles that may take new stops (not done, not driving home)."""
        return [
            v.index
            for v in self.state.vehicles
            if v.status != VehicleStatus.DONE
            and not (v.status == VehicleStatus.TRAVELING and v.node == DEPOT)
        ]

    def _propose(self, node: int) -> list[tuple[tuple[int, ...], ...]]:
        """The generator's candidate plans for request ``node``, each checked like a plan."""
        generator = self.plan_generator
        assert generator is not None
        state = self.state
        anchors = [self._anchor(v) for v in state.vehicles]
        plans = [list(v.plan) for v in state.vehicles]
        rng = np.random.default_rng([state.epoch_count, node])  # the same in forks
        proposed = generator.propose(
            self.info,
            self.rules,
            anchors,
            plans,
            node,
            self._active_vehicles(),
            self.n_candidates,
            rng,
        )
        if len(proposed) > self.n_candidates:
            raise PluginError(
                f"plan generator {generator.name!r} proposed {len(proposed)} plans; "
                f"`candidates` is {self.n_candidates}"
            )
        out = []
        for candidate in proposed:
            routes = [[int(n) for n in route] for route in candidate]
            if node not in {n for route in routes for n in route}:
                raise PluginError(
                    f"plan generator {generator.name!r} proposed a plan without request {node}"
                )
            try:
                self._check_plan(routes, node)
            except InfeasibleActionError as error:
                raise PluginError(
                    f"plan generator {generator.name!r} proposed an invalid plan: {error}"
                ) from error
            out.append(tuple(tuple(route) for route in routes))
        return out

    def _first_unfit(self, nodes: list[int], rules: RouteRules) -> int | None:
        """Dry run: insert ``nodes`` in order into copies of the plans; the first that fails."""
        plans = [list(v.plan) for v in self.state.vehicles]
        for node in nodes:
            insertion = self.insertion(node, rules=rules, plans=plans)
            if insertion is None:
                return node
            plans[insertion.vehicle].insert(insertion.position, node)
        return None

    def _relaxed_rules(self) -> RouteRules:
        """The routing rules without closing times, shift end or duration limit."""
        tw = self.rules.time_windows
        opens = None
        if tw is not None:
            opens = tw.copy()
            opens[:, 1] = np.inf
        return dataclasses.replace(
            self.rules, time_windows=opens, max_duration=None, shift_end=None
        )

    def mask(self, vehicle: int) -> NDArray[np.bool_]:
        """Not used with planned routing (decisions are about requests)."""
        raise InfeasibleActionError("planned routing has no vehicle decisions")

    def apply(self, decision: Decision) -> Transition:
        """Apply a request decision and run to the next epoch.

        Raises
        ------
        InfeasibleActionError
            If the decision is not about the current request or is not allowed.
        """
        state = self.state
        if state.terminated:
            raise InfeasibleActionError("the episode has ended")
        if isinstance(decision, SetPlan):
            return self._apply_plan(decision)
        if not isinstance(decision, (Accept, Assign, Reject, OutsourceRequest)):
            raise InfeasibleActionError(
                f"{type(decision).__name__} is a vehicle decision; this simulator decides on "
                "requests"
            )
        if not self._decision_queue or decision.node != self._decision_queue[0]:
            current = self._decision_queue[0] if self._decision_queue else None
            raise InfeasibleActionError(
                f"request {decision.node} has no pending decision (current: {current})"
            )
        node = self._decision_queue.pop(0)
        now = state.time
        if isinstance(decision, Reject):
            self._reject(node, now, "decision")
        elif isinstance(decision, OutsourceRequest):
            if self.outsourcing is None:
                raise InfeasibleActionError("this spec has no outsourcing")
            cost = self._outsourcing_cost(node)
            state.request_status[node] = RequestStatus.OUTSOURCED
            quantity = float(self._truth["demand"][node])
            self.log.append(
                "outsource",
                time=now,
                node=node,
                quantity=quantity,
                amount=cost,
                component="request",
            )
            self._charge(now, "outsourcing", cost, node=node)
        else:
            vehicle = decision.vehicle if isinstance(decision, Assign) else None
            if vehicle is not None and not 0 <= vehicle < len(state.vehicles):
                raise InfeasibleActionError(f"vehicle {vehicle} does not exist")
            if not self._accept(node, vehicle):
                where = "" if vehicle is None else f" into vehicle {vehicle}"
                raise InfeasibleActionError(f"request {node} has no feasible insertion{where}")
        state.active_vehicle = None
        epoch = self._advance()
        costs, vehicle_costs = self.take_costs()
        return Transition(epoch=epoch, costs=costs, vehicle_costs=vehicle_costs)

    def _apply_plan(self, decision: SetPlan) -> Transition:
        """Replace every tentative plan; accept the current request if the plan has it."""
        state = self.state
        if not self._decision_queue:
            raise InfeasibleActionError("a plan is submitted at a request epoch")
        node = self._decision_queue[0]
        routes = [[int(n) for n in route] for route in decision.routes]
        self._check_plan(routes, node)
        self._decision_queue.pop(0)
        now = state.time
        owner = {n: v for v, route in enumerate(routes) for n in route}
        if node in owner:
            v = owner[node]
            state.request_status[node] = RequestStatus.ASSIGNED
            self.log.append(
                "accept", time=now, node=node, vehicle=v, value=0.0, action=routes[v].index(node)
            )
        else:
            self._reject(node, now, "decision")
        for v, route in zip(state.vehicles, routes, strict=True):
            if v.plan == route:
                continue
            v.plan = route
            self.log.append("plan", time=now, vehicle=v.index)
            for position, n in enumerate(route):
                self.log.append("plan", time=now, vehicle=v.index, node=n, action=position)
        state.active_vehicle = None
        epoch = self._advance()
        costs, vehicle_costs = self.take_costs()
        return Transition(epoch=epoch, costs=costs, vehicle_costs=vehicle_costs)

    def refresh_epoch(self) -> None:
        """Propose the candidate plans again (``plan_choice``): a fork must not inherit them."""
        if self.plan_generator is not None and self._decision_queue:
            self.state.candidates = self._propose(self._decision_queue[0])

    def check_plan(self, plan: SetPlan) -> None:
        """Raise `InfeasibleActionError` if ``plan`` cannot be applied now (see `_check_plan`)."""
        if not self._decision_queue:
            raise InfeasibleActionError("a plan is submitted at a request epoch")
        routes = [[int(n) for n in route] for route in plan.routes]
        self._check_plan(routes, self._decision_queue[0])

    def _check_plan(self, routes: list[list[int]], node: int) -> None:
        """Raise `InfeasibleActionError` naming the first condition a submitted plan breaks."""
        state = self.state
        if len(routes) != len(state.vehicles):
            raise InfeasibleActionError(
                f"the plan has {len(routes)} routes for {len(state.vehicles)} vehicles"
            )
        flat = [n for route in routes for n in route]
        if len(set(flat)) != len(flat):
            raise InfeasibleActionError("the plan visits a request twice")
        before = {n: v.index for v in state.vehicles for n in v.plan}
        missing = sorted(set(before) - set(flat))
        if missing:
            raise InfeasibleActionError(f"the plan drops accepted requests {missing}")
        extra = sorted(set(flat) - set(before) - {node})
        if extra:
            raise InfeasibleActionError(
                f"the plan has stops {extra} that are not accepted requests"
            )
        if node in flat and self.initial_overtime:
            raise InfeasibleActionError("no request can be accepted today (initial overtime)")
        vehicle_bound = self.problem.spec.decisions.commitment == "vehicle"
        rules = self._relaxed_rules() if self.initial_overtime else self.rules
        for v, route in zip(state.vehicles, routes, strict=True):
            if not route:
                continue
            if v.status == VehicleStatus.DONE or (
                v.status == VehicleStatus.TRAVELING and v.node == DEPOT
            ):
                raise InfeasibleActionError(f"vehicle {v.index} has ended its day")
            moved = [n for n in route if before.get(n, v.index) != v.index]
            if vehicle_bound and moved:
                raise InfeasibleActionError(
                    f"requests {moved} are committed to other vehicles (`commitment: vehicle`)"
                )
            if not plan_feasible(rules, self._anchor(v), route):
                raise InfeasibleActionError(f"vehicle {v.index}'s route {route} is infeasible")

    # ------------------------------------------------------------------ internals

    def _accept(self, node: int, vehicle: int | None, *, rules: RouteRules | None = None) -> bool:
        """Insert ``node`` where the routing rule says; False if no insertion is feasible."""
        if self.initial_overtime and rules is None:
            return False
        insertion = self.insertion(node, vehicle, rules=rules)
        if insertion is None:
            return False
        state = self.state
        state.vehicles[insertion.vehicle].plan.insert(insertion.position, node)
        state.request_status[node] = RequestStatus.ASSIGNED
        self.log.append(
            "accept",
            time=state.time,
            node=node,
            vehicle=insertion.vehicle,
            value=insertion.cost,
            action=insertion.position,
        )
        return True

    def _outsourcing_cost(self, node: int) -> float:
        value = np.asarray(self.problem.value("constraints.outsourcing.value"), dtype=float)
        if value.ndim == 0:
            return float(value)
        if node >= value.size:
            raise ConfigError(
                "outsourcing costs from the instance cover only its own customers; give a number "
                "for dynamic requests",
                source=self.problem.spec.source,
                key_path="constraints.outsourcing.value",
            )
        return float(value[node])

    def _anchor(self, v: VehicleState) -> Anchor:
        now = self.state.time
        if v.status in (VehicleStatus.TRAVELING, VehicleStatus.SERVING):
            node = v.node
            arrival = v.time  # arrival time (traveling) or arrival at the node (serving)
            load = v.load
            # The load includes the node's demand from the start of its service on.
            started = not np.isnan(self.state.service_start[node])
            if v.status == VehicleStatus.TRAVELING or not started:
                cancelled = self.state.request_status[node] == RequestStatus.CANCELLED
                if node != DEPOT and not cancelled:
                    load += float(self._truth["demand"][node])
            end = self._projected_end(v, node, arrival)
            return Anchor(node, end, load, v.route_start, v.capacity)
        return Anchor(v.node, max(v.time, now), v.load, v.route_start, v.capacity)

    def _projected_end(self, v: VehicleState, node: int, arrival: float) -> float:
        """When ``v`` is free at its committed ``node`` (arrival or service in progress)."""
        if node == DEPOT or self.state.request_status[node] == RequestStatus.CANCELLED:
            return arrival
        if v.status == VehicleStatus.SERVING:
            pending = [e for e in self.state.queue.heap if e.vehicle == v.index]
            if pending:
                last = max(pending, key=lambda e: (e.time, e.priority))
                if last.kind == EventKind.SERVICE_END:
                    return last.time
                if last.kind == EventKind.SERVICE_START:
                    return last.time + float(self._truth["service_time"][node])
        start = arrival
        tw = self.rules.time_windows
        if tw is not None:
            start = after_breaks(max(start, float(tw[node, 0])), self.timing.breaks)
        return start + float(self._truth["service_time"][node])

    def _release(self, node: int, time: float, *, initial: bool = False) -> None:
        self.state.request_status[node] = RequestStatus.PENDING
        self.state.releases += 1
        self.log.append("request", time=time, node=node)
        if self.hold_requests and not initial:
            self._held.append(node)
        else:
            self._decision_queue.append(node)

    def _vehicle_waiting(self) -> bool:
        """A vehicle is idle with nothing planned (it could act on a request now)."""
        return any(v.status == VehicleStatus.IDLE and not v.plan for v in self.state.vehicles)

    def _decide_held(self) -> None:
        """Move the held requests, in release order, to the decision queue."""
        self._decision_queue.extend(self._held)
        self._held = []

    def _reject(self, node: int | None, time: float, why: str) -> None:
        where = {"node": node} if node is not None else {}
        self.log.append("reject", time=time, component=why, **where)
        if node is not None:
            self.state.request_status[node] = RequestStatus.REJECTED
        self._charge(time, "rejected", 1.0, **({"node": node} if node is not None else {}))

    def _process(self, event: Event) -> None:
        state = self.state
        if event.kind == EventKind.REQUEST_ARRIVAL:
            state.time = event.time
            self._release(event.node, event.time)
            return
        if event.kind == EventKind.TIMER:
            state.time = event.time
            if self._timers.get(event.vehicle) == event.time:
                del self._timers[event.vehicle]
            return
        if event.kind == EventKind.OVERFLOW_ARRIVAL:
            state.time = event.time
            self._reject(None, event.time, "overflow")
            return
        if event.kind == EventKind.CANCELLATION:
            state.time = event.time
            node = event.node
            status = RequestStatus(int(state.request_status[node]))
            if status in (RequestStatus.ASSIGNED, RequestStatus.PENDING):
                serving = any(
                    v.node == node and v.status == VehicleStatus.SERVING for v in state.vehicles
                )
                if serving:
                    return  # service already under way: too late to cancel
                state.request_status[node] = RequestStatus.CANCELLED
                self.log.append("cancel", time=event.time, node=node)
                for v in state.vehicles:
                    if node in v.plan:
                        v.plan.remove(node)
                if node in self._decision_queue:
                    self._decision_queue.remove(node)
                if node in self._held:
                    self._held.remove(node)
            return
        if (
            event.kind == EventKind.VEHICLE_ARRIVAL
            and event.node != DEPOT
            and state.request_status[event.node] == RequestStatus.CANCELLED
        ):
            v = state.vehicles[event.vehicle]
            state.time = event.time
            self.log.append("arrive", time=event.time, vehicle=v.index, node=event.node)
            v.time = event.time
            v.status = VehicleStatus.IDLE
            return
        super()._process(event)

    def _complete(self, v: VehicleState, node: int) -> None:
        self.state.request_status[node] = RequestStatus.SERVED
        v.status = VehicleStatus.IDLE

    def _latest_departure(self, v: VehicleState) -> float:
        """Latest time ``v`` can leave its node for the depot without breaking a hard limit."""
        travel = float(self._info.travel_times[v.node, DEPOT])
        limits = [np.inf]
        tw = self.rules.time_windows
        if tw is not None and self.rules.hard_windows:
            limits.append(float(tw[DEPOT, 1]) - travel)
        if self.rules.shift_end is not None:
            limits.append(self.rules.shift_end - travel)
        if self.rules.max_duration is not None and v.route_start is not None:
            limits.append(v.route_start + self.rules.max_duration - travel)
        return float(min(limits))

    def _day_over(self) -> bool:
        """No request can arrive or wait for a decision any more."""
        if self._decision_queue or self._held:
            return False
        return not any(
            e.kind in (EventKind.REQUEST_ARRIVAL, EventKind.OVERFLOW_ARRIVAL)
            for e in self.state.queue.heap
        )

    def _move_idle_vehicles(self) -> bool:
        """Drive first: send idle vehicles to their next stop; send them home when the day is over.

        Returns True if any vehicle moved or ended its day.
        """
        state = self.state
        moved = False
        day_over = self._day_over()
        for v in sorted(state.vehicles, key=lambda v: v.index):
            if v.status != VehicleStatus.IDLE:
                continue
            if v.plan:
                leave = self._departure(v)
                if state.time < leave - _TOL:  # wait first: the plan stays open until then
                    self._wake(v, leave)
                    continue
                target = v.plan.pop(0)
                v.time = max(v.time, state.time)
                if v.route_start is None:
                    v.route_start = v.time
                    v.route = [DEPOT]
                    state.add_cost("vehicles", 1.0, v.index)
                    self.log.append(
                        "cost", time=v.time, vehicle=v.index, component="vehicles", amount=1.0
                    )
                self._travel(v, target)
                moved = True
            elif day_over:
                if v.node == DEPOT and not v.used:
                    self._retire(v)
                elif v.node == DEPOT:
                    self._end_route(v, v.time)
                else:
                    v.time = max(v.time, state.time)
                    self._travel(v, DEPOT)
                moved = True
            elif v.node != DEPOT:
                latest = self._latest_departure(v)
                if state.time >= latest - _TOL:
                    v.time = max(v.time, state.time)
                    self._travel(v, DEPOT)
                    moved = True
                elif np.isfinite(latest):
                    self._wake(v, latest)
        return moved

    def _wake(self, v: VehicleState, time: float) -> None:
        """Look at the idle vehicle ``v`` again at ``time``."""
        if self._timers.get(v.index) != time:
            self.state.queue.push(time, EventKind.TIMER, v.index, v.node)
            self._timers[v.index] = time

    def _departure(self, v: VehicleState) -> float:
        """When ``v`` leaves for its next stop: now, or just in time for service (wait first)."""
        now = self.state.time
        if self.problem.spec.decisions.routing.departure != "wait_first":
            return now
        travel = float(self._info.travel_times[v.node, v.plan[0]])
        arrival = np.array([now + travel])
        start = self._info.service_start(np.array([v.plan[0]], dtype=np.int64), arrival)
        return float(start[0]) - travel

    def _advance(self) -> Epoch | None:
        state = self.state
        while True:
            if self._decision_queue:
                node = self._decision_queue[0]
                state.epoch_count += 1
                if self.plan_generator is not None:
                    state.candidates = self._propose(node)
                return Epoch(state.time, "requests", None, node)
            if self._move_idle_vehicles():
                continue
            if state.queue:
                event = state.queue.pop()
                self._process(event)
                if self._held and (
                    event.kind == EventKind.VEHICLE_ARRIVAL or self._vehicle_waiting()
                ):
                    self._decide_held()
                continue
            if self._held:  # no vehicle will arrive any more: decide now
                self._decide_held()
                continue
            self._terminate_planned()
            return None

    def _terminate_planned(self) -> None:
        state = self.state
        status = state.request_status
        for node in np.flatnonzero(
            (status == RequestStatus.ASSIGNED) | (status == RequestStatus.PENDING)
        ):
            status[node] = RequestStatus.UNSERVED
            self.log.append("unserved", node=int(node))
            self._charge(state.time, "unserved", 1.0)
        state.terminated = True
        state.active_vehicle = None
        self.log.append("episode_end", time=state.time)

    def reschedule_exogenous(self, now: float) -> None:
        """Replace future arrival, overflow and cancellation events with this scenario's.

        Used after restoring a snapshot into a simulator with a redrawn future (a fork). The demand
        still to deliver of requests not released yet is reset to the new scenario's.
        """
        import heapq

        queue = self.state.queue
        queue.heap = [e for e in queue.heap if e.kind not in EXOGENOUS]
        heapq.heapify(queue.heap)
        status = self.state.request_status
        future = status == RequestStatus.NOT_RELEASED
        self.state.remaining_demand[future] = self._truth["demand"][future]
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
            if live and np.isfinite(c) and c > now:
                queue.push(c, EventKind.CANCELLATION, -1, node)
        for k, t in enumerate(self.overflow):
            if t > now:
                queue.push(float(t), EventKind.OVERFLOW_ARRIVAL, -1, k)

    def snapshot(self) -> tuple[SimState, list[Any]]:
        """Deep copy of the state (the pending decisions are stored with it)."""
        state, cstates = super().snapshot()
        return state, [
            *cstates,
            (
                list(self._decision_queue),
                dict(self._timers),
                list(self._held),
                self.initial_overtime,
            ),
        ]

    def restore(self, snapshot: tuple[SimState, list[Any]]) -> None:
        """Restore a snapshot taken with `snapshot`."""
        state, cstates = snapshot
        super().restore((state, cstates[:-1]))
        queue, timers, held, overtime = cstates[-1]
        self.initial_overtime = overtime
        self._decision_queue = list(queue)
        self._timers = dict(timers)
        self._held = list(held)
