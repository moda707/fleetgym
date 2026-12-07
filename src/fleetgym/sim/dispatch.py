"""`DispatchSimulator`: periodic dispatching of pending requests (ADR 0028, M18e).

``routing: {decide: dispatch, by: agent, when: periodic, period: P, builder: {rule: ...}}`` with
``commitment: route`` (the EURO-NeurIPS dynamic setting, cross-checked against the official
environment in M23). Every released request must be served; nobody decides on requests.

* Epochs are at ``shift start + k * period`` before the end of the arrival window, plus one at its
  end (the final epoch). An epoch with no pending request is skipped.
* At an epoch the agent chooses which pending requests leave now. A request **must go** when a
  direct depot round trip leaving at the next epoch could not serve it (or at the final epoch);
  a request that even a direct trip leaving now cannot serve can no longer be dispatched (it ends
  unserved).
* The builder (a routing rule) inserts the dispatched requests, in node order, into new routes
  leaving the depot now; a request no route takes opens a new route. Each route is a new vehicle
  (``fleet.sizing: unlimited``), committed in full: it drives its route and ends at the depot.
* ``step_plan(SetPlan(routes))`` submits the new routes directly: they must hold every must-go
  request and only dispatchable ones, each route feasible from the depot now.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from fleetgym.errors import ConfigError, InfeasibleActionError, NotInScopeError
from fleetgym.eventlog import EventLog
from fleetgym.network.base import Network
from fleetgym.sim.decisions import Decision, DispatchRequests, SetPlan
from fleetgym.sim.engine import Epoch, Transition
from fleetgym.sim.events import Event, EventKind
from fleetgym.sim.info_state import DEPOT
from fleetgym.sim.planned import PlannedRoutingSimulator
from fleetgym.sim.routing_rules import Anchor, make_routing_rule, plan_feasible
from fleetgym.sim.state import RequestStatus, VehicleStatus
from fleetgym.spec.binding import BoundProblem
from fleetgym.uncertainty.requests import arrival_window
from fleetgym.uncertainty.scenario import Scenario

__all__ = ["DispatchSimulator"]

_TOL = 1e-9


class DispatchSimulator(PlannedRoutingSimulator):
    """Periodic dispatch epochs; dispatched requests leave on new, committed routes."""

    supports_instance_plans = False

    def __init__(
        self,
        problem: BoundProblem,
        network: Network,
        *,
        log: EventLog | None = None,
        scenario: Scenario | None = None,
    ) -> None:
        self._due = False  # a dispatch decision is pending
        super().__init__(problem, network, log=log, scenario=scenario)
        decisions = problem.spec.decisions
        assert decisions.period is not None
        assert decisions.routing.builder is not None
        self.builder = make_routing_rule(decisions.routing.builder)
        self.period = float(decisions.period)
        start, end = arrival_window(problem)
        self.epoch_times = [*(float(t) for t in np.arange(start, end - _TOL, self.period)), end]

    # ------------------------------------------------------------------ scope

    def _check_scope(self) -> None:
        spec = self.problem.spec
        if spec.dynamics is None:
            raise ConfigError(
                "`routing.decide: dispatch` needs `dynamics`",
                source=spec.source,
                key_path="dynamics",
            )
        if spec.fleet.sizing != "unlimited":
            raise NotInScopeError(
                "dispatch with a fixed or limited fleet (each route is a vehicle)"
            )
        if spec.dynamics.initial_requests == "mandatory":
            raise NotInScopeError("mandatory initial requests with dispatch")
        if spec.uncertainty or spec.recourse.rules:
            raise NotInScopeError("uncertain parameters or recourse with dispatch")
        if spec.fleet.multi_trip or spec.fleet.reload_time is not None:
            raise NotInScopeError("multi-trip routes or reload times with dispatch")
        if "outsourcing" in spec.constraints:
            raise NotInScopeError("outsourcing with dispatch")
        tw = spec.constraints.items.get("time_windows")
        if tw is not None and tw.model_dump()["waiting"] != "allowed":
            raise NotInScopeError("dispatch needs `time_windows.waiting: allowed`")

    # ------------------------------------------------------------------ public API

    def start(self) -> Epoch | None:
        """Release the initial requests, schedule the epochs and run to the first epoch."""
        self.constraint_states = [c.init_state(self._info) for c in self.constraints]
        self.log.append("episode_start", time=self.state.time)
        queue = self.state.queue
        for node in range(self.problem.instance.n_depots, self.release.size):
            t = float(self.release[node])
            if np.isfinite(t) and t > self.shift_start + _TOL:
                queue.push(t, EventKind.REQUEST_ARRIVAL, -1, node)
            elif np.isfinite(t):
                self._release(node, t)
            if np.isfinite(self.cancel[node]):
                queue.push(float(self.cancel[node]), EventKind.CANCELLATION, -1, node)
        for k, t in enumerate(self.overflow):
            queue.push(float(t), EventKind.OVERFLOW_ARRIVAL, -1, k)
        for k, t in enumerate(self.epoch_times):
            queue.push(t, EventKind.TIMER, -1, k)  # node = epoch index
        self._due = False
        return self._advance()

    def is_final(self) -> bool:
        """Whether the current epoch is the last one."""
        return self.state.time >= self.epoch_times[-1] - _TOL

    def dispatch_options(self) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
        """Per node: may it leave now, and must it leave now."""
        n = self.problem.instance.n_nodes
        can = np.zeros(n, dtype=bool)
        must = np.zeros(n, dtype=bool)
        now = self.state.time
        final = self.is_final()
        later = [t for t in self.epoch_times if t > now + _TOL]
        nxt = later[0] if later else None
        for node in np.flatnonzero(self.state.pending_mask()):
            node = int(node)
            if not plan_feasible(self.rules, self._depot_anchor(now), [node]):
                continue  # even a direct trip now cannot serve it
            can[node] = True
            must[node] = (
                final
                or nxt is None
                or not plan_feasible(self.rules, self._depot_anchor(nxt), [node])
            )
        return can, must

    def apply(self, decision: Decision) -> Transition:
        """Dispatch the chosen requests (`DispatchRequests`) or the given routes (`SetPlan`)."""
        state = self.state
        if state.terminated:
            raise InfeasibleActionError("the episode has ended")
        if not self._due:
            raise InfeasibleActionError("dispatch decisions are taken at dispatch epochs")
        if isinstance(decision, SetPlan):
            self.check_plan(decision)
            routes = [[int(n) for n in route] for route in decision.routes if route]
        elif isinstance(decision, DispatchRequests):
            routes = self._build_routes(self._checked_nodes(decision.nodes))
        else:
            raise InfeasibleActionError(f"{type(decision).__name__} is not a dispatch decision")
        self._due = False
        now = state.time
        for route in routes:
            v = self._new_vehicle(len(state.vehicles), 0, VehicleStatus.IDLE)
            v.time = now
            state.vehicles.append(v)
            self._log_activation(v)
            self.log.append("plan", time=now, vehicle=v.index)
            for position, node in enumerate(route):
                state.request_status[node] = RequestStatus.ASSIGNED
                self.log.append(
                    "accept", time=now, node=node, vehicle=v.index, value=0.0, action=position
                )
                self.log.append("plan", time=now, vehicle=v.index, node=node, action=position)
            v.plan = list(route)
        state.active_vehicle = None
        epoch = self._advance()
        costs, vehicle_costs = self.take_costs()
        return Transition(epoch=epoch, costs=costs, vehicle_costs=vehicle_costs)

    def check_plan(self, plan: SetPlan) -> None:
        """Raise `InfeasibleActionError` if ``plan`` (the new routes) cannot be dispatched now."""
        if not self._due:
            raise InfeasibleActionError("dispatch plans are submitted at dispatch epochs")
        routes = [[int(n) for n in route] for route in plan.routes if route]
        flat = [n for route in routes for n in route]
        if len(set(flat)) != len(flat):
            raise InfeasibleActionError("the plan dispatches a request twice")
        can, must = self.dispatch_options()
        bad = sorted(n for n in flat if not (0 <= n < can.size and can[n]))
        if bad:
            raise InfeasibleActionError(f"requests {bad} cannot be dispatched now")
        left = sorted(set(np.flatnonzero(must).tolist()) - set(flat))
        if left:
            raise InfeasibleActionError(f"must-go requests {left} are not dispatched")
        anchor = self._depot_anchor(self.state.time)
        for route in routes:
            if not plan_feasible(self.rules, anchor, route):
                raise InfeasibleActionError(f"route {route} is infeasible")

    # ------------------------------------------------------------------ internals

    def _depot_anchor(self, time: float) -> Anchor:
        capacity = self.problem.vehicle_types[0].capacity
        return Anchor(DEPOT, time, 0.0, None, np.inf if capacity is None else float(capacity))

    def _checked_nodes(self, nodes: tuple[int, ...]) -> list[int]:
        can, must = self.dispatch_options()
        chosen = sorted({int(n) for n in nodes})
        bad = [n for n in chosen if not (0 <= n < can.size and can[n])]
        if bad:
            raise InfeasibleActionError(f"requests {bad} cannot be dispatched now")
        left = sorted(set(np.flatnonzero(must).tolist()) - set(chosen))
        if left:
            raise InfeasibleActionError(f"must-go requests {left} are not dispatched")
        return chosen

    def _build_routes(self, nodes: list[int]) -> list[list[int]]:
        """The builder's routes: each request into an existing new route, else a new route."""
        anchor = self._depot_anchor(self.state.time)
        routes: list[list[int]] = []
        for node in nodes:
            anchors = [anchor] * len(routes)
            found = self.builder.insert(
                self.info, self.rules, anchors, routes, node, list(range(len(routes)))
            )
            if found is None:
                routes.append([node])  # a direct trip is feasible (dispatch_options)
                continue
            route = [*routes[found.vehicle]]
            route.insert(found.position, node)
            if not plan_feasible(self.rules, anchor, route):
                raise InfeasibleActionError(
                    f"routing rule {self.builder.name!r} returned an infeasible insertion"
                )
            routes[found.vehicle] = route
        return routes

    def _release(self, node: int, time: float, *, initial: bool = False) -> None:
        self.state.request_status[node] = RequestStatus.PENDING
        self.state.releases += 1
        self.log.append("request", time=time, node=node)

    def _process(self, event: Event) -> None:
        if event.kind == EventKind.TIMER and event.vehicle == -1:
            self.state.time = event.time
            self._due = bool(self.state.pending_mask().any())
            return
        super()._process(event)

    def _move_idle_vehicles(self) -> bool:
        """Committed routes: drive the plan, then return to the depot and end."""
        state = self.state
        moved = False
        for v in sorted(state.vehicles, key=lambda v: v.index):
            if v.status != VehicleStatus.IDLE:
                continue
            if v.plan:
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
            elif v.node != DEPOT:
                v.time = max(v.time, state.time)
                self._travel(v, DEPOT)
            else:
                self._end_route(v, v.time)
            moved = True
        return moved

    def _advance(self) -> Epoch | None:
        state = self.state
        while True:
            if self._due:
                state.epoch_count += 1
                return Epoch(state.time, "routing", None, None)
            if self._move_idle_vehicles():
                continue
            if state.queue:
                self._process(state.queue.pop())
                continue
            self._terminate_planned()
            return None

    def snapshot(self) -> Any:
        """Planned-routing snapshot plus whether a dispatch decision is pending."""
        return (super().snapshot(), self._due)

    def restore(self, snapshot: Any) -> None:
        """Restore a snapshot taken with `snapshot`."""
        inner, due = snapshot
        super().restore(inner)
        self._due = due
