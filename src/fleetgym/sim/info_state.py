"""Read-only, non-anticipative view of the simulator state.

Constraints, observation builders, recourse rules and policies read the simulator only through this
view. It exposes what is known at the current time: in static problems that is the whole instance;
for an uncertain source, revealed values are exact and unrevealed values are replaced by the
forecast (the distribution's mean with ``forecast: mean``, 0 with ``forecast: none``). The
``*_known`` masks tell them apart.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from fleetgym.network.base import Network
from fleetgym.sim.state import RequestStatus, SimState, VehicleState, VehicleStatus
from fleetgym.spec.binding import BoundProblem

if TYPE_CHECKING:
    from fleetgym.sim.layers import DecisionLayer

__all__ = ["DEPOT", "InformationState", "TimingRules", "after_breaks"]

DEPOT = 0


@dataclass(frozen=True)
class TimingRules:
    """How arrival times turn into service start times.

    Attributes
    ----------
    use_time_windows
        True when the spec has the ``time_windows`` constraint.
    waiting_allowed
        Whether a vehicle arriving early may wait for the window to open.
    serve_early
        Soft windows with ``early: serve``: service starts on arrival, even before the window
        opens (the earliness is charged).
    breaks
        Sorted, non-overlapping ``[start, end)`` intervals in which no service starts.
    """

    use_time_windows: bool
    waiting_allowed: bool
    serve_early: bool = False
    breaks: tuple[tuple[float, float], ...] = ()


def after_breaks(start: Any, breaks: Sequence[tuple[float, float]]) -> Any:
    """``start`` moved to the end of the break it falls in (scalars or arrays; breaks sorted)."""
    if not breaks:
        return start
    if isinstance(start, float):
        for low, high in breaks:
            if low <= start < high:
                start = high
        return float(start)
    out = np.asarray(start, dtype=float)
    for low, high in breaks:
        out = np.where((out >= low) & (out < high), high, out)
    return float(out) if np.ndim(out) == 0 else out


class InformationState:
    """What the decision maker knows now.

    Parameters
    ----------
    problem
        The bound problem.
    network
        Its network.
    state
        The simulator state (read through this view only; do not mutate).
    timing
        Service-start rules.
    forecasts
        Per uncertain source, what the agent assumes for unrevealed values.
    """

    def __init__(
        self,
        problem: BoundProblem,
        network: Network,
        state: SimState,
        timing: TimingRules,
        forecasts: Mapping[str, NDArray[np.float64]] | None = None,
        context: Mapping[str, NDArray[np.float64]] | None = None,
        layers: Sequence[DecisionLayer] = (),
    ) -> None:
        self.problem = problem
        self._layers = tuple(layers)
        self._context = dict(context or {})
        self.network = network
        self._state = state
        self.timing = timing
        self._forecasts = dict(forecasts or {})
        instance = problem.instance
        n = instance.n_nodes
        self.n_nodes = n
        self._static_demands: NDArray[np.float64] = instance.demands
        self._static_service: NDArray[np.float64] = (
            instance.service_times if instance.service_times is not None else np.zeros(n)
        )
        self._all_known = np.ones(n, dtype=bool)
        self._all_known.setflags(write=False)
        self._time_windows: NDArray[np.float64] | None = instance.time_windows
        # Expected times: the network's, or each arc's mean under a general arc distribution.
        self._travel_times: NDArray[np.float64] = (
            np.asarray(self._forecasts["travel_time"], dtype=float)
            if "travel_time" in self._forecasts
            else network.time_matrix()
        )
        self._distances: NDArray[np.float64] = network.distance_matrix()
        # Requests of the day have slots from the start; a slot is hidden until its request arrives.
        self._slots = "_release" in instance.extra
        self._releases = -1
        self._views: dict[str, NDArray[np.float64]] = {}

    def _visible(self, name: str, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """``values`` with NaN for requests that have not arrived (kept until one arrives)."""
        if not self._slots:
            return values
        if self._releases != self._state.releases:
            self._releases, self._views = self._state.releases, {}
        view = self._views.get(name)
        if view is None:
            hidden = self._state.request_status == RequestStatus.NOT_RELEASED
            view = np.array(values, dtype=float)
            view[hidden] = np.nan
            if view.shape == (self.n_nodes, self.n_nodes):
                view[:, hidden] = np.nan
            view.setflags(write=False)
            self._views[name] = view
        return view

    @property
    def time_windows(self) -> NDArray[np.float64] | None:
        """``[open, close]`` per node (NaN: not arrived yet), or ``None`` without windows."""
        if self._time_windows is None:
            return None
        return self._visible("time_windows", self._time_windows)

    @property
    def travel_times(self) -> NDArray[np.float64]:
        """Expected travel times between nodes (NaN: not arrived yet)."""
        return self._visible("travel_times", self._travel_times)

    @property
    def distances(self) -> NDArray[np.float64]:
        """Distances between nodes (NaN: not arrived yet)."""
        return self._visible("distances", self._distances)

    def context(self, name: str) -> NDArray[np.float64]:
        """The realized values of the global source ``name`` (revealed at the start, ADR 0031)."""
        return np.asarray(self._context[name], dtype=float)

    def context_vector(self) -> NDArray[np.float64]:
        """Every global source's values, concatenated in declaration order (empty without)."""
        names = self.problem.spec.context_sources
        if not names:
            return np.zeros(0)
        return np.concatenate([self.context(name).ravel() for name in names])

    def _known(self, source: str, static: NDArray[np.float64]) -> NDArray[np.float64]:
        if source not in self._forecasts:
            return self._visible(source, static)
        revealed = self._state.revealed[source]
        values = np.where(revealed, self._state.known_values[source], self._forecasts[source])
        if self._slots:
            values[self._state.request_status == RequestStatus.NOT_RELEASED] = np.nan
        return values

    @property
    def demands(self) -> NDArray[np.float64]:
        """Demand per node: revealed values, forecasts elsewhere (NaN: not arrived yet)."""
        return self._known("demand", self._static_demands)

    @property
    def open_demands(self) -> NDArray[np.float64]:
        """Demand still to deliver where it is known, else as `demands`.

        Differs from `demands` only at pending customers that were partly served (``split``
        recourse): their demand is revealed, and the delivered part is known too.
        """
        demands = self.demands
        known = self.demand_known & (self._state.request_status == RequestStatus.PENDING)
        return np.where(known, np.minimum(demands, self._state.remaining_demand), demands)

    @property
    def service_times(self) -> NDArray[np.float64]:
        """Service time per node: revealed values, forecasts elsewhere (NaN: not arrived yet)."""
        return self._known("service_time", self._static_service)

    def known(self, source: str) -> NDArray[np.bool_]:
        """Mask of nodes whose ``source`` value is revealed (all nodes for certain sources)."""
        if source not in self._forecasts:
            return self._all_known
        return self._state.revealed[source]

    @property
    def demand_known(self) -> NDArray[np.bool_]:
        """Mask of nodes whose demand is revealed."""
        return self.known("demand")

    @property
    def time(self) -> float:
        """Current simulation time."""
        return self._state.time

    def vehicle(self, index: int) -> VehicleState:
        """State of vehicle ``index`` (read only)."""
        return self._state.vehicles[index]

    @property
    def release_times(self) -> NDArray[np.float64]:
        """When each request became known (NaN: not yet, or the depot)."""
        n = self.n_nodes
        start = self.problem.shift[0] if self.problem.shift is not None else 0.0
        release = np.array(self.problem.instance.extra.get("_release", np.full(n, start)), float)
        hidden = (RequestStatus.NOT_RELEASED, RequestStatus.NOT_A_REQUEST)
        release[np.isin(self._state.request_status, hidden)] = np.nan
        return release

    def layer(self, name: str) -> Any:
        """State of decision layer ``name`` (read only)."""
        return self._state.layers[name]

    def layer_features(self, vehicle: int | None) -> NDArray[np.float32]:
        """What each layer shows about each node (`DecisionLayer.observe`), one column each."""
        out = np.zeros((self.n_nodes, len(self._layers)), dtype=np.float32)
        for k, layer in enumerate(self._layers):
            values = layer.observe(self._state.layers[layer.name], self, vehicle)
            if values is not None:
                out[:, k] = values
        return out

    def committed(self, index: int) -> tuple[int, ...]:
        """Stops of vehicle ``index`` that can no longer change.

        Its current destination while it drives or serves there (``commitment: next_stop``),
        else none.
        """
        v = self._state.vehicles[index]
        moving = v.status in (VehicleStatus.TRAVELING, VehicleStatus.SERVING)
        return (v.node,) if moving and v.node != DEPOT else ()

    def candidates(self) -> tuple[tuple[tuple[int, ...], ...], ...]:
        """Candidate fleet plans offered at the current request epoch (``plan_choice``)."""
        return tuple(self._state.candidates)

    def plan(self, index: int) -> tuple[int, ...]:
        """Tentative stops of vehicle ``index`` after its committed part (planned routing)."""
        return tuple(self._state.vehicles[index].plan)

    @property
    def n_vehicles(self) -> int:
        """Number of vehicles created so far."""
        return len(self._state.vehicles)

    def pending(self) -> NDArray[np.bool_]:
        """Mask of nodes whose request is pending (known, unassigned, unserved)."""
        return self._state.pending_mask()

    def request_status(self) -> NDArray[np.int8]:
        """Request status per node (see `RequestStatus`)."""
        return self._state.request_status

    def service_start(
        self, nodes: NDArray[np.int64], arrival: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Service start at ``nodes`` for the given arrival times."""
        if (
            self.timing.use_time_windows
            and self.time_windows is not None
            and self.timing.waiting_allowed
        ):
            opens = np.maximum(arrival, self.time_windows[nodes, 0])
            start = after_breaks(opens, self.timing.breaks)
            return np.where(nodes == DEPOT, arrival, start)
        return arrival

    def projected(
        self, vehicle: int, nodes: NDArray[np.int64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Arrival, service start and service end if ``vehicle`` goes to each node now.

        A reload owed at the depot (``fleet.reload_time``) delays the departure.
        """
        v = self._state.vehicles[vehicle]
        arrival = v.time + v.reload_due + self.travel_times[v.node, nodes]
        start = self.service_start(nodes, arrival)
        end = start + self.service_times[nodes]
        return arrival, start, end
