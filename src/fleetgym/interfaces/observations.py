"""Observation builders: fixed-shape dictionaries of padded arrays.

Layout of `PaddedGraphObservation` (all ``float32`` except masks, which are ``int8``):

``nodes`` ``(max_nodes, 10)``
    x, y, demand, window open, window close, service time, pending flag, depot flag, demand-known
    flag, under-decision flag (the request of a request epoch). Coordinates are 0 for matrix
    instances; window columns are 0 without time windows. Demand and service time are the revealed
    values where known and forecasts elsewhere (column 8 says which, for demand); for a pending
    customer that was partly served (split recourse), the demand is what is left to deliver.
``node_valid`` ``(max_nodes,)``
    1 for real nodes, 0 for padding and for requests not released yet (whose rows are all 0).
``vehicle`` ``(6,)``
    The deciding vehicle: x, y, remaining capacity, time, elapsed route time, at-depot flag.
``vehicles`` ``(max_vehicles, 6)``
    Every vehicle: status, x, y, remaining capacity, time, used flag.
``vehicle_valid`` ``(max_vehicles,)``
    1 for vehicles that exist.
``globals`` ``(4,)``
    Time, pending requests, vehicles used, fraction of requests served.
``action_mask`` ``(n_actions,)``
    1 for valid actions.
``epoch_kind`` ``(3,)``
    One-hot kind of the current epoch: routing, request, recourse (all 0 at the end; ADR 0028),
    then one entry per decision layer.
``layers`` ``(max_nodes, n_layers)``
    With decision layers only: what each layer shows about each node (`DecisionLayer.observe`).

With ``routing.decide: plan_choice`` (K candidates), three more keys describe the plans the
actions stand for: slot 0 is the current plans (action 0), slot ``i`` candidate ``i - 1``:

``candidate_stops`` ``(K + 1, max_vehicles, max_nodes)``
    Each vehicle's planned stops in order after its committed stop, ``-1`` after the last.
``candidate_costs`` ``(K + 1,)``
    Planned distance: from each vehicle's current (or committed) node through its stops to the
    depot, summed over vehicles.
``candidate_valid`` ``(K + 1,)``
    1 for slots that hold a plan.

Values are raw (not normalized); wrappers normalize. Infinite capacities are reported as 0.

Custom builders subclass `ObservationBuilder`, register with `register_observation` and are chosen
by ``decisions.observation.builder`` (ADR 0032). Builders read the information state only.
"""

from __future__ import annotations

import itertools
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from fleetgym.data.instance import Instance
from fleetgym.errors import ConfigError
from fleetgym.plugins import Registry
from fleetgym.sim.engine import Epoch
from fleetgym.sim.info_state import DEPOT, InformationState
from fleetgym.sim.state import RequestStatus
from fleetgym.spec.models import DecisionsSpec, FrozenModel, NoParams, PluginEntry, ProblemSpec
from fleetgym.spec.registries import OBSERVATIONS

__all__ = [
    "EPOCH_KINDS",
    "GLOBAL_FEATURES",
    "NODE_FEATURES",
    "OBSERVATION_CLASSES",
    "VEHICLE_FEATURES",
    "ObservationBuilder",
    "PaddedGraphObservation",
    "make_observation",
    "register_observation",
]

#: Order of the one-hot ``epoch_kind`` observation.
EPOCH_KINDS = ("routing", "requests", "recourse")
NODE_FEATURES = 10
VEHICLE_FEATURES = 6
GLOBAL_FEATURES = 4


_FLOAT32_MAX = float(np.finfo(np.float32).max)


def _box(shape: tuple[int, ...]) -> gym.spaces.Box:
    # Finite bounds: Gymnasium warns about infinite Box bounds.
    return gym.spaces.Box(-_FLOAT32_MAX, _FLOAT32_MAX, shape=shape, dtype=np.float32)


def _flag(shape: tuple[int, ...]) -> gym.spaces.Box:
    return gym.spaces.Box(0, 1, shape=shape, dtype=np.int8)


class ObservationBuilder(ABC):
    """Builds the agent's observation from the information state.

    Parameters
    ----------
    max_nodes
        Node slots.
    max_vehicles
        Vehicle slots.
    n_actions
        Length of the action mask (include it as ``action_mask``: masked algorithms read it).
    params
        The builder's parameters from ``decisions.observation``.
    """

    name: ClassVar[str]

    def __init__(
        self,
        max_nodes: int,
        max_vehicles: int,
        n_actions: int,
        params: FrozenModel | None = None,
        *,
        candidates: int = 0,
        context: int = 0,
        layers: tuple[str, ...] = (),
    ) -> None:
        self.context = context
        self.epoch_kinds = (*EPOCH_KINDS, *layers)
        self.layers = layers
        self.max_nodes = max_nodes
        self.max_vehicles = max_vehicles
        self.n_actions = n_actions
        self.params: Any = params if params is not None else NoParams()
        self.candidates = candidates  # plan slots (K + 1) with `plan_choice`, else 0

    @property
    @abstractmethod
    def space(self) -> gym.spaces.Dict:
        """The observation space."""

    @abstractmethod
    def build(
        self, info: InformationState, epoch: Epoch | None, action_mask: NDArray[np.bool_]
    ) -> dict[str, NDArray[Any]]:
        """Observation at ``epoch`` (``None`` at the end of the episode)."""


#: Implementations of the builders named in ``decisions.observation.builder``.
OBSERVATION_CLASSES: Registry[type[ObservationBuilder]] = Registry(
    "observation builder implementation"
)


def register_observation(
    name: str, *, params: type[FrozenModel] = NoParams, description: str = ""
) -> Callable[[type[ObservationBuilder]], type[ObservationBuilder]]:
    """Register a custom observation builder: its spec parameter model and its class.

    Examples
    --------
    >>> @register_observation("my_graph_with_time")  # doctest: +SKIP
    ... class WithTime(PaddedGraphObservation):
    ...     @property
    ...     def space(self):
    ...         space = super().space
    ...         return gym.spaces.Dict({**space.spaces, "clock": _box((1,))})
    ...     def build(self, info, epoch, action_mask):
    ...         obs = super().build(info, epoch, action_mask)
    ...         return {**obs, "clock": np.array([info.time], dtype=np.float32)}
    """

    def decorator(cls: type[ObservationBuilder]) -> type[ObservationBuilder]:
        if name in OBSERVATIONS:
            raise ConfigError(f"observation builder {name!r} is already registered")
        OBSERVATIONS.register(name, PluginEntry(params, description=description))
        OBSERVATION_CLASSES.register(name, cls)
        cls.name = name
        return cls

    return decorator


def make_observation(
    decisions: DecisionsSpec,
    max_nodes: int,
    max_vehicles: int,
    n_actions: int,
    *,
    context: int = 0,
) -> ObservationBuilder:
    """The builder chosen by ``decisions.observation``.

    ``context`` is the number of values of the spec's global sources (``obs["context"]``).
    """
    spec = decisions.observation
    routing = decisions.routing
    slots = routing.candidates + 1 if routing.candidates is not None else 0
    names = decisions.layers.names()
    extra: dict[str, Any] = {"layers": names} if names else {}
    return OBSERVATION_CLASSES.get(spec.name)(
        max_nodes, max_vehicles, n_actions, spec.params, candidates=slots, context=context, **extra
    )


def context_size(spec: ProblemSpec) -> int:
    """The number of values of a spec's global (context) sources."""
    return sum(u.size or 1 for u in spec.context_sources.values())


@OBSERVATION_CLASSES.register("padded_graph")
class PaddedGraphObservation(ObservationBuilder):
    """Padded dictionary observations (the layout in the module docstring)."""

    name = "padded_graph"
    _fixed: tuple[Instance, NDArray[np.float32]] | None = None

    @property
    def space(self) -> gym.spaces.Dict:
        """The observation space."""
        return gym.spaces.Dict(
            {
                "nodes": _box((self.max_nodes, NODE_FEATURES)),
                "node_valid": _flag((self.max_nodes,)),
                "vehicle": _box((VEHICLE_FEATURES,)),
                "vehicles": _box((self.max_vehicles, VEHICLE_FEATURES)),
                "vehicle_valid": _flag((self.max_vehicles,)),
                "globals": _box((GLOBAL_FEATURES,)),
                "action_mask": _flag((self.n_actions,)),
                "epoch_kind": _flag((len(self.epoch_kinds),)),
                **({"layers": _box((self.max_nodes, len(self.layers)))} if self.layers else {}),
                **self._candidate_space(),
                **({"context": _box((self.context,))} if self.context else {}),
            }
        )

    def _candidate_space(self) -> dict[str, gym.spaces.Box]:
        if not self.candidates:
            return {}
        k = self.candidates
        return {
            "candidate_stops": _box((k, self.max_vehicles, self.max_nodes)),
            "candidate_costs": _box((k,)),
            "candidate_valid": _flag((k,)),
        }

    def _layer_features(
        self, info: InformationState, epoch: Epoch | None
    ) -> dict[str, NDArray[Any]]:
        out = np.zeros((self.max_nodes, len(self.layers)), dtype=np.float32)
        features = info.layer_features(epoch.vehicle if epoch is not None else None)
        out[: features.shape[0]] = features
        out[np.flatnonzero(info.request_status() == RequestStatus.NOT_RELEASED)] = 0.0
        return {"layers": out}

    def _candidates(self, info: InformationState) -> dict[str, NDArray[Any]]:
        """Slot 0: the current plans; slot ``i``: candidate ``i - 1`` (``plan_choice``)."""
        k = self.candidates
        stops = np.full((k, self.max_vehicles, self.max_nodes), -1.0, dtype=np.float32)
        costs = np.zeros(k, dtype=np.float32)
        valid = np.zeros(k, dtype=np.int8)
        n = info.n_vehicles
        plans = [tuple(info.plan(v) for v in range(n)), *info.candidates()]
        d = info.distances
        for slot, routes in enumerate(plans[:k]):
            valid[slot] = 1
            for v, route in enumerate(routes[: self.max_vehicles]):
                stops[slot, v, : len(route)] = route
                if route:
                    committed = info.committed(v)
                    here = committed[-1] if committed else info.vehicle(v).node
                    path = [here, *route, 0]
                    costs[slot] += float(sum(d[a, b] for a, b in itertools.pairwise(path)))
        return {"candidate_stops": stops, "candidate_costs": costs, "candidate_valid": valid}

    def build(
        self, info: InformationState, epoch: Epoch | None, action_mask: NDArray[np.bool_]
    ) -> dict[str, NDArray[Any]]:
        """Observation at ``epoch`` (``None`` at the end of the episode)."""
        kind = np.zeros(len(self.epoch_kinds), dtype=np.int8)
        if epoch is not None:
            kind[self.epoch_kinds.index(epoch.kind)] = 1
        status = info.request_status()
        fleet = [info.vehicle(i) for i in range(info.n_vehicles)]
        instance = info.problem.instance
        n = instance.n_nodes
        coords = instance.coords if instance.coords is not None else np.zeros((n, 2))

        if self._fixed is None or self._fixed[0] is not instance:  # what an episode never changes
            fixed = np.zeros((self.max_nodes, NODE_FEATURES), dtype=np.float32)
            fixed[:n, 0:2] = coords
            fixed[: instance.n_depots, 7] = 1.0
            self._fixed = (instance, fixed)
        nodes = self._fixed[1].copy()
        nodes[:n, 2] = info.open_demands
        if info.time_windows is not None:
            nodes[:n, 3:5] = info.time_windows
        nodes[:n, 5] = info.service_times
        nodes[:n, 6] = status == RequestStatus.PENDING
        nodes[:n, 8] = info.demand_known
        if epoch is not None and epoch.kind == "requests" and epoch.node is not None:
            nodes[epoch.node, 9] = 1.0
        node_valid = np.zeros(self.max_nodes, dtype=np.int8)
        node_valid[:n] = 1
        hidden = np.flatnonzero(status == RequestStatus.NOT_RELEASED)
        nodes[hidden] = 0.0
        node_valid[hidden] = 0

        vehicles = np.zeros((self.max_vehicles, VEHICLE_FEATURES), dtype=np.float32)
        vehicle_valid = np.zeros(self.max_vehicles, dtype=np.int8)
        for v in fleet[: self.max_vehicles]:
            remaining = v.capacity - v.load if np.isfinite(v.capacity) else 0.0
            vehicles[v.index] = (int(v.status), *coords[v.node], remaining, v.time, float(v.used))
            vehicle_valid[v.index] = 1

        current = np.zeros(VEHICLE_FEATURES, dtype=np.float32)
        if epoch is not None and epoch.vehicle is not None:
            v = fleet[epoch.vehicle]
            remaining = v.capacity - v.load if np.isfinite(v.capacity) else 0.0
            elapsed = v.time - v.route_start if v.route_start is not None else 0.0
            current[:] = (*coords[v.node], remaining, v.time, elapsed, float(v.node == DEPOT))

        requests = status != RequestStatus.NOT_A_REQUEST
        served = status == RequestStatus.SERVED
        globals_ = np.array(
            [
                info.time,
                float(np.sum(status == RequestStatus.PENDING)),
                float(sum(v.used for v in fleet)),
                float(served.sum() / max(int(requests.sum()), 1)),
            ],
            dtype=np.float32,
        )
        return {
            "nodes": nodes,
            "node_valid": node_valid,
            "vehicle": current,
            "vehicles": vehicles,
            "vehicle_valid": vehicle_valid,
            "globals": globals_,
            "action_mask": action_mask.astype(np.int8),
            "epoch_kind": kind,
            **(self._layer_features(info, epoch) if self.layers else {}),
            **(self._candidates(info) if self.candidates else {}),
            **({"context": info.context_vector().astype(np.float32)} if self.context else {}),
        }
