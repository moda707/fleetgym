"""A loading layer, a rule that can decide it, and a limit on waiting."""

import numpy as np

import fleetgym as fg
from fleetgym.spec.models import FrozenModel


# 1. Loading: a decision before each trip
def deliverable(info, node, time, parcels, seen=None):
    """Whether some order of stops delivers ``parcels`` in their windows and returns in time.

    An exact search: fast for the loads of a van, slow for dozens of parcels with wide windows.
    """
    travel, windows, service = info.travel_times, info.time_windows, info.service_times
    if not parcels:
        return time + travel[node, 0] <= windows[0, 1]
    if any(time + travel[node, i] > windows[i, 1] for i in parcels):
        return False  # too late for one of them, whatever the order
    seen = {} if seen is None else seen
    key = (node, parcels)
    if seen.get(key, np.inf) <= time:
        return False  # already failed from here, no later than now
    for stop in sorted(parcels, key=lambda i: windows[i, 1]):  # the most urgent first
        start = max(time + travel[node, stop], windows[stop, 0])
        if start <= windows[stop, 1] and deliverable(
            info, stop, start + service[stop], parcels - {stop}, seen
        ):
            return True
    seen[key] = time
    return False


def on_board(state, info, vehicle):
    """The parcels ``vehicle`` still has to deliver."""
    waiting = info.pending()
    return frozenset(i for i, van in state["van"].items() if van == vehicle and waiting[i])


@fg.register_decision_layer("loading")
class Loading(fg.DecisionLayer):
    """Which parcels a van takes on its next trip. It delivers all of them before it returns."""

    def init_state(self, info):
        """The van of each loaded parcel, and when each van last finished loading."""
        return {"van": {}, "done_at": {}}

    def due(self, state, info, vehicle):
        """At the depot, until the van is done or nothing more fits."""
        if info.vehicle(vehicle).node != 0 or state["done_at"].get(vehicle) == info.time:
            return False
        return bool(self.options(state, info, vehicle)[1:].any())

    def options(self, state, info, vehicle):
        """Parcels at the depot that fit and can be delivered with those on board; 0: done."""
        van = info.vehicle(vehicle)
        mine = on_board(state, info, vehicle)
        free = van.capacity - sum(info.demands[i] for i in mine)
        ok = np.zeros(info.n_nodes, dtype=bool)
        ok[0] = True
        for i in np.flatnonzero(info.pending()):
            ok[i] = (
                i not in state["van"]
                and info.demands[i] <= free
                and deliverable(info, 0, info.time + van.reload_due, mine | {int(i)})
            )
        return ok

    def apply(self, state, info, vehicle, action):
        """Put the parcel on the van, or finish loading."""
        if action == 0:
            state["done_at"][vehicle] = info.time
        else:
            state["van"][action] = vehicle

    def restrict(self, state, info, vehicle, nodes):
        """Only parcels on board, in an order that still delivers the others; home when empty."""
        van = info.vehicle(vehicle)
        mine = on_board(state, info, vehicle)
        allowed = np.zeros_like(nodes)
        allowed[0] = not mine
        for i in mine:
            arrival = info.time + van.reload_due + info.travel_times[van.node, i]
            leave = max(arrival, info.time_windows[i, 0]) + info.service_times[i]
            allowed[i] = deliverable(info, i, leave, mine - {i})
        return nodes & allowed

    def allow_wait(self, state, info, vehicle):
        """Only an empty van at the depot waits: a loaded van leaves, an empty one comes home."""
        return info.vehicle(vehicle).node == 0 and not on_board(state, info, vehicle)

    def observe(self, state, info, vehicle):
        """1 for the parcels on this van, -1 for those on another."""
        seen = np.zeros(info.n_nodes)
        for i, van in state["van"].items():
            seen[i] = 1.0 if van == vehicle else -1.0
        return seen


# 2. A rule that decides a layer instead of the agent
@fg.register_layer_rule("earliest_deadline")
class EarliestDeadline(fg.LayerRule):
    """Load the most urgent parcel that fits, until none does."""

    def choose(self, state, info, vehicle, options):
        """The valid parcel whose window closes first, else done."""
        parcels = np.flatnonzero(options[1:]) + 1
        return int(min(parcels, key=lambda i: info.time_windows[i, 1])) if parcels.size else 0


# 3. A limit on waiting
class MaxWaitsParams(FrozenModel):
    """``max``: waits allowed in a row."""

    max: int


@fg.register_constraint("max_waits", params=MaxWaitsParams)
class MaxWaits(fg.Constraint):
    """At most ``max`` waits in a row, while there is something else to do."""

    def mask(self, state, info, vehicle, candidates):
        """Customers are not restricted."""
        return np.ones(candidates.shape, dtype=bool)

    def allow_wait(self, state, info, vehicle):
        """``waits`` counts the vehicle's waits since it last moved."""
        return info.vehicle(vehicle).waits < self.params.max
