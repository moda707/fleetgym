"""Sampling the requests of a day.

Node slots of an episode: the depots, then the requests known at the start (the instance's
customers, or the first ``initial_customers`` of them, unless ``dynamics.initial_requests`` is
``none``), then ``max_requests`` slots for
requests arriving during the day, in arrival order. Unused slots have release time ``inf``.

Each attribute draws from its own named stream (``dynamics.arrivals``, ``dynamics.location``,
``dynamics.demand``, ``dynamics.time_window_width``, ``dynamics.service_time``,
``dynamics.cancellations``), so changing one attribute's distribution does not change the others.

Request attributes
------------------
* location: a point from ``kde`` (Gaussian KDE of two-dimensional ``data``, by default the
  instance's customer coordinates), ``uniform`` (on the square ``[low, high)^2``) or
  ``normal_mixture`` (normal clusters around two-dimensional ``centers``; points outside any
  service area are kept);
* demand and service time: scalar distributions (0 when not given);
* time window (when the spec has the ``time_windows`` constraint): opens at the release time and
  closes ``time_window_width`` later, capped at the depot's closing time; without a width it closes
  with the depot;
* cancellation: ``cancellations`` (a 0/1 distribution, for example ``bernoulli``) says whether the
  request cancels; a cancelling request cancels at a time drawn uniformly between its release and
  its deadline (window close, or the end of the arrival window without time windows).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fleetgym.errors import ConfigError, FleetGymError
from fleetgym.spec.binding import BoundProblem, known_at_start
from fleetgym.spec.models import ProblemSpec
from fleetgym.uncertainty.arrivals import ARRIVAL_CLASSES, ArrivalProcess
from fleetgym.uncertainty.request_samplers import (
    REQUEST_KEYS,
    REQUEST_SAMPLER_CLASSES,
    RequestSampler,
)
from fleetgym.uncertainty.sampling import distribution_at
from fleetgym.uncertainty.streams import StreamFactory

__all__ = [
    "RequestOverflowError",
    "arrival_process",
    "arrival_window",
    "customer_calls",
    "needs_travel_times",
    "replay_table",
    "request_sampler",
    "resample_future_requests",
    "sample_requests",
]


class RequestOverflowError(FleetGymError):
    """More requests arrived than ``dynamics.max_requests`` with ``overflow: error``."""


def _error(spec: ProblemSpec, path: str, message: str) -> ConfigError:
    return ConfigError(message, source=spec.source, key_path=path)


def arrival_process(problem: BoundProblem) -> ArrivalProcess:
    """The configured arrival process (spec or instance), built from its parameters."""
    assert problem.dynamics is not None
    arrivals = problem.dynamics.arrivals
    assert arrivals is not None  # binding resolves it (spec or instance)
    return ARRIVAL_CLASSES.get(arrivals.name)(arrivals.params)


def arrival_window(problem: BoundProblem) -> tuple[float, float]:
    """The arrival window ``[start, end)``.

    It runs from the shift start to the earliest of the cutoff, the end of the rate profile, the
    depot's closing time and the shift end.

    Raises
    ------
    ConfigError
        If the window has no end (homogeneous Poisson without a cutoff or depot time window).
    """
    spec = problem.spec
    assert problem.dynamics is not None
    dyn = problem.dynamics
    assert dyn.arrivals is not None  # binding resolves it (spec or instance)
    start = problem.shift[0] if problem.shift is not None else 0.0
    ends: list[float] = []
    if dyn.cutoff is not None:
        ends.append(float(dyn.cutoff))
    process_end = arrival_process(problem).end()
    if process_end is not None:
        ends.append(process_end)
    instance = problem.instance
    # No request arrives after the depot closes or the shift ends.
    if instance.time_windows is not None:
        ends.append(float(instance.time_windows[0, 1]))
    if problem.shift is not None:
        ends.append(problem.shift[1])
    if not ends:
        raise _error(
            spec, "dynamics.cutoff", "arrivals need an end: give `cutoff` (or a depot time window)"
        )
    return start, min(ends)


def request_sampler(problem: BoundProblem) -> RequestSampler:
    """The configured request sampler, built from its (bound) parameters."""
    assert problem.dynamics is not None
    rc = problem.dynamics.request_class
    return REQUEST_SAMPLER_CLASSES.get(rc.name)(rc.params)


def needs_travel_times(problem: BoundProblem) -> bool:
    """True if sampling the requests needs the base instance's travel times."""
    if problem.dynamics is None or _arrivals(problem) in SITED_ARRIVALS:
        return False
    return request_sampler(problem).needs_travel_times


#: Processes whose requests come with their customers: no request class is sampled.
SITED_ARRIVALS = ("replay", "per_customer")


def _arrivals(problem: BoundProblem) -> str:
    assert problem.dynamics is not None
    assert problem.dynamics.arrivals is not None  # binding resolves it (spec or instance)
    return problem.dynamics.arrivals.name


def _no_request_class(problem: BoundProblem, where: str) -> None:
    assert problem.spec.dynamics is not None
    rc = problem.spec.dynamics.request_class
    if rc.name != "attributes" or any(v is not None for v in rc.params.model_dump().values()):
        raise _error(
            problem.spec,
            "dynamics.request_class",
            f"`{_arrivals(problem)}` takes the request attributes from the {where}",
        )


def _records(problem: BoundProblem, nodes: NDArray[np.int64]) -> dict[str, NDArray[np.float64]]:
    """The request attributes of the customers ``nodes`` (a window of 0 without windows)."""
    instance = problem.instance
    zeros = np.zeros((instance.n_nodes, 2))
    coords = instance.coords if instance.coords is not None else zeros
    windows = instance.time_windows if instance.time_windows is not None else zeros
    service = instance.service_times if instance.service_times is not None else zeros[:, 0]
    return {
        "site": nodes.astype(float),
        "x": coords[nodes, 0].astype(float),
        "y": coords[nodes, 1].astype(float),
        "demand": instance.demands[nodes].astype(float),
        "service_time": service[nodes].astype(float),
        "tw_open": windows[nodes, 0].astype(float),
        "tw_close": windows[nodes, 1].astype(float),
    }


def customer_calls(
    problem: BoundProblem,
    rng: np.random.Generator,
    *,
    now: float = -np.inf,
    called: tuple[NDArray[np.float64], NDArray[np.int64]] | None = None,
) -> tuple[NDArray[np.float64], dict[str, NDArray[np.float64]]]:
    """The calls of ``per_customer`` arrivals after ``now``: times and customer records.

    ``called`` gives the times and customers of the calls made by ``now``. An entry that has not
    called on ``[start, now]`` still does with its conditional probability: with ``F`` the share of
    its period that has passed, ``p (1 - F) / (1 - p F)``, uniform on the rest of the period.

    Raises
    ------
    ConfigError
        If the table names a node that is not a customer, a call can fall outside the arrival
        window, ``max_requests`` is smaller than the table, or the spec gives request attributes.
    """
    _no_request_class(problem, "customers")
    assert problem.dynamics is not None
    assert problem.dynamics.arrivals is not None
    path = "dynamics.arrivals"
    table: Any = problem.dynamics.arrivals.params
    node = np.array(table.node, dtype=np.int64)
    first, last, p = (np.array(c, dtype=float) for c in (table.start, table.end, table.probability))
    instance = problem.instance
    if np.any((node < instance.n_depots) | (node >= instance.n_nodes)):
        raise _error(problem.spec, path, "`per_customer` nodes must be customers of the instance")
    opens, closes = arrival_window(problem)
    if np.any((first < opens) | (last > closes)):
        raise _error(
            problem.spec, path, f"`per_customer` calls must fall in the window [{opens}, {closes}]"
        )
    if problem.dynamics.max_requests < node.size:
        raise _error(
            problem.spec,
            "dynamics.max_requests",
            f"the instance's table allows {node.size} calls a day; `max_requests` is "
            f"{problem.dynamics.max_requests}",
        )
    span = last - first
    passed = np.where(now >= last, 1.0, 0.0)
    running = (now > first) & (now < last)
    passed[running] = (now - first[running]) / span[running]
    with np.errstate(invalid="ignore", divide="ignore"):
        later = np.where(passed >= 1.0, 0.0, p * (1.0 - passed) / (1.0 - p * passed))
    if called is not None:
        for time, customer in zip(*called, strict=True):
            entries = np.flatnonzero((node == customer) & (first <= time) & (time <= last))
            later[entries[np.argmin(last[entries])]] = 0.0  # a call at a shared bound: the earlier
    makes, when = rng.random(node.size) < later, rng.random(node.size)
    lowest = np.maximum(first, now)
    times = (lowest + (last - lowest) * when)[makes]
    order = np.argsort(times, kind="stable")
    return times[order], _records(problem, node[makes][order])


#: Columns of a replay table (``distributions.requests``); the rest default to the site's values.
REPLAY_COLUMNS = ("release", "site", "demand", "service_time", "tw_open", "tw_close")


def replay_table(problem: BoundProblem) -> dict[str, NDArray[np.float64]]:
    """The instance's request table, sorted by release, with every column filled.

    Raises
    ------
    ConfigError
        If the instance has no table, a column is unknown or of the wrong length, a site is not a
        customer node, or the spec also gives request attributes.
    """
    spec, instance = problem.spec, problem.instance
    path = "dynamics.arrivals"
    _no_request_class(problem, "table")
    raw = instance.distributions.get("requests")
    if not isinstance(raw, Mapping) or "release" not in raw or "site" not in raw:
        raise _error(
            spec,
            path,
            f"`replay` needs instance {instance.name!r} to have `distributions.requests` with "
            "`release` and `site` columns",
        )
    unknown = sorted(set(raw) - set(REPLAY_COLUMNS))
    if unknown:
        raise _error(spec, path, f"unknown replay columns {unknown}; known: {list(REPLAY_COLUMNS)}")
    release = np.asarray(raw["release"], dtype=float)
    sites = np.asarray(raw["site"], dtype=float)
    if release.ndim != 1 or np.any(~np.isfinite(release)):
        raise _error(spec, path, "replay `release` must be a list of finite times")
    if sites.shape != release.shape or np.any(sites != np.round(sites)):
        raise _error(spec, path, "replay `site` needs one integer node per request")
    nodes = sites.astype(np.int64)
    if np.any((nodes < instance.n_depots) | (nodes >= instance.n_nodes)):
        raise _error(spec, path, "replay sites must be customer nodes of the instance")
    order = np.argsort(release, kind="stable")
    out = {"release": release, **_records(problem, nodes)}
    for name in REPLAY_COLUMNS[2:]:
        column = np.asarray(raw.get(name, out[name]), dtype=float)
        if column.shape != release.shape or np.any(~np.isfinite(column) | (column < 0)):
            raise _error(
                spec, path, f"replay `{name}` needs one finite, non-negative value per row"
            )
        out[name] = column
    return {name: values[order] for name, values in out.items()}


def _draw(
    problem: BoundProblem,
    streams: StreamFactory,
    start: float,
    end: float,
    travel_times: NDArray[np.float64] | None,
    *,
    after: bool = False,
    called: tuple[NDArray[np.float64], NDArray[np.int64]] | None = None,
) -> tuple[NDArray[np.float64], dict[str, NDArray[np.float64]]]:
    """Release times on ``[start, end)`` (``(start, end)`` with ``after``) and their attributes.

    ``called`` gives the requests so far (times and sites), which `customer_calls` conditions on.
    """
    if _arrivals(problem) == "per_customer":
        rng = streams.generator("dynamics.arrivals")
        return customer_calls(problem, rng, now=start if after else -np.inf, called=called)
    if _arrivals(problem) == "replay":
        table = replay_table(problem)
        keep = table["release"] > start if after else table["release"] >= start
        times = table.pop("release")[keep]
        return times, {name: values[keep] for name, values in table.items()}
    if start >= end:  # a fork after the cutoff: no more arrivals
        times = np.zeros(0)
    else:
        rng = streams.generator("dynamics.arrivals")
        times = arrival_process(problem).sample(rng, start, end)
    if after:
        times = times[times > start]
    sampler = request_sampler(problem)
    if not sampler.drops:
        return times, {}
    # Dropped requests never arrive: the attributes decide how many there are.
    attrs = _attributes(problem, times, streams, travel_times)
    keep = attrs.pop("keep") == 1.0
    return times[keep], {name: values[keep] for name, values in attrs.items()}


def _attributes(
    problem: BoundProblem,
    times: NDArray[np.float64],
    streams: StreamFactory,
    travel_times: NDArray[np.float64] | None,
) -> dict[str, NDArray[np.float64]]:
    sampler = request_sampler(problem)
    if sampler.needs_travel_times and travel_times is None:
        raise _error(
            problem.spec,
            "dynamics.request_class",
            "this request sampler needs the network's travel times (pass `travel_times`)",
        )
    out = sampler.sample(problem, times, streams, travel_times)
    return _checked(problem, out, times.size)


def _checked(
    problem: BoundProblem, out: Mapping[str, NDArray[np.float64]], k: int
) -> dict[str, NDArray[np.float64]]:
    spec, instance = problem.spec, problem.instance
    path = "dynamics.request_class"
    missing = [key for key in REQUEST_KEYS if key not in out]
    if missing:
        raise _error(spec, path, f"the request sampler returned no {missing}")
    checked = {
        key: np.asarray(out[key], dtype=float)
        for key in (*REQUEST_KEYS, "site", "keep")
        if key in out
    }
    for key, values in checked.items():
        if values.shape != (k,) or np.any(~np.isfinite(values)):
            raise _error(spec, path, f"request `{key}` needs {k} finite values")
    for key in ("demand", "service_time"):
        if np.any(checked[key] < 0):
            raise _error(spec, path, f"request `{key}` must be non-negative")
    if "site" in checked:
        sites = checked["site"]
        bad = (sites != -1) & (
            (sites != np.round(sites)) | (sites < instance.n_depots) | (sites >= instance.n_nodes)
        )
        if np.any(bad):
            raise _error(spec, path, "request sites must be customer nodes of the instance or -1")
    if spec.network.name == "matrix" and ("site" not in checked or np.any(checked["site"] < 0)):
        raise _error(
            spec, path, "a matrix network needs every request at an instance node (a site)"
        )
    return checked


def sample_requests(
    problem: BoundProblem, seed: int, *, travel_times: NDArray[np.float64] | None = None
) -> dict[str, NDArray[np.float64]]:
    """The ``request.*`` scenario sources of one episode (see `fleetgym.uncertainty.scenario`).

    ``travel_times`` (between the base instance's nodes) is needed by samplers that check
    feasibility (`needs_travel_times`). ``request.site`` is present when requests are at instance
    nodes: the node of every slot (depots and static customers: their own node; unused slots: the
    first depot).

    Raises
    ------
    RequestOverflowError
        If more than ``max_requests`` requests arrive and ``overflow`` is ``error``.
    """
    assert problem.dynamics is not None
    dyn = problem.dynamics
    assert dyn.arrivals is not None  # binding resolves it (spec or instance)
    instance = problem.instance
    streams = StreamFactory(seed)
    start, end = arrival_window(problem)
    times, attrs = _draw(problem, streams, start, end, travel_times)
    overflow = times[dyn.max_requests :]
    times = times[: dyn.max_requests]
    attrs = {name: values[: dyn.max_requests] for name, values in attrs.items()}
    if overflow.size and dyn.overflow == "error":
        raise RequestOverflowError(
            f"{dyn.max_requests + overflow.size} requests arrived but `dynamics.max_requests` is "
            f"{dyn.max_requests}; raise it, or set `overflow: reject` and price `rejected`"
        )
    k = times.size
    if not attrs:
        attrs = _attributes(problem, times, streams, travel_times)
    static = known_at_start(problem.spec, instance)
    n = static + dyn.max_requests

    release = np.full(n, np.inf)
    release[:static] = start
    release[static : static + k] = times
    coords = np.zeros((n, 2))
    if instance.coords is not None:
        coords[:static] = instance.coords[:static]
        coords[static:] = instance.coords[0]
    coords[static : static + k, 0] = attrs["x"]
    coords[static : static + k, 1] = attrs["y"]
    demand = np.zeros(n)
    demand[:static] = instance.demands[:static]
    demand[static : static + k] = attrs["demand"]
    service = np.zeros(n)
    if instance.service_times is not None:
        service[:static] = instance.service_times[:static]
    service[static : static + k] = attrs["service_time"]
    tw_open = np.zeros(n)
    tw_close = np.zeros(n)
    deadline = np.full(n, end)
    if instance.time_windows is not None:
        tw_open[:static] = instance.time_windows[:static, 0]
        tw_close[:static] = instance.time_windows[:static, 1]
        tw_open[static:] = instance.time_windows[0, 0]
        tw_close[static:] = instance.time_windows[0, 1]
        tw_open[static : static + k] = attrs["tw_open"]
        tw_close[static : static + k] = attrs["tw_close"]
        deadline = tw_close.copy()
    cancel = np.full(n, np.inf)
    if dyn.cancellations is not None:
        rng_c = streams.generator("dynamics.cancellations")
        flags = distribution_at(problem, "dynamics.cancellations", dyn.cancellations).sample(
            rng_c, k
        )
        if not np.all(np.isin(flags, (0.0, 1.0))):
            raise _error(problem.spec, "dynamics.cancellations", "cancellations must be 0/1 draws")
        when = rng_c.uniform(times, np.maximum(deadline[static : static + k], times))
        cancel[static : static + k] = np.where(flags == 1.0, when, np.inf)
    out = {
        "request.release": release,
        "request.x": coords[:, 0],
        "request.y": coords[:, 1],
        "request.demand": demand,
        "request.tw_open": tw_open,
        "request.tw_close": tw_close,
        "request.service_time": service,
        "request.cancel": cancel,
        "request.overflow": overflow,
    }
    if "site" in attrs:
        site = np.zeros(n)
        site[:static] = np.arange(static)
        site[static : static + k] = attrs["site"]
        out["request.site"] = site
    return out


def resample_future_requests(
    problem: BoundProblem,
    current: dict[str, NDArray[np.float64]] | Mapping[str, NDArray[np.float64]],
    now: float,
    seed: int,
    cancelled: NDArray[np.bool_],
    *,
    travel_times: NDArray[np.float64] | None = None,
) -> dict[str, NDArray[np.float64]]:
    """Request sources that keep every request released by ``now`` and redraw the future.

    Used by `FleetGymEnv.fork`. Requests released at or before ``now`` keep their slots and
    attributes. Their cancellation is redrawn conditionally on not having cancelled by ``now``
    (``cancelled`` marks those that already did, which keep their time): with cancellation
    probability ``p`` and time uniform on ``[release, deadline]``, the conditional probability of a
    later cancellation is ``p (D - now) / (D - r) / (1 - p (now - r) / (D - r))``, uniform on
    ``[now, D]``. Arrivals after ``now`` are drawn afresh on ``(now, end)`` into the remaining
    slots (a replayed day keeps its table: its future is known in distribution exactly).
    """
    assert problem.dynamics is not None
    dyn = problem.dynamics
    assert dyn.arrivals is not None  # binding resolves it (spec or instance)
    out = {name: np.array(values, dtype=float) for name, values in current.items()}
    release = out["request.release"]
    known = release <= now + 1e-12
    future_slots = np.flatnonzero(~known)
    _, end = arrival_window(problem)
    streams = StreamFactory(int(seed))
    static = release.size - dyn.max_requests  # depots and the customers known in advance
    requests = np.flatnonzero(known)
    requests = requests[requests >= static]
    sites = out.get("request.site", np.full(release.size, -1.0)).astype(np.int64)
    called = release[requests].copy(), sites[requests]
    times, attrs = _draw(problem, streams, now, end, travel_times, after=True, called=called)
    keep = min(times.size, future_slots.size)
    overflow = times[keep:]
    times = times[:keep]
    slots = future_slots[:keep]
    attrs = {name: values[:keep] for name, values in attrs.items()}
    if not attrs:
        attrs = _attributes(problem, times, streams, travel_times)
    instance = problem.instance
    base = instance.coords[0] if instance.coords is not None else np.zeros(2)
    out["request.release"][future_slots] = np.inf
    out["request.x"][future_slots] = base[0]
    out["request.y"][future_slots] = base[1]
    for name in ("request.demand", "request.service_time", "request.cancel"):
        out[name][future_slots] = 0.0 if name != "request.cancel" else np.inf
    if "request.site" in out:
        out["request.site"][future_slots] = 0.0
    if instance.time_windows is not None:
        out["request.tw_open"][future_slots] = instance.time_windows[0, 0]
        out["request.tw_close"][future_slots] = instance.time_windows[0, 1]
    k = times.size
    out["request.release"][slots] = times
    out["request.x"][slots] = attrs["x"]
    out["request.y"][slots] = attrs["y"]
    out["request.demand"][slots] = attrs["demand"]
    out["request.service_time"][slots] = attrs["service_time"]
    if "site" in attrs:
        if "request.site" not in out:
            raise _error(
                problem.spec, "dynamics.request_class", "a fork drew sites the day has not"
            )
        out["request.site"][slots] = attrs["site"]
    deadline = np.full(out["request.release"].size, end)
    if instance.time_windows is not None:
        out["request.tw_open"][slots] = attrs["tw_open"]
        out["request.tw_close"][slots] = attrs["tw_close"]
        deadline = out["request.tw_close"].copy()
    if dyn.cancellations is not None:
        rng_c = streams.generator("dynamics.cancellations")
        dist = distribution_at(problem, "dynamics.cancellations", dyn.cancellations)
        p = float(np.mean(dist.mean(1)))
        flags = dist.sample(rng_c, k)
        when = rng_c.uniform(times, np.maximum(deadline[slots], times))
        out["request.cancel"][slots] = np.where(flags == 1.0, when, np.inf)
        static_end = np.isfinite(release) & known & ~cancelled
        for node in np.flatnonzero(static_end):
            r, d = float(release[node]), float(deadline[node])
            if node < static or d <= now or d <= r:  # known in advance, or past its deadline
                continue
            span = d - r
            gone = p * (now - r) / span
            later = p * (d - now) / span / (1.0 - gone) if gone < 1.0 else 0.0
            out["request.cancel"][node] = (
                float(rng_c.uniform(now, d)) if rng_c.random() < later else np.inf
            )
    out["request.overflow"] = (
        np.concatenate(
            [
                np.asarray(current.get("request.overflow", np.zeros(0)))[
                    np.asarray(current.get("request.overflow", np.zeros(0))) <= now
                ],
                overflow,
            ]
        )
        if dyn.overflow == "reject"
        else np.zeros(0)
    )
    if overflow.size and dyn.overflow == "error":
        raise RequestOverflowError(
            "a fork drew more requests than `dynamics.max_requests`; raise it or set "
            "`overflow: reject`"
        )
    return out
