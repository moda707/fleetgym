"""Request samplers: how the attributes of the requests of a day are drawn (ADR 0030, 0032).

A sampler receives the release times of the day's requests and returns their attributes, one
value per request: ``x`` and ``y`` (the location), ``demand``, ``service_time``, ``tw_open`` and
``tw_close`` (absolute times), and ``site`` (the instance node the request is at, or -1 for a
point of its own) when it places requests at instance nodes. Matrix networks need sites.

Built-ins (``dynamics.request_class.sample``):

* ``attributes`` (the default): each attribute from its own distribution and its own stream
  (``dynamics.location``, ``dynamics.demand``, ``dynamics.time_window_width``,
  ``dynamics.service_time``), so changing one attribute's distribution does not change the
  others. The location is a point (``kde``, ``uniform`` on a square, ``normal_mixture``) or an
  instance node (``nodes``). The window opens at release and closes ``time_window_width`` later,
  capped at the depot's closing time; without a width it closes with the depot.
* ``rows``: each request copies a customer of the instance, drawn equally likely from the
  ``dynamics.row`` stream: its node, demand, service time and (``time_window: from_row``) its
  window; with ``fields: independent`` each field from a customer of its own (streams
  ``dynamics.row.<field>``). ``infeasible`` keeps, redraws or drops requests no vehicle could
  serve.

Custom samplers subclass `RequestSampler` and register with `register_request_sampler`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from fleetgym.errors import ConfigError, InstanceError
from fleetgym.plugins import Registry
from fleetgym.spec.binding import BoundProblem
from fleetgym.spec.models import DistSpec, FrozenModel, PluginEntry
from fleetgym.spec.registries import REQUEST_SAMPLERS
from fleetgym.uncertainty.distributions import normal_mixture_points
from fleetgym.uncertainty.sampling import distribution_at
from fleetgym.uncertainty.streams import StreamFactory

__all__ = [
    "REQUEST_SAMPLER_CLASSES",
    "AttributesSampler",
    "RequestSampler",
    "RowsSampler",
    "register_request_sampler",
    "release_windows",
]

#: Keys every sampler returns (``site`` is optional).
REQUEST_KEYS = ("x", "y", "demand", "service_time", "tw_open", "tw_close")
#: Consecutive redraws after which ``infeasible: redraw`` gives up.
MAX_REDRAWS = 1000

_PATH = "dynamics.request_class"


def _error(problem: BoundProblem, path: str, message: str) -> ConfigError:
    return ConfigError(message, source=problem.spec.source, key_path=path)


class RequestSampler(ABC):
    """Draws the attributes of a day's requests, given their release times.

    Parameters
    ----------
    params
        The validated parameters from the spec (the model given at registration).
    """

    name: ClassVar[str]

    def __init__(self, params: FrozenModel) -> None:
        self.params: Any = params

    @abstractmethod
    def sample(
        self,
        problem: BoundProblem,
        times: NDArray[np.float64],
        streams: StreamFactory,
        travel_times: NDArray[np.float64] | None,
    ) -> dict[str, NDArray[np.float64]]:
        """Attributes of the requests released at ``times`` (one value per request).

        Parameters
        ----------
        problem
            The problem bound to the base instance (its customers, windows and fleet).
        times
            Release times, sorted.
        streams
            The episode's streams; draw from ``streams.generator(<name>)`` with your own names.
        travel_times
            Travel times between the base instance's nodes, when the spec asks for them (a
            feasibility filter); else None.

        Returns
        -------
        dict
            ``x``, ``y``, ``demand``, ``service_time``, ``tw_open``, ``tw_close`` and optionally
            ``site`` (instance customer node, or -1), each of the length of ``times``. A sampler
            with `drops` also returns ``keep`` (0/1): requests with 0 never arrive.
        """

    @property
    def drops(self) -> bool:
        """True if `sample` may drop requests (it returns ``keep``)."""
        return False

    @property
    def needs_travel_times(self) -> bool:
        """True if `sample` needs the base instance's travel times."""
        return False


#: Implementations of the samplers named in ``dynamics.request_class.sample``.
REQUEST_SAMPLER_CLASSES: Registry[type[RequestSampler]] = Registry("request sampler implementation")


def register_request_sampler(
    name: str, *, params: type[FrozenModel], description: str = ""
) -> Callable[[type[RequestSampler]], type[RequestSampler]]:
    """Register a custom request sampler: its spec parameter model and its class.

    Examples
    --------
    >>> class FixedDemandParams(FrozenModel):
    ...     demand: float
    >>> @register_request_sampler("my_at_depot", params=FixedDemandParams)  # doctest: +SKIP
    ... class AtDepot(RequestSampler):
    ...     def sample(self, problem, times, streams, travel_times):
    ...         k = times.size
    ...         x, y = problem.instance.coords[0]
    ...         return {"x": np.full(k, x), "y": np.full(k, y),
    ...                 "demand": np.full(k, self.params.demand), "service_time": np.zeros(k),
    ...                 **release_windows(problem, times, None)}
    """

    def decorator(cls: type[RequestSampler]) -> type[RequestSampler]:
        if name in REQUEST_SAMPLERS:
            raise ConfigError(f"request sampler {name!r} is already registered")
        REQUEST_SAMPLERS.register(name, PluginEntry(params, description=description))
        REQUEST_SAMPLER_CLASSES.register(name, cls)
        cls.name = name
        return cls

    return decorator


def depot_close(problem: BoundProblem) -> float:
    """When routes must be back: the depot's closing time, else the shift end, else infinity."""
    ends = [np.inf]
    if problem.instance.time_windows is not None and "time_windows" in problem.spec.constraints:
        ends.append(float(problem.instance.time_windows[0, 1]))
    if problem.shift is not None:
        ends.append(problem.shift[1])
    return float(min(ends))


def release_windows(
    problem: BoundProblem, times: NDArray[np.float64], width: NDArray[np.float64] | None
) -> dict[str, NDArray[np.float64]]:
    """Windows that open at release and close ``width`` later (or with the depot), capped.

    Without instance time windows both bounds are 0 (the windows are not used).
    """
    instance = problem.instance
    if instance.time_windows is None:
        return {"tw_open": np.zeros(times.size), "tw_close": np.zeros(times.size)}
    close = float(instance.time_windows[0, 1])
    span = np.full(times.size, np.inf) if width is None else width
    return {"tw_open": times.copy(), "tw_close": np.minimum(times + span, close)}


def _scalar(
    problem: BoundProblem, attr: str, dist: DistSpec | None, rng: np.random.Generator, size: int
) -> NDArray[np.float64]:
    if dist is None:
        return np.zeros(size)
    path = f"{_PATH}.{attr}"
    if dist.name == "nodes":
        raise _error(problem, path, "`nodes` draws request locations (`location`) only")
    values = distribution_at(problem, path, dist).sample(rng, size)
    if np.any(~np.isfinite(values) | (values < 0)):
        raise _error(
            problem, path, f"{attr} must be finite and non-negative; check the distribution"
        )
    return values


def customers(problem: BoundProblem) -> NDArray[np.int64]:
    """The base instance's customer nodes (every node after the depots)."""
    return np.arange(problem.instance.n_depots, problem.instance.n_nodes)


def node_weights(problem: BoundProblem, path: str, weights: Any) -> NDArray[np.float64]:
    """Probabilities over `customers`, from ``nodes`` weights (none: equal)."""
    nodes = customers(problem)
    if weights is None:
        return np.full(nodes.size, 1.0 / nodes.size)
    key = f"{path}.weights"
    raw = problem.refs.get(key, weights)
    w = np.asarray(raw, dtype=float).ravel()
    if w.size == problem.instance.n_nodes:
        w = w[nodes]
    if w.size != nodes.size or np.any(~np.isfinite(w) | (w < 0)) or not np.any(w > 0):
        raise _error(
            problem,
            key,
            f"weights need one non-negative value per customer ({nodes.size}) or per node, not "
            "all zero",
        )
    return w / w.sum()


def _at_sites(problem: BoundProblem, sites: NDArray[np.int64]) -> dict[str, NDArray[np.float64]]:
    coords = problem.instance.coords
    if coords is None:
        return {"x": np.zeros(sites.size), "y": np.zeros(sites.size)}
    return {"x": coords[sites, 0].astype(float), "y": coords[sites, 1].astype(float)}


@REQUEST_SAMPLER_CLASSES.register("attributes")
class AttributesSampler(RequestSampler):
    """Each attribute from its own distribution and stream (`AttributesSamplerParams`)."""

    name = "attributes"

    def _location(
        self, problem: BoundProblem, rng: np.random.Generator, size: int
    ) -> dict[str, NDArray[np.float64]]:
        path = f"{_PATH}.location"
        dist = self.params.location
        if dist is None:
            raise _error(problem, path, "dynamic requests need a location")
        params = dist.params.model_dump()

        def param(name: str) -> object:
            # A field reference is resolved by binding; a literal is the distribution's own value
            # (the distribution may come from the instance, where the spec has no such path).
            key = f"{path}.{name}"
            return problem.refs[key] if key in problem.refs else params[name]

        if dist.name == "nodes":
            nodes = customers(problem)
            p = node_weights(problem, path, params.get("weights"))
            sites = nodes[rng.choice(nodes.size, size=size, p=p)] if size else nodes[:0]
            return {**_at_sites(problem, sites), "site": sites.astype(float)}
        if problem.spec.network.name == "matrix":
            raise _error(
                problem,
                path,
                "a matrix network needs requests at instance nodes: `location: {dist: nodes}`, "
                "`sample: rows` or `arrivals: {process: replay}`",
            )
        if dist.name == "kde":
            data = np.asarray(param("data"), dtype=float)
            if data.ndim != 2 or data.shape[1] != 2:
                raise _error(problem, f"{path}.data", "location data must be (x, y) points")
            if size == 0:
                points = np.zeros((0, 2))
            else:
                kde = stats.gaussian_kde(data.T, bw_method=params.get("bandwidth", "scott"))
                points = np.asarray(kde.resample(size, seed=rng).T, dtype=float)
        elif dist.name == "uniform":
            low = float(param("low"))  # pyright: ignore[reportArgumentType]
            high = float(param("high"))  # pyright: ignore[reportArgumentType]
            points = rng.uniform(low, high, size=(size, 2))
        elif dist.name == "normal_mixture":
            if len(params["centers"][0]) != 2:
                raise _error(problem, f"{path}.centers", "location centers must be (x, y) points")
            points = normal_mixture_points(params, rng, size)
        else:
            raise _error(
                problem,
                path,
                "locations need a `kde`, `uniform`, `normal_mixture` or `nodes` distribution, not "
                f"{dist.name!r}",
            )
        return {"x": points[:, 0], "y": points[:, 1]}

    def sample(
        self,
        problem: BoundProblem,
        times: NDArray[np.float64],
        streams: StreamFactory,
        travel_times: NDArray[np.float64] | None,
    ) -> dict[str, NDArray[np.float64]]:
        """One stream per attribute (see the module docstring)."""
        k = times.size
        p = self.params
        out = self._location(problem, streams.generator("dynamics.location"), k)
        out["demand"] = _scalar(
            problem, "demand", p.demand, streams.generator("dynamics.demand"), k
        )
        out["service_time"] = _scalar(
            problem, "service_time", p.service_time, streams.generator("dynamics.service_time"), k
        )
        width = None
        if problem.instance.time_windows is not None and p.time_window_width is not None:
            width = _scalar(
                problem,
                "time_window_width",
                p.time_window_width,
                streams.generator("dynamics.time_window_width"),
                k,
            )
        out.update(release_windows(problem, times, width))
        return out


@REQUEST_SAMPLER_CLASSES.register("rows")
class RowsSampler(RequestSampler):
    """Customer records of the instance, whole or field by field (`RowsSamplerParams`)."""

    name = "rows"

    @property
    def needs_travel_times(self) -> bool:
        """Checking feasibility needs travel times."""
        return self.params.infeasible != "keep"

    @property
    def drops(self) -> bool:
        """With ``infeasible: drop``."""
        return self.params.infeasible == "drop"

    def _feasible(
        self,
        problem: BoundProblem,
        release: float,
        request: Mapping[str, float],
        travel_times: NDArray[np.float64],
    ) -> bool:
        capacities = [vt.capacity for vt in problem.vehicle_types if vt.capacity is not None]
        if capacities and request["demand"] > max(capacities) + 1e-9:
            return False
        site = int(request["site"])
        start = release + float(travel_times[0, site])
        if problem.instance.time_windows is not None and "time_windows" in problem.spec.constraints:
            start = max(start, request["tw_open"])
            if start > request["tw_close"] + 1e-9:
                return False
        back = start + request["service_time"] + float(travel_times[site, 0])
        return back <= depot_close(problem) + 1e-9

    def sample(
        self,
        problem: BoundProblem,
        times: NDArray[np.float64],
        streams: StreamFactory,
        travel_times: NDArray[np.float64] | None,
    ) -> dict[str, NDArray[np.float64]]:
        """Rows from ``dynamics.row``; widths (if any) from ``dynamics.time_window_width``."""
        instance = problem.instance
        nodes = customers(problem)
        k = times.size
        site_rng = streams.generator("dynamics.row")
        own = self.params.fields == "independent"
        rngs = {f: streams.generator(f"dynamics.row.{f}") for f in ("window", "demand", "service")}
        width_spec = self.params.time_window
        from_row = width_spec == "from_row" and instance.time_windows is not None
        width = None
        if instance.time_windows is not None and not isinstance(width_spec, str):
            width = _scalar(
                problem,
                "time_window.width",
                width_spec.width,
                streams.generator("dynamics.time_window_width"),
                k,
            )
        windows = release_windows(problem, times, width)
        service_times = (
            instance.service_times
            if instance.service_times is not None
            else np.zeros(instance.n_nodes)
        )

        def draw(i: int) -> dict[str, float]:
            site = int(nodes[site_rng.integers(nodes.size)])
            row = {f: int(nodes[r.integers(nodes.size)]) if own else site for f, r in rngs.items()}
            window = windows["tw_open"][i], windows["tw_close"][i]
            if from_row:
                assert instance.time_windows is not None
                window = tuple(instance.time_windows[row["window"]])
            return {
                "site": float(site),
                "demand": float(instance.demands[row["demand"]]),
                "service_time": float(service_times[row["service"]]),
                "tw_open": float(window[0]),
                "tw_close": float(window[1]),
            }

        rows: list[dict[str, float]] = []
        keep = np.ones(k)
        for i, t in enumerate(times):
            request = draw(i)
            if self.params.infeasible != "keep":
                assert travel_times is not None
                tries = 1
                feasible = self._feasible(problem, float(t), request, travel_times)
                while not feasible and self.params.infeasible == "redraw":
                    if tries >= MAX_REDRAWS:
                        raise InstanceError(
                            f"instance {instance.name!r}: no feasible request at time {float(t)} "
                            f"after {MAX_REDRAWS} draws (`request_class.infeasible: redraw`)"
                        )
                    request = draw(i)
                    tries += 1
                    feasible = self._feasible(problem, float(t), request, travel_times)
                keep[i] = feasible
            rows.append(request)
        names = ("site", "demand", "service_time", "tw_open", "tw_close")
        out = {name: np.array([row[name] for row in rows], dtype=float) for name in names}
        out.update(_at_sites(problem, out["site"].astype(np.int64)))
        if self.drops:
            out["keep"] = keep
        return out
