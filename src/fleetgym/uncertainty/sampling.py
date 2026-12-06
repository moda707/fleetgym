"""Sampling scenarios from a bound problem (architecture rules 5 and 6).

Each source draws from its own stream, ``StreamFactory(seed).generator("uncertainty.<source>")``,
keyed by the source name, so adding or changing one source never changes another source's draws.
A source draws one value per node; depot values are then set to their deterministic values
(demand 0, the instance's service time), and customer values are checked for validity. The
``travel_time`` source draws one value per arc from the network's distances (``distances``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fleetgym.errors import ConfigError
from fleetgym.spec.binding import BoundProblem
from fleetgym.spec.models import DistSpec
from fleetgym.spec.models.problem import sampling_order
from fleetgym.uncertainty.distributions import Distribution, build_distribution, gamma_arc_times
from fleetgym.uncertainty.scenario import Scenario
from fleetgym.uncertainty.streams import StreamFactory

__all__ = [
    "CONTEXT_PREFIX",
    "arc_values",
    "context_values",
    "deterministic_values",
    "distribution_at",
    "distributions",
    "expected_arc_times",
    "per_arc",
    "realize",
    "resample_unrevealed",
    "sample_scenario",
]


#: Prefix of the scenario columns of global (context) sources.
CONTEXT_PREFIX = "context."


def _resolved(problem: BoundProblem, path: str, value: Any, context: Mapping[str, Any]) -> Any:
    """``value`` with instance and source references replaced by their values."""
    if path in problem.refs:
        return problem.refs[path]
    if isinstance(value, Mapping) and set(value) == {"source"}:
        name = str(value["source"])
        if name not in context:
            raise ConfigError(
                f"{path}: the context source {name!r} has no value yet",
                source=problem.spec.source,
                key_path=path,
            )
        return float(np.asarray(context[name], dtype=float).ravel()[0])
    if isinstance(value, Mapping) and "dist" in value:  # a nested distribution (noise)
        return {k: _resolved(problem, f"{path}.{k}", v, context) for k, v in value.items()}
    return value


def distribution_at(
    problem: BoundProblem,
    path: str,
    dist: DistSpec,
    context: Mapping[str, NDArray[np.float64]] | None = None,
) -> Distribution:
    """The sampler of the distribution at spec path ``path``, with references resolved.

    Parameters that refer to the instance are resolved by binding (``problem.refs``); a
    ``{source: <name>}`` parameter takes the realized value of that global source in
    ``context`` (and ``affine_context``'s ``context`` its vector); the others are the
    distribution's own values, from the spec or from the instance's ``distributions``.
    """
    values = context or {}
    fields = dist.params.model_dump()
    params = {key: _resolved(problem, f"{path}.{key}", v, values) for key, v in fields.items()}
    if dist.name == "affine_context":
        name = str(params["context"])
        if name not in values:
            raise ConfigError(
                f"{path}.context: the context source {name!r} has no value yet",
                source=problem.spec.source,
                key_path=f"{path}.context",
            )
        params["context"] = np.asarray(values[name], dtype=float)
        table, n = params["coef"], problem.instance.n_nodes
        if isinstance(table, tuple) and table and isinstance(table[0], tuple):
            rows = n * n if path.endswith(".travel_time") else n
            if len(table) != rows:
                raise ConfigError(
                    f"`coef` has {len(table)} rows; expected one for each of the {rows} "
                    f"{'arcs' if rows != n else 'nodes'} (a table does not combine with requests "
                    "of the day)",
                    source=problem.spec.source,
                    key_path=f"{path}.coef",
                )
    params = {k: (np.asarray(v, dtype=float) if _numeric(v) else v) for k, v in params.items()}
    return build_distribution(dist.name, params)


def context_values(scenario: Scenario) -> dict[str, NDArray[np.float64]]:
    """The realized global sources of a scenario, by source name."""
    return {
        name.removeprefix(CONTEXT_PREFIX): np.asarray(values, dtype=float)
        for name, values in scenario.values.items()
        if name.startswith(CONTEXT_PREFIX)
    }


def distributions(
    problem: BoundProblem, context: Mapping[str, NDArray[np.float64]] | None = None
) -> dict[str, Distribution]:
    """The sampler of every per-node and per-arc source, with references resolved.

    ``context`` gives the realized global sources (from the scenario); it is needed when a
    distribution uses one.
    """
    return {
        name: distribution_at(problem, f"uncertainty.{name}", problem.distributions[name], context)
        for name in problem.spec.local_uncertainty
    }


def _numeric(value: object) -> bool:
    if isinstance(value, (int, float, np.ndarray)) and not isinstance(value, bool):
        return True
    return isinstance(value, (list, tuple)) and all(
        isinstance(x, (int, float)) and not isinstance(x, bool) for x in value
    )


def deterministic_values(problem: BoundProblem, source: str) -> NDArray[np.float64]:
    """The instance's value of ``source`` per node (used at depots and when a source is fixed)."""
    instance = problem.instance
    n = instance.n_nodes
    if source == "demand":
        return np.asarray(instance.demands, dtype=float)
    if source == "service_time":
        return (
            np.asarray(instance.service_times, dtype=float)
            if instance.service_times is not None
            else np.zeros(n)
        )
    raise KeyError(source)


def realize(problem: BoundProblem, source: str, draws: NDArray[np.float64]) -> NDArray[np.float64]:
    """Turn raw draws (one per node) into realized values.

    Depot values are replaced by their deterministic values.

    Raises
    ------
    ConfigError
        If a customer value is negative or not finite (the distribution's support is wrong for
        this source).
    """
    values = np.array(draws, dtype=float)
    depots = problem.instance.n_depots
    values[:depots] = deterministic_values(problem, source)[:depots]
    bad = ~np.isfinite(values) | (values < 0)
    if np.any(bad):
        node = int(np.flatnonzero(bad)[0])
        raise ConfigError(
            f"{source} drew {values[node]} at node {node}; {source} values must be finite and "
            "non-negative, so use a distribution with that support (for example truncated_normal "
            "with low: 0)",
            source=problem.spec.source,
            key_path=f"uncertainty.{source}",
        )
    return values


def per_arc(dist: Distribution) -> Distribution:
    """``dist`` with arc-field parameters (``(n, n)`` arrays) flattened row-major (ADR 0040)."""
    dist.params = {
        k: (v.ravel() if isinstance(v, np.ndarray) and v.ndim == 2 else v)
        for k, v in dist.params.items()
    }
    return dist


def arc_values(problem: BoundProblem, draws: NDArray[np.float64]) -> NDArray[np.float64]:
    """Per-arc draws (row-major) with a zero diagonal, checked finite and non-negative."""
    n = problem.instance.n_nodes
    values = np.array(draws, dtype=float).reshape(n, n)
    np.fill_diagonal(values, 0.0)
    if np.any(~np.isfinite(values) | (values < 0)):
        raise ConfigError(
            "travel_time drew a negative or non-finite time; use a distribution with that support",
            source=problem.spec.source,
            key_path="uncertainty.travel_time",
        )
    return values.ravel()


def expected_arc_times(problem: BoundProblem, dist: Distribution) -> NDArray[np.float64]:
    """Each arc's mean travel time (``(n, n)``, zero diagonal): what masks use (option (a))."""
    n = problem.instance.n_nodes
    return arc_values(problem, per_arc(dist).mean(n * n)).reshape(n, n)


def _context(problem: BoundProblem, streams: StreamFactory) -> dict[str, NDArray[np.float64]]:
    """Draw the global sources in dependency order, each from its own stream."""
    out: dict[str, NDArray[np.float64]] = {}
    spec = problem.spec
    for name in sampling_order(spec.uncertainty):
        uncertain = spec.uncertainty[name]
        dist = problem.distributions[name]
        sampler = distribution_at(problem, f"uncertainty.{name}", dist, out)
        values = sampler.sample(streams.generator(f"uncertainty.{name}"), uncertain.size or 1)
        if not np.all(np.isfinite(values)):
            raise ConfigError(
                f"the context source {name!r} drew non-finite values",
                source=spec.source,
                key_path=f"uncertainty.{name}",
            )
        out[name] = np.asarray(values, dtype=float)
    return out


def _draw(
    problem: BoundProblem,
    streams: StreamFactory,
    distances: NDArray[np.float64] | None,
    context: Mapping[str, NDArray[np.float64]] | None = None,
) -> dict[str, NDArray[np.float64]]:
    """Draw every source: the global ones (unless ``context`` gives them), then the others."""
    n = problem.instance.n_nodes
    realized = dict(context) if context is not None else _context(problem, streams)
    out = {f"{CONTEXT_PREFIX}{name}": values for name, values in realized.items()}
    for name, dist in distributions(problem, realized).items():
        rng = streams.generator(f"uncertainty.{name}")
        if name == "travel_time":
            if dist.name == "gamma_per_distance":
                if distances is None:
                    raise ValueError("travel_time needs the network's distances")
                out[name] = gamma_arc_times(dist.params, distances, rng).ravel()
            else:
                out[name] = arc_values(problem, per_arc(dist).sample(rng, n * n))
        else:
            out[name] = realize(problem, name, dist.sample(rng, n))
    return out


def sample_scenario(
    problem: BoundProblem, seed: int, *, distances: NDArray[np.float64] | None = None
) -> Scenario:
    """Sample the scenario of an episode from its seed.

    ``distances`` (the network's distance matrix) is needed when ``travel_time`` is uncertain.
    """
    values = _draw(problem, StreamFactory(seed), distances)
    return Scenario(problem.spec_hash, problem.instance_hash, values, seed=seed)


def resample_unrevealed(
    problem: BoundProblem,
    scenario: Scenario,
    revealed: Mapping[str, NDArray[np.bool_]],
    seed: int,
    *,
    distances: NDArray[np.float64] | None = None,
) -> Scenario:
    """A scenario that keeps revealed values and redraws the others from ``seed``.

    This is what a non-anticipative planner may assume about the future (`FleetGymEnv.fork`).
    Global (context) sources are revealed at the start: they are kept, and the other sources are
    redrawn given them (ADR 0031).
    """
    context = context_values(scenario)
    fresh = _draw(problem, StreamFactory(seed), distances, context)
    values = {
        name: (
            np.where(revealed[name], scenario[name], fresh[name])
            if name in revealed and name in fresh
            else scenario[name]  # context (revealed at the start) and the requests of the day
        )
        for name in scenario.sources
    }
    return Scenario(problem.spec_hash, problem.instance_hash, values, seed=None)
