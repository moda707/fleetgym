"""Distribution and uncertainty specs.

A distribution is written flat in YAML, ``{dist: <name>, <params>}``. An uncertain parameter adds
when its value is revealed: ``{dist: poisson, mean: from_instance, revealed: on_arrival}``.

Each parameter model states its parameterization explicitly, because numpy and scipy conventions
differ. The samplers implementing them live in `fleetgym.uncertainty` (M5).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from enum import StrEnum
from typing import Annotated, Any, ClassVar, Literal

from pydantic import (
    Field,
    GetJsonSchemaHandler,
    PositiveInt,
    ValidationError,
    model_serializer,
    model_validator,
)
from pydantic.json_schema import JsonSchemaValue, WithJsonSchema
from pydantic_core import CoreSchema

from fleetgym.spec.models.base import (
    FlatPluginModel,
    FrozenModel,
    InstanceRef,
    NonNegativeOrSource,
    NumberOrSource,
    PositiveOrSource,
    plugin_variants_schema,
    reraise_nested,
)
from fleetgym.spec.registries import DISTRIBUTIONS, UNCERTAINTY_SOURCES, PluginEntry

__all__ = [
    "DistSpec",
    "Revelation",
    "UncertainSpec",
]

Probability = Annotated[float, Field(ge=0.0, le=1.0)]
PositiveFloat = Annotated[float, Field(gt=0.0)]

_PROB_TOL = 1e-9


class Revelation(StrEnum):
    """When the realization of an uncertain parameter becomes known to the agent."""

    NEVER = "never"
    A_PRIORI = "a_priori"
    ON_REQUEST = "on_request"
    ON_DEPARTURE = "on_departure"
    ON_ARRIVAL = "on_arrival"
    ON_COMPLETION = "on_completion"


# --------------------------------------------------------------------------- parameter models


class FixedParams(FrozenModel):
    """Degenerate distribution: always ``value``.

    Attributes
    ----------
    value
        The value (a number, or read from the instance: see `from_instance`).
    """

    value: NumberOrSource


class UniformParams(FrozenModel):
    """Continuous uniform on ``[low, high)``.

    Attributes
    ----------
    low
        Lower bound, included (a number, or read from the instance: see `from_instance`).
    high
        Upper bound, excluded; larger than `low` (a number, or read from the instance: see
        `from_instance`).
    """

    low: NumberOrSource
    high: NumberOrSource

    @model_validator(mode="after")
    def _ordered(self) -> UniformParams:
        if isinstance(self.low, float) and isinstance(self.high, float) and self.low >= self.high:
            raise ValueError(f"`low` ({self.low}) must be smaller than `high` ({self.high})")
        return self


class NormalParams(FrozenModel):
    """Normal with mean ``mean`` and standard deviation ``std``.

    Attributes
    ----------
    mean
        Mean (a number, or read from the instance: see `from_instance`).
    std
        Standard deviation, positive (a number, or read from the instance: see `from_instance`).
    """

    mean: NumberOrSource
    std: PositiveOrSource


class TruncatedNormalParams(FrozenModel):
    """Normal(``mean``, ``std``) conditioned on ``low <= X <= high``.

    ``mean`` and ``std`` are the parameters of the untruncated normal, not the moments of the
    truncated one. At least one bound is required.

    Attributes
    ----------
    mean
        Mean of the untruncated normal (a number, or read from the instance: see `from_instance`).
    std
        Standard deviation of the untruncated normal, positive (a number, or read from the instance:
        see `from_instance`).
    low
        Lower truncation bound (none: unbounded below). At least one of `low` and `high` is
        required.
    high
        Upper truncation bound (none: unbounded above); larger than `low`.
    """

    mean: NumberOrSource
    std: PositiveOrSource
    low: float | None = None
    high: float | None = None

    @model_validator(mode="after")
    def _bounds(self) -> TruncatedNormalParams:
        if self.low is None and self.high is None:
            raise ValueError("at least one of `low` and `high` is required")
        if self.low is not None and self.high is not None and self.low >= self.high:
            raise ValueError(f"`low` ({self.low}) must be smaller than `high` ({self.high})")
        return self


class LogNormalParams(FrozenModel):
    """Log-normal: ``X = exp(mu + sigma * Z)`` with ``Z`` standard normal.

    ``mu`` and ``sigma`` are the parameters of the underlying normal, not the mean and standard
    deviation of ``X``.

    Attributes
    ----------
    mu
        Mean of the underlying normal (of log X).
    sigma
        Standard deviation of the underlying normal, positive.
    """

    mu: float
    sigma: PositiveFloat


class GammaParams(FrozenModel):
    """Gamma with shape ``shape`` and mean ``mean`` (scale = mean / shape).

    Attributes
    ----------
    shape
        Shape k, positive.
    mean
        Mean, positive; the scale is mean / shape (a number, or read from the instance: see
        `from_instance`).
    """

    shape: PositiveFloat
    mean: PositiveOrSource


class WeibullParams(FrozenModel):
    """Weibull with shape ``shape`` and scale ``scale``: ``P(X > x) = exp(-(x / scale)^shape)``.

    Attributes
    ----------
    shape
        Shape k, positive.
    scale
        Scale lambda, positive (a number, or read from the instance: see `from_instance`).
    """

    shape: PositiveFloat
    scale: PositiveOrSource


class ExponentialParams(FrozenModel):
    """Exponential with mean ``mean`` (rate = 1 / mean).

    Attributes
    ----------
    mean
        Mean, positive; the rate is 1 / mean (a number, or read from the instance: see
        `from_instance`).
    """

    mean: PositiveOrSource


class PoissonParams(FrozenModel):
    """Poisson with mean ``mean``.

    Attributes
    ----------
    mean
        Mean (rate), non-negative (a number, or read from the instance: see `from_instance`).
    """

    mean: NonNegativeOrSource


class BernoulliParams(FrozenModel):
    """Bernoulli: 1 with probability ``p``, else 0.

    Attributes
    ----------
    p
        Probability of 1, in [0, 1].
    """

    p: Probability


def _check_probabilities(probs: tuple[float, ...], n_values: int) -> None:
    if len(probs) != n_values:
        raise ValueError(f"`probs` has {len(probs)} entries but `values` has {n_values}")
    if any(p < 0 for p in probs):
        raise ValueError("`probs` must be non-negative")
    total = math.fsum(probs)
    if abs(total - 1.0) > _PROB_TOL:
        raise ValueError(f"`probs` must sum to 1 (got {total!r})")


class CategoricalParams(FrozenModel):
    """Discrete distribution on ``values`` with probabilities ``probs`` (summing to 1).

    Attributes
    ----------
    values
        The possible values.
    probs
        Their probabilities, one per value, non-negative, summing to 1.
    """

    values: tuple[float, ...] = Field(min_length=1)
    probs: tuple[float, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _probs(self) -> CategoricalParams:
        _check_probabilities(self.probs, len(self.values))
        return self


class DiscreteUniformParams(FrozenModel):
    """Discrete uniform on the integers ``center - w, ..., center + w``.

    The half width is ``w = min(half_width, center - floor)`` per element, so no value falls below
    ``floor`` (no bound when ``floor`` is omitted); a center at or below ``floor`` (such as a
    depot's zero demand) is always the value itself. Every value has probability ``1 / (2 w + 1)``
    and the mean is ``center``. ``center`` must be an integer (per element, possibly
    ``from_instance``). Example (Gendreau, Laporte and Seguin 1995, as used by Dastpak et al.):
    ``{center: from_instance, half_width: 5, floor: 1}`` gives ``5 +- 4``, ``10 +- 5``, ``15 +- 5``.

    Attributes
    ----------
    center
        Center of the range (a number, or read from the instance: see `from_instance`).
    half_width
        Half width w, a non-negative integer.
    floor
        Lowest value allowed: the half width shrinks per element so no value falls below it (none:
        no floor).
    """

    center: NumberOrSource
    half_width: int = Field(ge=0)
    floor: float | None = None


class ScaledCategoricalParams(FrozenModel):
    """``scale * factors[i]`` with probability ``probs[i]``.

    ``scale`` is a number or a per-element value (for example ``from_instance``: each customer's
    expected demand); the mean is ``scale * sum(factors * probs)``. Example (Goodson, Thomas and
    Ohlmann 2016, low variability): ``factors: [0.5, 1, 1.5]``, ``probs: [0.05, 0.9, 0.05]``.

    Attributes
    ----------
    scale
        The base value multiplied by each factor (a number, or read from the instance: see
        `from_instance`).
    factors
        Multipliers of `scale`.
    probs
        Their probabilities, one per factor, summing to 1.
    """

    scale: NumberOrSource
    factors: tuple[float, ...] = Field(min_length=1)
    probs: tuple[float, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _probs(self) -> ScaledCategoricalParams:
        _check_probabilities(self.probs, len(self.factors))
        return self


class EmpiricalParams(FrozenModel):
    """Resample observed ``values`` with replacement, uniformly or with ``weights``.

    Attributes
    ----------
    values
        Observed values to resample, or `from_instance`.
    weights
        Optional resampling weights, one per value, non-negative, not all zero (not with `values:
        from_instance`).
    """

    values: tuple[float, ...] | InstanceRef
    weights: tuple[float, ...] | None = None

    @model_validator(mode="after")
    def _weights(self) -> EmpiricalParams:
        if self.weights is not None:
            if isinstance(self.values, InstanceRef):
                raise ValueError("`weights` cannot be combined with `values: from_instance`")
            if len(self.weights) != len(self.values) or any(w < 0 for w in self.weights):
                raise ValueError("`weights` must be non-negative, one per value")
            if not any(w > 0 for w in self.weights):
                raise ValueError("at least one weight must be positive")
        return self


class NodesParams(FrozenModel):
    """An instance customer node, for request locations (ADR 0030).

    The request is placed at the drawn node (its site): on Euclidean networks at the node's
    coordinates, on matrix networks at the node's row of the matrix. Two requests at one node stay
    two requests.

    Attributes
    ----------
    weights
        Probability weight of each node (none: every customer equally likely), or
        `{from_instance: <field>}` (a node field; depots get weight 0). Non-negative, not all zero.
    """

    weights: tuple[float, ...] | InstanceRef | None = None

    @model_validator(mode="after")
    def _weights(self) -> NodesParams:
        w = self.weights
        if isinstance(w, tuple) and (any(x < 0 for x in w) or not any(x > 0 for x in w)):
            raise ValueError("`weights` must be non-negative and not all zero")
        return self


class KDEParams(FrozenModel):
    """Gaussian kernel density estimate fitted to ``data`` (points of any dimension).

    ``bandwidth`` is ``"scott"``, ``"silverman"`` or a positive factor, with the meaning of
    ``scipy.stats.gaussian_kde``'s ``bw_method``.

    Attributes
    ----------
    data
        Points to fit (a list of points of one dimension), or `from_instance` (the instance's
        customer coordinates for request locations).
    bandwidth
        `scott`, `silverman`, or a positive number (scipy's `gaussian_kde` factor).
    """

    data: InstanceRef | tuple[tuple[float, ...], ...]
    bandwidth: Literal["scott", "silverman"] | PositiveFloat = "scott"


class DiscreteTriangularParams(FrozenModel):
    """Triangular on ``[low, high]`` with mode ``mode``, discretized on a grid of ``step``.

    The grid is ``low, low + step, ..., high``. Each grid point gets the probability of its cell
    ``[x - step/2, x + step/2]`` (clipped to ``[low, high]``) under the continuous triangular
    density, so every grid point is possible.
    Example (Errico et al. 2018, Basic family, R and RC classes): ``low: 8, mode: 10, high: 12,
    step: 0.1``.

    Attributes
    ----------
    low
        Lowest value.
    mode
        Most likely value, with low <= mode <= high.
    high
        Highest value, larger than `low`.
    step
        Grid step; (high - low) must be a whole number of steps.
    """

    low: float
    mode: float
    high: float
    step: PositiveFloat

    @model_validator(mode="after")
    def _order(self) -> DiscreteTriangularParams:
        if not self.low <= self.mode <= self.high or not self.low < self.high:
            raise ValueError("need low <= mode <= high and low < high")
        cells = (self.high - self.low) / self.step
        if abs(cells - round(cells)) > 1e-6:
            raise ValueError("(high - low) must be a whole number of steps")
        return self


class AffineContextParams(FrozenModel):
    """``base + coef . context + noise``, clipped below at ``lower`` (ADR 0031).

    The value at each node (or arc, for travel times) is its ``base`` plus the dot product of
    ``coef`` with the ``terms`` of the realized global source ``context`` (a vector of ``size``
    values), plus a draw of ``noise``. With ``relative: true`` the effects and the noise are
    shares of the base: ``base * (1 + coef . terms + noise)``. Demand, service time and travel
    time need ``lower`` (their values cannot be negative).

    Attributes
    ----------
    context
        The name of a global uncertainty source (``scope: global``).
    base
        The value without context: a number, or a node field of the instance (`from_instance`).
    coef
        The effect of each term: a number (one term), one number per term, a node field of the
        instance (one term, one coefficient per node), or a table with one row of coefficients
        per node (per arc, row by row, for travel times), usually given by the instance
        (``distributions.<source>``).
    terms
        ``linear``: the context values. ``products``: the products of every two of them, squares
        included, in the order ``w1 w1, w1 w2, ..., w2 w2, ...`` (``k (k + 1) / 2`` terms).
    noise
        A scalar distribution added to each value (none: no noise).
    relative
        Whether ``coef`` and ``noise`` are shares of ``base``.
    lower
        Values below it are set to it (none: no bound).
    """

    context: str = Field(min_length=1)
    base: float | InstanceRef
    coef: float | tuple[float, ...] | tuple[tuple[float, ...], ...] | InstanceRef
    terms: Literal["linear", "products"] = "linear"
    # The schema of a nested distribution would recurse into every distribution: an object here.
    noise: Annotated[
        DistSpec | None,
        WithJsonSchema(
            {"type": ["object", "null"], "description": "A scalar distribution {dist: <name>, ...}"}
        ),
    ] = None
    relative: bool = False
    lower: float | None = None

    @property
    def rows(self) -> bool:
        """True if ``coef`` is a table (one row per node or arc)."""
        return isinstance(self.coef, tuple) and any(isinstance(c, tuple) for c in self.coef)

    def n_terms(self, size: int) -> int:
        """The number of terms of a context of ``size`` values."""
        return size * (size + 1) // 2 if self.terms == "products" else size


class GammaPerDistanceParams(FrozenModel):
    """Travel time of an arc of length ``d``: Gamma with shape ``shape * d`` and scale ``scale``.

    The sum of ``d`` independent unit-distance times Gamma(shape, scale) (Taş, Dellaert, van Woensel
    and de Kok 2012, eq. 14-17): mean ``shape * scale * d``, variance ``shape * scale**2 * d``,
    coefficient of variation per unit distance ``1 / sqrt(shape)``. Only for ``travel_time``; its
    mean must equal the network's travel time (``shape * scale = 1 / speed``).

    Attributes
    ----------
    shape
        Shape per unit of distance: an arc of length d has shape `shape * d`.
    scale
        Scale of the Gamma, positive.
    """

    shape: PositiveFloat
    scale: PositiveFloat


class NormalMixtureParams(FrozenModel):
    """Isotropic normal clusters.

    A center is drawn with probability ``weights`` (equal by default), then each coordinate is
    ``Normal(center, std)``.

    Centers are points of any one dimension (``[[5, 5], [5, 15]]`` for request locations, or
    ``[[3], [8]]`` for a scalar). Example (Ulmer et al., three clusters, large area):
    ``centers: [[5, 5], [5, 15], [15, 10]]``, ``std: 1``, ``weights: [1, 2, 1]``.

    Attributes
    ----------
    centers
        Cluster centers, points of one dimension (two-dimensional for request locations).
    std
        Standard deviation of every coordinate around its center, positive.
    weights
        Probability of each center (none: equal), non-negative, not all zero.
    """

    centers: tuple[tuple[float, ...], ...] = Field(min_length=1)
    std: PositiveFloat
    weights: tuple[float, ...] | None = None

    @model_validator(mode="after")
    def _shape(self) -> NormalMixtureParams:
        if len({len(c) for c in self.centers}) != 1 or not self.centers[0]:
            raise ValueError("all `centers` must have the same, positive dimension")
        if self.weights is not None:
            if len(self.weights) != len(self.centers) or any(w < 0 for w in self.weights):
                raise ValueError("`weights` must be non-negative, one per center")
            if not any(w > 0 for w in self.weights):
                raise ValueError("at least one weight must be positive")
        return self


_BUILTINS: tuple[tuple[str, type[FrozenModel], str], ...] = (
    ("fixed", FixedParams, "Always the same value (deterministic case)"),
    ("uniform", UniformParams, "Continuous uniform on [low, high)"),
    ("normal", NormalParams, "Normal(mean, std)"),
    ("truncated_normal", TruncatedNormalParams, "Normal(mean, std) truncated to [low, high]"),
    ("lognormal", LogNormalParams, "exp(mu + sigma Z)"),
    ("gamma", GammaParams, "Gamma with shape and mean"),
    ("weibull", WeibullParams, "Weibull with shape and scale"),
    ("exponential", ExponentialParams, "Exponential with mean"),
    ("poisson", PoissonParams, "Poisson with mean"),
    ("bernoulli", BernoulliParams, "1 with probability p, else 0"),
    ("categorical", CategoricalParams, "Discrete values with probabilities"),
    ("discrete_uniform", DiscreteUniformParams, "Integers center +- half width, equally likely"),
    ("scaled_categorical", ScaledCategoricalParams, "Multiples of a scale with probabilities"),
    ("empirical", EmpiricalParams, "Resampling of observed values"),
    ("kde", KDEParams, "Gaussian kernel density estimate"),
    ("nodes", NodesParams, "An instance customer node (request locations only)"),
    ("normal_mixture", NormalMixtureParams, "Isotropic normal clusters with weights"),
    ("discrete_triangular", DiscreteTriangularParams, "Triangular discretized on a grid"),
    ("gamma_per_distance", GammaPerDistanceParams, "Arc travel time Gamma(shape * d, scale)"),
    ("affine_context", AffineContextParams, "base + coef . context + noise (a context source)"),
)
for _name, _model, _description in _BUILTINS:
    DISTRIBUTIONS.register(_name, PluginEntry(_model, description=_description))


class _NoParams(FrozenModel):
    """Marker for registries whose entries carry no parameters."""


for _name, _description in (
    ("demand", "Customer demand"),
    ("service_time", "Service duration at a customer"),
    (
        "travel_time",
        "Travel time of each arc, revealed on arrival: gamma_per_distance, or any scalar "
        "distribution per arc (its mean is the expected time)",
    ),
):
    UNCERTAINTY_SOURCES.register(_name, PluginEntry(_NoParams, description=_description))
for _name, _description in (
    ("presence", "Whether a known customer requests service (stochastic customers, after v0.1)"),
    ("station_wait", "Waiting time at a charging station (EV module)"),
    ("energy_consumption", "Noise on energy consumption (EV module)"),
    ("breakdown", "Vehicle breakdowns"),
):
    UNCERTAINTY_SOURCES.register(
        _name, PluginEntry(_NoParams, reserved=True, description=_description)
    )


# --------------------------------------------------------------------------- spec models


class DistSpec(FlatPluginModel):
    """A distribution written flat in YAML: ``{dist: <name>, <params>}``."""

    discriminator: ClassVar[str] = "dist"
    registry = DISTRIBUTIONS


AffineContextParams.model_rebuild()


_UNCERTAIN_KEYS = ("revealed", "forecast", "scope", "size")


class UncertainSpec(FrozenModel):
    """An uncertain parameter: a distribution plus when its realization is revealed.

    YAML forms (flat)::

        demand: {revealed: on_arrival}           # the instance gives the distribution
        demand: {dist: poisson, mean: from_instance, revealed: on_arrival}

    Attributes
    ----------
    dist
        The distribution of the parameter, or ``None``: each instance gives it in its
        ``distributions`` block (ADR 0023).
    revealed
        When the realization becomes known to the agent. ``a_priori``: at the start of the
        episode. ``on_request``: when the request is released (at the start for customers known
        then). ``on_departure``: when a vehicle leaves for the customer. ``on_arrival``: when a
        vehicle arrives there (for ``travel_time``: when the arc has been driven, the only choice).
        ``on_completion``: when service ends (service times only). ``never``: not used by the
        built-in sources. Demand: ``a_priori``, ``on_request``, ``on_departure`` or
        ``on_arrival``; service time: those or ``on_completion``.
    forecast
        What the agent sees before the realization: nothing, or the distribution's mean.
    scope
        What one draw covers: ``node`` (one value per node: the default for ``demand`` and
        ``service_time``), ``arc`` (one per arc: ``travel_time``) or ``global`` (one draw for the
        whole episode, of ``size`` values: a context such as the weather, which other sources
        use through ``{source: <name>}`` parameters or ``affine_context``). A source with a name
        of your own must be ``global``.
    size
        The number of values of a global source (default 1).
    """

    dist: DistSpec | None = None
    revealed: Revelation
    forecast: Literal["none", "mean"] = "mean"
    scope: Literal["global", "node", "arc"] | None = None
    size: PositiveInt | None = None

    @model_validator(mode="after")
    def _size(self) -> UncertainSpec:
        if self.size is not None and self.scope != "global":
            raise ValueError("`size` applies to `scope: global` sources only")
        return self

    @model_validator(mode="wrap")
    @classmethod
    def _flatten_in(cls, data: Any, handler: Callable[[Any], Any]) -> Any:
        if isinstance(data, Mapping) and "correlated_with" in data:
            raise ValueError(
                "`correlated_with` was removed (ADR 0031): declare a context source with "
                "`scope: global` and use it in the parameters (`{source: <name>}`, or the "
                "`affine_context` distribution)"
            )
        if isinstance(data, Mapping) and isinstance(data.get("dist"), str):
            dist_part = {k: v for k, v in data.items() if k not in _UNCERTAIN_KEYS}
            try:
                dist = DistSpec.model_validate(dist_part)
            except ValidationError as exc:
                raise reraise_nested(exc, cls.__name__) from None
            rest = {k: data[k] for k in _UNCERTAIN_KEYS if k in data}
            return handler({"dist": dist, **rest})
        return handler(data)

    @model_serializer(mode="wrap")
    def _flatten_out(self, handler: Callable[[Any], Any]) -> dict[str, Any]:
        out = dict(self.dist.model_dump(mode="json")) if self.dist is not None else {}
        out["revealed"] = str(self.revealed)
        out["forecast"] = self.forecast
        if self.scope is not None:
            out["scope"] = self.scope
        if self.size is not None:
            out["size"] = self.size
        return out

    @classmethod
    def __get_pydantic_json_schema__(
        cls, core_schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        extra = {
            "revealed": {"enum": [r.value for r in Revelation]},
            "forecast": {"enum": ["none", "mean"]},
            "scope": {"enum": ["global", "node", "arc"]},
            "size": {"type": "integer", "minimum": 1},
        }
        schema = plugin_variants_schema(DISTRIBUTIONS, "dist", handler, extra_properties=extra)
        for variant in schema["oneOf"]:
            variant["required"] = [*variant["required"], "revealed"]
        schema["oneOf"].append(
            {
                "type": "object",
                "description": "The distribution comes from each instance",
                "properties": extra,
                "required": ["revealed"],
                "additionalProperties": False,
            }
        )
        return schema
