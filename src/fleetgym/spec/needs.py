"""What a problem needs from its instances, and a generator template with exactly those parts.

FleetGym chooses no numbers: the instances come from the user's data or generator. `instance_needs`
lists what a spec reads from an instance and why; `generator_template` writes the skeleton of a
generator class for it, to be filled in by the user.
"""

from __future__ import annotations

from dataclasses import dataclass

from fleetgym.data.instance import Instance
from fleetgym.errors import InstanceError
from fleetgym.spec.binding import instance_references
from fleetgym.spec.models import ProblemSpec

__all__ = ["Need", "generator_template", "instance_needs", "missing"]

#: Instance fields written by a hook of their own; every other field belongs to `fields`.
_HOOKS = {
    "coords": "nodes",
    "customer_coords": "nodes",
    "distance_matrix": "nodes",
    "demands": "demands",
    "capacity": "fleet",
    "n_vehicles": "fleet",
    "vehicle_types": "fleet",
    "time_windows": "time_windows",
    "depot_due_time": "time_windows",
    "service_times": "service_times",
}
_DERIVED = {"customer_coords": "coords", "depot_due_time": "time_windows"}


@dataclass(frozen=True)
class Need:
    """One thing a spec reads from every instance.

    Attributes
    ----------
    field
        The instance field (``distributions.<source>`` for a distribution).
    hook
        The method of a generator class that provides it.
    why
        The key of the spec that asks for it.
    required
        Whether the problem cannot be played without it.
    """

    field: str
    hook: str
    why: str
    required: bool = True

    def met_by(self, instance: Instance) -> bool:
        """Whether ``instance`` has it."""
        if self.field.startswith("distributions."):
            return self.field.removeprefix("distributions.") in instance.distributions
        if self.field == "vehicle_types":
            return bool(instance.vehicle_types)
        if self.field.startswith("vehicle_types."):
            key = self.field.removeprefix("vehicle_types.")
            types = instance.vehicle_types
            return bool(types) and all(vt.get(key) is not None for vt in types)
        try:
            instance.get(self.field)
        except InstanceError:
            return False
        return True


def instance_needs(spec: ProblemSpec) -> list[Need]:
    """Everything ``spec`` reads from an instance, each field once, in the order of the hooks."""
    found: dict[str, Need] = {}

    def need(field: str, why: str, hook: str | None = None, *, required: bool = True) -> None:
        field = _DERIVED.get(field, field)
        found.setdefault(field, Need(field, hook or _HOOKS.get(field, "fields"), why, required))

    matrix = spec.network.name == "matrix"
    need("distance_matrix" if matrix else "coords", f"network.type: {spec.network.name}")
    need("demands", "every instance has them (0 where a node has no demand)")
    if spec.fleet.from_instance:
        need("vehicle_types", "fleet.types")
        if "capacity" in spec.constraints:
            need("vehicle_types.capacity", "constraints.capacity", "fleet")
        if spec.fleet.sizing != "unlimited":
            need("vehicle_types.count", f"fleet.sizing: {spec.fleet.sizing}", "fleet")
    if "time_windows" in spec.constraints:
        need("time_windows", "constraints.time_windows")
    if spec.fleet.shift == "from_instance":
        need("shift_end", "fleet.shift")
    for path, key in instance_references(spec):
        need(key, path)
    for name, uncertain in spec.uncertainty.items():
        if uncertain.dist is None:
            need(f"distributions.{name}", f"uncertainty.{name}", "distributions")
    dyn = spec.dynamics
    if dyn is not None:
        if dyn.arrivals is None:
            need("distributions.arrivals", "dynamics.arrivals", "dynamics")
        request = dyn.request_class
        if request.name == "attributes":
            for attribute in ("location", "demand"):
                if request.attribute(attribute) is None:
                    path = f"dynamics.request_class.{attribute}"
                    # Without a demand, a request of the day has demand 0.
                    given = attribute == "location"
                    need(f"distributions.request.{attribute}", path, "dynamics", required=given)
    order = ("nodes", "demands", "fleet", "time_windows", "service_times", "fields")
    ranks = {hook: i for i, hook in enumerate((*order, "distributions", "dynamics"))}
    return sorted(found.values(), key=lambda n: ranks[n.hook])


_SHAPES = {
    "coords": "x and y of every node, the depot first: an array of shape (customers + 1, 2)",
    "distance_matrix": "distances between all nodes: an array (customers + 1, customers + 1)",
    "time_windows": "[open, close] per node, the depot's first: an array (customers + 1, 2)",
    "service_times": "service time per node, 0 at the depot: an array of length customers + 1",
}


def _todo(what: str, indent: str = "        ") -> str:
    return f"{indent}raise NotImplementedError('TODO: {what}')\n"


def generator_template(spec: ProblemSpec, name: str = "MyInstances") -> str:
    """Python code of a generator class with one method per thing ``spec`` needs.

    Every method says what it must return and raises ``NotImplementedError`` until it is written.
    Check the result with `fleetgym.testing.instance_checker.check_instances`.
    """
    needs = instance_needs(spec)
    by_hook: dict[str, list[Need]] = {}
    for n in needs:
        by_hook.setdefault(n.hook, []).append(n)
    bases = [
        base
        for hook, base in (
            ("distributions", "StochasticGenerator"),
            ("dynamics", "DynamicGenerator"),
        )
        if hook in by_hook
    ] or ["DeterministicGenerator"]
    origin = spec.id or spec.source or "your spec"
    out = [
        f'"""Instances for {origin}. Replace every TODO with your own data or random draws.\n\n'
        "`rng` is a NumPy random generator: use it for every draw, so that a seed gives the same\n"
        'instances again. Values you need in several methods can be stored in `parts`.\n"""\n\n'
        "import numpy as np\n\n"
        f"from fleetgym.data import {', '.join(sorted(bases))}\n\n\n"
        f"class {name}({', '.join(bases)}):\n"
        '    """What these instances are, and where the numbers come from."""\n\n'
        "    def __init__(self, customers=20):\n"
        "        self.customers = customers  # your own parameters; they are saved with the set\n"
    ]

    def method(hook: str, args: str, doc: str, body: str) -> None:
        out.append(f'\n    def {hook}(self, {args}):\n        """{doc}"""\n{body}')

    for hook in ("nodes", "demands", "fleet", "time_windows", "service_times", "fields"):
        wanted = by_hook.get(hook, [])
        if hook == "nodes":
            field = wanted[0].field
            method(
                hook,
                "parts, rng",
                f"{_SHAPES[field][0].upper()}{_SHAPES[field][1:]}.",
                _todo(f'return {{"{field}": ...}}'),
            )
        elif hook == "demands":
            expected = "demand" in spec.uncertainty
            kind = "Expected demand" if expected else "Demand"
            method(
                hook,
                "parts, rng",
                f"{kind} per node, 0 at the depot: an array of length customers + 1.",
                _todo("return an array"),
            )
        elif hook == "fleet":
            keys = [n.field.split(".")[-1] for n in wanted if n.field != "vehicle_types"]
            if any(n.field.startswith("vehicle_types") for n in wanted):
                inner = ", ".join(f'"{k}": ...' for k in keys)
                doc = "The vehicle types, one entry per type."
                method(
                    hook,
                    "parts, rng",
                    doc,
                    _todo(f'return {{"vehicle_types": [{{{inner}}}]}}'),
                )
            elif keys:
                inner = ", ".join(f'"{k}": ...' for k in keys)
                method(hook, "parts, rng", "The fleet.", _todo(f"return {{{inner}}}"))
            else:
                doc = "The spec defines the fleet: nothing to add."
                method(hook, "parts, rng", doc, "        return {}\n")
        elif wanted and hook == "fields":
            reasons = "; ".join(f"{n.field} (for `{n.why}`)" for n in wanted)
            inner = ", ".join(f'"{n.field}": ...' for n in wanted)
            method(hook, "parts, rng", f"Other values: {reasons}.", _todo(f"return {{{inner}}}"))
        elif wanted:
            doc = f"{_SHAPES[hook][0].upper()}{_SHAPES[hook][1:]}."
            method(hook, "parts, rng", doc, _todo("return an array"))
    for hook in ("distributions", "dynamics"):
        wanted = by_hook.get(hook, [])
        if wanted:
            entries = [n.field.removeprefix("distributions.") for n in wanted]
            first = "process" if entries[0] == "arrivals" else "dist"
            inner = ", ".join(
                f'"{e}": {{"{"process" if e == "arrivals" else "dist"}": ...}}' for e in entries
            )
            what = "values" if hook == "distributions" else "requests of the day"
            doc = f"How the random {what} are drawn: {', '.join(entries)} (`{first}` names it)."
            optional = [n.field.removeprefix("distributions.") for n in wanted if not n.required]
            if optional:
                doc += f" 0 if left out: {', '.join(optional)}."
            method(hook, "instance, rng", doc, _todo(f"return {{{inner}}}"))
    return "".join(out)


def missing(spec: ProblemSpec, instance: Instance) -> list[Need]:
    """The needs of ``spec`` that ``instance`` does not meet."""
    return [n for n in instance_needs(spec) if n.required and not n.met_by(instance)]
