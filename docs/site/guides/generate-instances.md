# Generate instances

FleetGym ships no instance data and chooses no numbers for you: the instances of your problem come
from your data or from a generator you write. A generator is a class with one method (a **hook**)
per part of an instance. You subclass the class closest to your data and override the hooks; the
class runs them in order, validates each instance against its schema, and writes an instance set
whose manifest records the generator, its parameters and the seed. Every environment reads the
resulting instances the same way, whatever produced them.

| Your instances | Subclass | Hooks to write |
| --- | --- | --- |
| Everything known (CVRP, VRPTW) | `DeterministicGenerator` | `nodes`, `demands`, `fleet` (and `time_windows`, `service_times`, `fields` if needed) |
| Uncertain values with a distribution (VRPSD, random times) | `StochasticGenerator` | the above, and `distributions` |
| Requests arriving during the day | `DynamicGenerator` | the above, and `dynamics` |
| Both | `class Day(StochasticGenerator, DynamicGenerator)` | both `distributions` and `dynamics` |
| A benchmark changed for your paper (a transform) | any of them, with `read` | only the hooks that change |

All classes are in `fleetgym.data` (module `fleetgym.data.generation`).

**Start from a template.** `fleetgym template my.yaml --out my_instances.py` writes the class for your problem, with the hooks it
needs and a TODO in each. **Then check it**: `fleetgym validate my.yaml --instances my_instances.py:MyInstances` lists what is
missing or wrong, with the hook to change. **Then use it**: `instances=MyInstances()` in `fg.make`, `fg.make_vec` and
`make_sb3_vec` gives a new instance every episode, with no files. Write a set with `generate` when you want to keep or share
the instances, for example the test set of a paper.

## The hooks

`DeterministicGenerator` builds an instance in this order; each hook receives `parts` (a dict with
`source`, the read instance or `None`, and what the earlier hooks returned) and its own random
generator `rng`:

| Hook | Returns |
| --- | --- |
| `nodes(parts, rng)` | `{"coords": (N, 2) array}` and/or `{"distance_matrix": (N, N)}`, optionally `n_depots` (default 1) and `edge_weight_type` |
| `demands(parts, rng)` | demand per node, 0 at depots |
| `fleet(parts, rng)` | `{"vehicle_types": [{"capacity": ..., "count": ...}]}` (or `capacity` and `n_vehicles`) |
| `time_windows(parts, rng)` | `[open, close]` per node, or `None` (the default) |
| `service_times(parts, rng)` | service time per node, or `None` (the default) |
| `fields(parts, rng)` | other fields of the schema: global values (`max_route_duration`, `cutoff`) and node arrays |
| `distributions(instance, rng)` | `StochasticGenerator`: the instance's `distributions` block |
| `dynamics(instance, rng)` | `DynamicGenerator`: `arrivals`, `request.location`, `request.demand`, ..., `cancellation`, or a `requests` table to replay |

A hook may store values in `parts` for later hooks (for example each customer's cluster, for a
node field). Without a read instance, `nodes`, `demands` and `fleet` must be written; the others
default to absent. The generator's public attributes are its parameters: they go to the manifest,
so keep them JSON-serializable.

## A first generator

```python
import numpy as np
from fleetgym.data import DeterministicGenerator


class UniformSquare(DeterministicGenerator):
    """Customers uniform in a 100 x 100 square, depot in the middle, demands 1..9."""

    def __init__(self, customers: int = 20, capacity: float = 50.0) -> None:
        self.customers, self.capacity = customers, capacity

    def nodes(self, parts, rng):
        return {"coords": np.vstack([[50.0, 50.0], rng.uniform(0, 100, (self.customers, 2))])}

    def demands(self, parts, rng):
        return np.concatenate([[0.0], rng.integers(1, 10, size=self.customers)])

    def fleet(self, parts, rng):
        return {"vehicle_types": [{"capacity": self.capacity}]}


data = UniformSquare(customers=50).generate(100, seed=0, folder="instances/train")
```

`generate(n, seed, folder)` writes the set; `instances(n, seed)` returns the instances without
writing them; `apply(source)` builds one instance from an instance you already have.

**Randomness.** Instance `i` and hook `h` draw from their own stream, keyed by `(i, h)` and the
seed. The same seed gives the same instances; changing one hook (say, the demand distribution)
leaves every other hook's draws unchanged; instance 3 is the same whether you generate 5 or 500.

## Uncertain values and requests

```python
from fleetgym.data import DynamicGenerator, StochasticGenerator


class PoissonSquare(StochasticGenerator, UniformSquare):
    def distributions(self, instance, rng):
        # each demand is Poisson around the instance's own demand ("demand" names the field)
        return {"demand": {"dist": "poisson", "mean": "demand"}}


class Day(DynamicGenerator, UniformSquare):
    def time_windows(self, parts, rng):
        return np.tile([0.0, 480.0], (self.customers + 1, 1))

    def dynamics(self, instance, rng):
        return {
            "arrivals": {"process": "poisson", "rate": 0.1},
            "request.location": {"dist": "nodes"},
            "request.demand": {"dist": "poisson", "mean": 5},
        }
```

`distributions` and `dynamics` fill the instance's `distributions` block, which the spec reads
when it leaves a distribution to the instance (step 4 and 5 of {doc}`write-your-yaml`). For a
recorded day, `dynamics` returns `{"requests": {"release": [...], "site": [...]}}` instead
({doc}`../concepts/instances`).

## Transform a benchmark

Read a benchmark file with `read_instance(fetch(collection, name))`. The file is downloaded once and
checked:

```python
from fleetgym.data import read_instance
from fleetgym.data.download import fetch

r101 = read_instance(fetch("solomon/100", "r101"))
```

A paper often changes a benchmark: Solomon's instances with another capacity, a shift and random
travel times (Taş et al. 2012). `read` returns the benchmark instance; every hook keeps the read
instance's values unless you override it:

```{literalinclude} ../../../examples/16_vrptw_tas/instances.py
:language: python
:start-at: "class TasInstances"
:end-before: "def tas_instance"
```

The examples' generators are worked examples of each kind: `UniformSquare` (01), `PoissonSquare`
(02), `Day` (03), `Villages` with its own schema (05), `UlmerDays` (15), `TasInstances` (16) and
`ErricoInstances` (17).

## Scenarios are not generated

A generator produces instances: data and distribution parameters. The realized values of an
episode (the demands that occur, the requests that arrive) are drawn by FleetGym per episode from
those distributions, because a planning policy's forks must redraw the hidden future given what is
revealed, which only the simulator can do. Seeds fix the realizations: every policy evaluated on
the same seeds sees the same days ({doc}`../concepts/uncertainty`).
