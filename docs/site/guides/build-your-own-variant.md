# Build your own VRP variant

FleetGym is designed so that a new variant is mostly configuration and data. A variant has a
**model** (YAML: what exists and how it behaves) and **instances** (every number, in files that
follow an instance schema); see {doc}`../concepts/instances`. This guide builds one in steps: the
model from YAML alone, then your own instance schema and instances, then a custom distribution,
constraint and recourse rule, and finally a plugin package. Every file shown here is in
[`examples/05_custom_variant`](https://github.com/moda707/fleetgym/tree/main/examples/05_custom_variant)
and runs in the test suite; the notebook there (`custom_variant.ipynb`) walks through the same
steps interactively, with tests of each block, a custom policy and a fair comparison.

## Step 1: a model from YAML only

Most variants need no code. Start from the closest family and change what differs. The model says
*what* exists; the numbers stay in the instances.

```yaml
id: SVRP-Fleet-v1
extends: SVRP-v1                        # stochastic demands, detour-to-depot recourse
meta: {name: Stochastic demands with a fixed fleet, status: experimental}
fleet: {sizing: fixed, multi_trip: true}               # the instances give the vehicles
decisions:
  routing: {decide: next_node, by: agent, when: vehicle_free}   # vehicles act concurrently
constraints:
  capacity: {}
  route_duration: {mode: soft}                         # limit from the instance; excess = overtime
recourse:
  capacity_failure: {serve: what_fits, remainder: outsource, per_unit: {from_instance: courier_price}}
objective: {distance: 1.0, outsourcing: 1.0, overtime: 2.0, unserved: 200.0}
```

```bash
fleetgym validate svrp-fleet.yaml     # errors name the file and the key path
fleetgym show svrp-fleet.yaml         # the resolved spec, with every default
```

Things you can change without code: the network (Euclidean with rounding, or a matrix), the fleet
(sizing, multi-trip routes, reload time, the end-of-day rule), constraints (capacity, hard or soft
time windows and duration limits, shifts), what is uncertain and when it is revealed, requests
arriving during the day, the recourse (`{serve, remainder}`), the decision interface and epochs,
the objective (weights or a lexicographic order), and multi-agent settings.

## Step 2: your instance schema and instances

If your variant needs numbers the core schema does not have, extend it:

```{literalinclude} ../../../examples/05_custom_variant/rural-parcels.schema.yaml
:language: yaml
```

Then write the generator that makes your instances: a subclass of one of the classes in
`fleetgym.data.generation` ({doc}`generate-instances`). Each hook returns one part of the
instance in your schema, including the distribution of each uncertain value, and `generate`
writes them as an instance set (files plus a manifest with checksums, the generator's class, its
parameters and the seed):

```{literalinclude} ../../../examples/05_custom_variant/instances.py
:language: python
:start-at: "class Villages"
```

## Step 3: a custom distribution

Register a parameter model (validated from the instance or YAML) and a sampler. The sampler draws
one value per node from the random generator it is given, so scenarios stay reproducible and
sources stay independent.

```{literalinclude} ../../../examples/05_custom_variant/plugins.py
:language: python
:start-at: "# 1. A distribution"
:end-before: "# 2. A constraint"
```

## Step 4: a custom constraint

A constraint masks infeasible customers for the vehicle that decides (it sees only known
information) and can report soft-violation costs. It reads its numbers from the instance
(`self.problem.value(...)`).

```{literalinclude} ../../../examples/05_custom_variant/plugins.py
:language: python
:start-at: "# 2. A constraint"
:end-before: "# 3. A recourse rule"
```

A constraint can also keep its own state (`init_state`, changed in `update` when a vehicle arrives at a
customer and when a service starts or ends) and limit **waiting** with `allow_wait`:

```{literalinclude} ../../../examples/23_decision_layers/plugins.py
:language: python
:start-at: "# 3. A limit on waiting"
```

```yaml
# needs plugin: max_waits (registered above)
constraints: {max_waits: {max: 3}}
```

The limit counts only while the vehicle has something else to do: at the depot with nothing to serve, it
may always wait. To forbid waiting at customers, return `info.vehicle(vehicle).node == 0`. What `info`
offers is listed in {doc}`../reference/state`.

## Step 5: a custom recourse rule

A recourse rule decides what happens when a revealed demand does not fit: serve what fits first or
not (`serve_first`), then restock (`"return_to_depot"`), outsource (`"outsource"`), leave the rest
open (`"split"`), or return `None` to let the policy decide. It may also restock preventively
(`after_service`).

```{literalinclude} ../../../examples/05_custom_variant/plugins.py
:language: python
:start-at: "# 3. A recourse rule"
```

## Step 6: use them in YAML and run

```{literalinclude} ../../../examples/05_custom_variant/my_variant.yaml
:language: yaml
```

```{literalinclude} ../../../examples/05_custom_variant/custom_variant.py
:language: python
:start-at: "spec = fg.load_spec"
:end-before: "# ## 5. A policy of your own"
```

The independent validator checks the physics of every episode, custom rules included (loads,
restock trips, outsourcing costs, revealed values). Custom constraints are not known to the
validator: test them with your own checks.

## More extension points

A decision of another kind, combined with the routing, is a **decision layer**: {doc}`decision-layers`.

Seven more kinds register the same way: a decorator names the plugin (and, optionally, its
parameter model) on a subclass of the kind's base class.

| Register with | Subclass | Chosen in the spec by |
| --- | --- | --- |
| `fg.register_arrival_process` | `fg.ArrivalProcess`: `sample(rng, start, end)` | `dynamics.arrivals.process` |
| `fg.register_routing_rule` | `fg.RoutingRule`: `insert(info, rules, anchors, plans, node, vehicles)` | `decisions.routing` |
| `fg.register_request_sampler` | `fg.RequestSampler`: `sample(problem, times, streams, travel_times)` | `dynamics.request_class.sample` |
| `fg.register_request_rule` | `fg.RequestRule`: `accept(info, node)` | `decisions.requests.by` (`{rule: <name>}`) |
| `fg.register_plan_generator` | `fg.PlanGenerator`: `propose(info, rules, anchors, plans, node, vehicles, k, rng)` | `decisions.routing.generator` (`{name: <name>}`) |
| `fg.register_observation` | `fg.ObservationBuilder`: `space`, `build(info, epoch, action_mask)` | not in the spec: `fg.make(spec, observation=...)` ({doc}`state-representation`) |
| `fg.register_cost_component` | `fg.CostComponent`: `cost(row, info)` | its name in `objective` |

```python
import fleetgym as fg

@fg.register_cost_component("my.stops")
class Stops(fg.CostComponent):
    """One unit per service start."""

    def cost(self, row, info):
        return 1.0 if row["kind"] == "service_start" else 0.0
```

A **request sampler** draws the requests of the day when the built-in ones do not fit. Here each
delivery window opens some time after the order, at the next full hour:

```python
from fleetgym.spec.models import FrozenModel


class SlotParams(FrozenModel):
    width: float = 60.0


@fg.register_request_sampler("my.next_hour", params=SlotParams)
class NextHour(fg.RequestSampler):
    """A random customer, delivered in the first full hour after the order."""

    def sample(self, problem, times, streams, travel_times):
        instance = problem.instance
        site = streams.generator("my.site").integers(1, instance.n_nodes, size=times.size)
        opens = 60.0 * np.ceil(times / 60.0)
        return {
            "x": instance.coords[site, 0],
            "y": instance.coords[site, 1],
            "site": site.astype(float),
            "demand": instance.demands[site],
            "service_time": np.zeros(times.size),
            "tw_open": opens,
            "tw_close": opens + self.params.width,
        }
```

```yaml
# needs plugin: my.next_hour (registered above)
dynamics: {request_class: {sample: my.next_hour, width: 30}}
```

```yaml
# needs plugin: my.stops (registered above)
objective: {distance: 1.0, my.stops: 5.0}
```

Rules, builders and cost components receive the information state (what the decision maker knows),
never the simulator state. `check_non_anticipativity` compares observations, masks and the routing
rule's insertions on forks of the episode, so a plugin that reaches hidden values is caught.
Arrival processes must have independent increments: forks redraw the arrivals after the current
time with a fresh call to `sample`. Give a cost component a `validator=` function (the episode's
total from the event-log rows and the instance) so the independent validator recomputes it;
without one, report cards list it under `unvalidated_costs`. Parameters of routing rules and cost
components cannot be set in specs yet: they are built with their defaults.

## Use a plugin file on the command line

In Python, import the file that registers your plugins before `fg.make`. Every `fleetgym` command takes
it as an option: `fleetgym validate my.yaml --plugins plugins.py`.

## Step 7: share it as a plugin

Put the schema, the registrations and the instance code in a package and expose the registrations
through the `fleetgym.plugins` entry point; they load automatically when a config names them.

```toml
# pyproject.toml of your package
[project.entry-points."fleetgym.plugins"]
my_variants = "my_variants.plugins:register"
```

```python
# my_variants/plugins.py
def register() -> None:
    from my_variants import constraints, distributions, recourse  # noqa: F401
```

Ship your YAML files and schema with the package and load them by path, publish your instance sets
(with their manifests), or contribute a preset to FleetGym.

## Checklist for a new variant

- [ ] `fleetgym validate` passes, and the spec hash is recorded with your results.
- [ ] Instances follow your schema, and the instance set's manifest is published with your results.
- [ ] Episodes validate: `fleetgym.testing.validator.validate(log, spec, instance, scenario=...)`.
- [ ] Observations do not leak hidden values: `fleetgym.testing.non_anticipativity.check_non_anticipativity(env)`.
- [ ] Baselines run on it: `fleetgym eval my.yaml --instances my_set --baseline nearest`.
- [ ] If you change a published variant's dynamics or defaults, give it a new `-vN`.
- [ ] Custom cost components have a `validator=` function, or are reported as unvalidated.
- [ ] Custom neural modules pass `fleetgym.testing.module_checker.check_module` ({doc}`training`).
