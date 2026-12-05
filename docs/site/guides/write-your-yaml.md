# Write the YAML for your problem

A FleetGym problem is one YAML file (the **spec**): what the vehicles are, which rules routes obey,
what is random and when it becomes known, who decides what, and what is minimized. The numbers
(coordinates, demands, windows, distribution parameters) live in **instances**, so one spec runs
on many instances.

This page walks you through the spec one question at a time. Answer each question about your
problem; each answer gives the keys to write. Every key and every allowed value is listed in the
{doc}`../reference/spec`. Every YAML block on this page is loaded by FleetGym's tests.

```{tip}
Start from the family closest to your problem and change only what differs (`extends`). A child
config deep-merges into its parent; `null` deletes an inherited key (`distance: null` removes an
inherited objective weight). In YAML flow maps (`{...}`) a comma ends the value: quote text that
contains commas, `meta: {name: "Dynamic VRP, accept or reject"}`.
```

## 0. Start from a family

| Your problem | Start from |
| --- | --- |
| Capacitated VRP, everything known | `CVRP-v1` |
| VRP with time windows, everything known | `VRPTW-v1` |
| Demands (or service, travel times) random, revealed on the way | `SVRP-v1` |
| Requests arriving during the day | `DVRP-v1` |

```yaml
# base: none
extends: VRPTW-v1
id: MyVRPTW-v1
meta: {name: My time-window variant, references: [solomon1987]}
```

`id` names your environment (`Name-v<number>`); `meta` is documentation only (never hashed).

## 1. Where are the customers, and how far apart?

| Your data | Write |
| --- | --- |
| Coordinates; distance is the straight line | `network: {type: euclidean}` |
| A benchmark's own convention (CVRPLIB rounds to integers, Solomon keeps decimals) | `network: {type: euclidean, rounding: from_instance}` (the families' default) |
| Coordinates; distances always rounded to integers | `network: {type: euclidean, rounding: nearest_int}` |
| Coordinates; travel time = distance / speed, rounded up to whole minutes | `network: {type: euclidean, speed: 0.4167, time_rounding: ceil}` |
| A distance (and maybe a travel-time) matrix | `network: {type: matrix}` |

```yaml
# base: CVRP-v1
network: {type: euclidean, rounding: none, speed: 1.0}
```

## 2. What is the fleet?

| Your problem says | Write |
| --- | --- |
| As many vehicles as needed | `fleet: {sizing: unlimited}` |
| Exactly K vehicles, all available | `fleet: {sizing: fixed}` and a `count` |
| At most K vehicles | `fleet: {sizing: limited}` and a `count` |
| A vehicle may go back to the depot, reload and leave again | `fleet: {multi_trip: true}` (optionally `reload_time`) |
| One vehicle that reloads and continues (single-vehicle VRPSD) | `fleet: {sizing: fixed, multi_trip: true}` with `count: 1` |
| A vehicle ends its day only when no customer is reachable | `fleet: {end_route: when_nothing_reachable}` |
| A working day from 0 to 480 | `fleet: {shift: [0, 480]}` |
| Each vehicle used costs 100 | a `fixed_cost: 100` in its type |

Vehicle types come from the instance by default (`types: from_instance`: capacity and count). Or
write them:

```yaml
# base: CVRP-v1
fleet:
  sizing: fixed
  types:
    - {name: van, capacity: 100, count: 3}
    - {name: truck, capacity: 200, count: 1, fixed_cost: 50}
```

```{note}
With a `fixed` or `limited` fleet and the agent routing, some customers may stay unserved, so the
objective **must** price them: an `unserved` weight (or `served_demand`, or outsourcing). Building
the environment fails without it, even when your policy always serves everyone (step 8).
```

## 3. Which rules must routes obey?

| Your problem says | Write under `constraints` |
| --- | --- |
| Vehicles have a capacity | `capacity: {}` |
| Customers have time windows that cannot be missed | `time_windows: {mode: hard}` |
| Lateness is allowed but penalized | `time_windows: {mode: soft}` and `lateness` in the objective |
| A vehicle may not wait for a window to open | `time_windows: {waiting: forbidden}` |
| Early service allowed but penalized (no waiting) | `time_windows: {mode: soft, early: serve}` and `earliness` in the objective |
| The depot has no closing time | `time_windows: {depot: ignore}` |
| A route may last at most T | `route_duration: {max: T}` (or `max: depot_due_time`) |
| Overtime allowed but penalized | `route_duration: {mode: soft}` and `overtime` in the objective |

```yaml
# base: CVRP-v1
constraints:
  capacity: {}
  time_windows: {mode: hard, waiting: allowed}
  route_duration: {mode: hard, max: 480}
```

## 4. What is random, and when do you learn it?

Each random parameter is a **source** (`demand`, `service_time`, `travel_time`) with a
distribution (`dist`) and the moment its value becomes known (`revealed`):

| Your problem says | `revealed` |
| --- | --- |
| Known before the day starts | `a_priori` |
| Known when the customer calls (released) | `on_request` |
| Known when a vehicle leaves for the customer | `on_departure` |
| Known when the vehicle arrives (stochastic demands, VRPSD) | `on_arrival` |
| A service time is known when service ends | `on_completion` (service time only) |
| A travel time is known when the arc has been driven | `on_arrival` (travel time only) |

```yaml
# base: CVRP-v1
uncertainty:
  demand: {dist: poisson, mean: from_instance, revealed: on_arrival}
```

`mean: from_instance` reads each customer's demand from the instance as the Poisson mean. The
distribution may also come from each instance (its `distributions` block): then write only
`demand: {revealed: on_arrival}`. Before a value is revealed, the agent sees its mean
(`forecast: mean`, the default) or nothing (`forecast: none`).

Common distributions (all, with their parameters, in the
[catalogue](../reference/spec.md#catalogue-distributions)):

| Distribution | Parameters | Typical use |
| --- | --- | --- |
| `poisson` | `mean` | Integer demands |
| `normal`, `truncated_normal` | `mean`, `std` (and `low`, `high`) | Demands, service times |
| `uniform` | `low`, `high` | Anything bounded |
| `discrete_uniform` | `center`, `half_width`, `floor` | Integer demands around a mean |
| `scaled_categorical` | `scale`, `factors`, `probs` | "Low, medium, high" multiples of a base value |
| `gamma`, `lognormal`, `weibull`, `exponential` | see catalogue | Service and travel times |
| `discrete_triangular` | `low`, `mode`, `high`, `step` | Service times on a grid |
| `gamma_per_distance` | `shape`, `scale` | Travel times growing with arc length |

```yaml
# base: CVRP-v1
uncertainty:
  service_time: {dist: gamma, shape: 2.0, mean: 5.0, revealed: on_completion}
  travel_time: {dist: gamma_per_distance, shape: 1.0, scale: 1.0, revealed: on_arrival}
constraints:
  capacity: {}
  time_windows: {mode: soft}
objective: {distance: 1.0, lateness: 1.0}
```

## 5. Do requests arrive during the day?

If some customers call during the day, add `dynamics`. The arrival process and the request
attributes can be given here or in each instance.

| Your problem says | Write under `dynamics` |
| --- | --- |
| Requests arrive at a constant rate | `arrivals: {process: poisson, rate: 0.1}` |
| The rate changes over the day | `arrivals: {process: nhpp, profile: {breaks: [0, 240, 480], rates: [0.2, 0.05]}}` |
| No request after time 400 | `cutoff: 400` |
| At most 100 requests per day (observations are padded to it; the customers known at the start do not count) | `max_requests: 100` |
| A request attribute is a constant, not random (demand 10) | `request_class: {demand: {dist: fixed, value: 10}}` |
| Locations drawn like the instance's customers | `request_class: {location: {dist: kde, data: from_instance}}` |
| A window of 60 to 120 after the call | `request_class: {time_window_width: {dist: uniform, low: 60, high: 120}}` |
| Some requests cancel | `cancellations: {dist: bernoulli, p: 0.1}` |
| The customers known at the start must be served | `initial_requests: mandatory` |

```yaml
# base: DVRP-v1
dynamics:
  arrivals: {process: poisson, rate: 0.1}
  cutoff: 400
  max_requests: 100
  request_class:
    location: {dist: kde, data: from_instance}
    demand: {dist: categorical, values: [5, 10], probs: [0.7, 0.3]}
    time_window_width: {dist: uniform, low: 60, high: 120}
```

## 6. What happens when a vehicle cannot serve as planned?

With random demands a vehicle can arrive with too little load (`capacity_failure`). Say what it
delivers first (`serve`) and what happens to the rest (`remainder`):

| Your problem says | Write under `recourse` |
| --- | --- |
| Serve what fits, go back to the depot, come back and finish | `capacity_failure: {serve: what_fits, remainder: come_back}` |
| Go back first, then serve all of it | `capacity_failure: {serve: none, remainder: come_back}` |
| Serve what fits, a third party delivers the rest at a price | `capacity_failure: {serve: what_fits, remainder: outsource, per_unit: 2.0}` |
| Serve what fits; the rest waits for any vehicle (split delivery) | `capacity_failure: {serve: what_fits, remainder: open}` |
| The policy decides at the failure | `capacity_failure: {serve: what_fits, remainder: ask}` |

```yaml
# base: SVRP-v1
recourse:
  capacity_failure: {serve: what_fits, remainder: come_back}
```

## 7. Who decides what, and when?

The agent is your policy (a learned one, a heuristic, a solver). Pick the row that describes what
your policy decides:

| Your policy decides | Write under `decisions` |
| --- | --- |
| The next customer of each vehicle | `interface: next_node` (the default) |
| Accept or reject each new request; a heuristic inserts it | `interface: accept_reject, routing: cheapest_insertion` |
| Which vehicle takes each new request; a heuristic inserts it | `interface: assign, routing: cheapest_insertion` |
| Accept or reject each request **and** the next customer of each vehicle | `requests: {decide: accept_reject}`, `routing: {action: next_node}` |
| The vehicle of each request (binding) **and** the next customer | `requests: {decide: assign}`, `routing: {action: next_node}`, `commitment: vehicle` |
| One of K plans a heuristic proposes for each request (route-based MDP) | `requests: {decide: accept_reject}`, `routing: {action: plan_choice, candidates: K}` |
| Which pending requests leave now, every P time units | `epochs: periodic, period: P`, `routing: {action: dispatch}`, `commitment: route` |

And when it decides (`epochs`): `on_event` (when a vehicle is free or a request arrives) or
`sequential` (static problems: one vehicle builds its whole route, then the next). With requests,
`requests.when` says whether they are decided at once (`on_release`) or at the vehicle's next
arrival (`on_vehicle_arrival`, as in Ulmer et al.).

```yaml
# base: DVRP-v1
decisions:
  epochs: on_event
  requests: {decide: accept_reject, by: agent}
  routing: {by: agent, action: next_node}
  commitment: next_stop
objective: {distance: 1.0, rejected: 50.0, unserved: 100.0}
```

```yaml
# base: DVRP-v1
decisions:
  epochs: on_event
  requests: {decide: accept_reject, by: agent}
  routing: {by: agent, action: plan_choice, candidates: 8}
```

`commitment` says what a decision fixes: the next stop (`next_stop`), the vehicle of a request
(`vehicle`), or a whole dispatched route (`route`). Your own heuristics plug in as rules: routing
rules, request rules and plan generators ({doc}`build-your-own-variant`).

## 8. What do you minimize?

A weighted sum of cost components, or a lexicographic order:

```yaml
# base: VRPTW-v1
objective: {lexicographic: [vehicles, distance]}
```

| You count | Component |
| --- | --- |
| Distance driven / time driven | `distance` / `time` |
| Vehicles used | `vehicles` |
| Requests rejected / left unserved | `rejected` / `unserved` |
| Lateness / earliness / waiting / overtime | `lateness` / `earliness` / `waiting` / `overtime` |
| Outsourcing | `outsourcing` |
| Demand delivered, as a revenue | `served_demand` with a negative weight |

Rules of thumb: a fleet that can leave customers unserved needs `unserved`; requests that can be
rejected need `rejected`; soft windows need `lateness` (and `earliness` with `early: serve`).

## 9. Where are the numbers?

Pass instances when you make the environment, or name them in the spec:

```yaml
# base: CVRP-v1
instance_source: {type: files, paths: [my_instances/]}
```

```yaml
# base: VRPTW-v1
instance_source: {type: collection, collection: solomon/100, name: r101}
```

The benchmark collections (`cvrplib/X`, `solomon/100`) and their instance names are listed in
the [catalogue](../reference/spec.md#catalogue-collections). Any value can be read from the
instance: `{from_instance: <field>}` (see the top of the {doc}`../reference/spec`). Your own instance fields are declared in an instance schema
({doc}`../concepts/instances`).

## 10. Check it

```bash
fleetgym validate my.yaml        # the spec, then builds the environment (with --instance FILE,
                                 # or the spec's instance_source)
fleetgym show my.yaml            # the resolved spec, with every default
fleetgym explain my.yaml         # the spec as a decision problem in plain words
```

Read `fleetgym explain` next to your paper's model section: the information (what is known when),
the decision epochs, what an action means and what is paid should match it.

```python
import numpy as np
import fleetgym as fg
from fleetgym.testing.strategies import random_masked_rollout
from fleetgym.testing.validator import validate

env = fg.make("my.yaml")
random_masked_rollout(env, np.random.default_rng(0), seed=0)
assert validate(env.event_log, env.problem_spec, env.base_instance, scenario=env.scenario).ok
```

`fleetgym validate` checks the spec alone first; the checks that need an instance (an objective
that prices unserved requests, the instance's fields, the fleet against the decisions) run when it
builds the environment, so give it an instance. If an error names a key
(`decisions.routing: ...`), the {doc}`../reference/spec` lists that key's allowed values. Features that are designed but not built yet raise `NotInScopeError` naming them.
