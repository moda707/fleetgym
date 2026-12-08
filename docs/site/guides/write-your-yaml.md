# Write the YAML for your problem

A FleetGym problem is one YAML file (the **spec**): what the vehicles are, which rules routes obey,
what is random and when it becomes known, who decides what, and what is minimized. The numbers
(coordinates, demands, windows, distribution parameters) live in **instances**, so one spec runs
on many instances.

This page walks you through the spec one question at a time. Answer each question about your
problem; each answer gives the keys to write, and each step ends with worked examples of common
cases. Every key and every allowed value is listed in the {doc}`../reference/spec`; which
features work together is in the {doc}`../reference/support-matrix`.

Every example on this page is a complete spec: FleetGym's tests load it, build its environment on
a small instance, play an episode with random valid actions and check the episode with the
independent validator. An example starts with the family it extends (`# base: CVRP-v1` means
`extends: CVRP-v1`); copy it below an `extends:` line of your own.

```{tip}
Start from the family closest to your problem and change only what differs (`extends`). A child
config deep-merges into its parent; `null` deletes an inherited key (`route_duration: null` removes an
inherited constraint). One section is different: `objective` **replaces** the parent's, so write every
weight you want. In YAML flow maps
(`{...}`) a comma ends the value: quote text that contains commas,
`meta: {name: "Dynamic VRP, accept or reject"}`.
```

## 0. Start from a family

| Your problem | Start from | What it already sets |
| --- | --- | --- |
| Capacitated VRP, everything known | `CVRP-v1` | capacity, distance, as many vehicles as needed |
| VRP with time windows, everything known | `VRPTW-v1` | `CVRP-v1` + hard windows, routes end before the depot closes, vehicles then distance |
| Demands random, revealed on arrival (VRPSD) | `SVRP-v1` | `CVRP-v1` + demand from the instance's distribution, restock recourse |
| Requests arriving during the day | `DVRP-v1` | `VRPTW-v1` + a fixed fleet, requests from the instance's process, accept or reject with cheapest insertion |

`fleetgym show CVRP-v1` prints a family with every default.

```yaml
# base: none
extends: VRPTW-v1
id: MyVRPTW-v1
meta: {name: My time-window variant, references: [solomon1987]}
```

```yaml
# base: none
extends: SVRP-v1
id: MyVRPSD-v1
meta: {name: "VRPSD, restock recourse", references: [gendreau1996]}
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

```{note}
With time limits, masks check after each stop that the vehicle can still get home in time. That is only
right if a detour is never shorter than the direct way (the triangle inequality). Rounding travel times to
the nearest integer can break it: round up (`time_rounding: ceil`), also in your own matrices.
```

**Coordinates in the unit square, exact distances** (neural combinatorial optimization):

```yaml
# base: CVRP-v1
network: {type: euclidean, rounding: none}
```

**Distances in km, vehicles at 30 km/h, times in whole minutes** (speed 0.5 km per minute):

```yaml
# base: VRPTW-v1
network: {type: euclidean, speed: 0.5, time_rounding: ceil}
```

**A road network given as a matrix** (the instance carries the matrix):

```yaml
# base: CVRP-v1
# not run: needs an instance with a distance matrix
network: {type: matrix}
```

## 2. What is the fleet?

| Your problem says | Write |
| --- | --- |
| As many vehicles as needed | `fleet: {sizing: unlimited}` |
| Exactly K vehicles, all available | `fleet: {sizing: fixed}` and a `count` |
| At most K vehicles | `fleet: {sizing: limited}` and a `count` |
| A vehicle may go back to the depot, reload and leave again | `fleet: {multi_trip: true}` (optionally `reload_time`) |
| One trip per vehicle | `fleet: {multi_trip: false}`. Write it when requests arrive during the day and the agent routes: there, vehicles reload by default |
| One vehicle that reloads and continues (single-vehicle VRPSD) | `fleet: {sizing: fixed, multi_trip: true}` with `count: 1` |
| A vehicle ends its day only when no customer is reachable | `fleet: {end_route: when_nothing_reachable}` |
| A vehicle may end its day while another still works, so the last one serves everybody | `fleet: {end_route: while_others_work}` |
| A working day from 0 to 480 | `fleet: {shift: [0, 480]}` |
| Using fewer vehicles matters | a `vehicles` weight in the objective (step 8) |

Vehicle types come from the instance by default (`types: from_instance`: capacity and count). Or
write them; `capacity: from_instance` keeps the instance's capacity and sets only the count.

```{note}
With a `fixed` or `limited` fleet and the agent routing, some customers may stay unserved, so the
objective **must** price them: an `unserved` weight (or `served_demand`, or outsourcing). Building
the environment fails without it, even when your policy always serves everyone (step 8).
```

**Three vans of the instance's capacity:**

```yaml
# base: CVRP-v1
fleet:
  sizing: fixed
  types: [{name: van, capacity: from_instance, count: 3}]
objective: {distance: 1.0, unserved: 100.0}
```

**A mixed fleet** (three vans and one truck):

```yaml
# base: CVRP-v1
fleet:
  sizing: fixed
  types:
    - {name: van, capacity: 100, count: 3}
    - {name: truck, capacity: 200, count: 1}
objective: {distance: 1.0, unserved: 100.0}
```

**One vehicle that restocks at the depot and goes on** (single-vehicle VRPSD):

```yaml
# base: SVRP-v1
fleet:
  sizing: fixed
  multi_trip: true
  types: [{name: truck, capacity: from_instance, count: 1}]
objective: {distance: 1.0, unserved: 1000.0}
```

**A working day of 480 minutes:**

```yaml
# base: VRPTW-v1
fleet: {shift: [0, 480]}
```

```{note}
A fixed cost per vehicle (`fixed_cost` in a type) is not built in this version: building the
environment raises `NotInScopeError`. Use the `vehicles` objective weight instead.
```

## 3. Which rules must routes obey?

| Your problem says | Write under `constraints` |
| --- | --- |
| Vehicles have a capacity | `capacity: {}` |
| Customers have time windows that cannot be missed | `time_windows: {mode: hard}` |
| Lateness is allowed but penalized | `time_windows: {mode: soft}` and `lateness` in the objective |
| A vehicle may not wait for a window to open | `time_windows: {waiting: forbidden}` |
| Early service allowed but penalized (no waiting) | `time_windows: {mode: soft, early: serve}` and `earliness` in the objective |
| The depot has no closing time | `time_windows: {depot: ignore}`. With requests of the day, give the depot a closing time late enough never to matter instead |
| No service starts during a lunch hour (or other breaks) | `time_windows: {breaks: from_instance}` and the instance's `service_breaks` |
| A route may last at most T | `route_duration: {max: T}` (or `max: depot_due_time`) |
| Overtime allowed but penalized | `route_duration: {mode: soft}` and `overtime` in the objective |
| A constraint the family sets does not apply | `<name>: null` (for example `route_duration: null`) |

Time windows come from the instance (each customer's ready and due time), so the time-window
examples start from `VRPTW-v1`.

**Hard windows, early vehicles wait** (Solomon's VRPTW; what `VRPTW-v1` sets):

```yaml
# base: VRPTW-v1
constraints:
  capacity: {}
  time_windows: {mode: hard, waiting: allowed}
```

**Soft windows, lateness penalized:**

```yaml
# base: VRPTW-v1
constraints:
  capacity: {}
  time_windows: {mode: soft}
objective: {distance: 1.0, lateness: 10.0}
```

**No waiting: early and late service both penalized** (Taş et al. 2012):

```yaml
# base: VRPTW-v1
constraints:
  capacity: {}
  time_windows: {mode: soft, early: serve, waiting: forbidden}
objective: {distance: 1.0, lateness: 1.0, earliness: 0.5}
```

**Customer windows hard, but the depot never closes** (Errico et al. 2018):

```yaml
# base: VRPTW-v1
constraints:
  capacity: {}
  time_windows: {mode: hard, depot: ignore}
```

**No service during the lunch hour** (the instance gives the breaks, for example
`"service_breaks": [[240, 300]]`; a vehicle that would start a service then waits until 300):

```yaml
# base: VRPTW-v1
# not run: needs instances with `service_breaks`
constraints:
  capacity: {}
  time_windows: {mode: hard, breaks: from_instance}
```

**No time windows, routes of at most 300:**

```yaml
# base: CVRP-v1
constraints:
  capacity: {}
  route_duration: {mode: hard, max: 300}
```

**A soft duration limit, overtime paid double** (the weight is what overtime costs *on top of* the
normal cost: 1 + 1 = 2 per unit):

```yaml
# base: CVRP-v1
constraints:
  capacity: {}
  route_duration: {mode: soft, max: 100}
objective: {distance: 1.0, overtime: 1.0}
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

`mean: from_instance` reads each customer's demand from the instance as the mean. The distribution
may also come from each instance (its `distributions` block): then write only
`demand: {revealed: on_arrival}` (what `SVRP-v1` does). Before a value is revealed, the agent sees
its mean (`forecast: mean`, the default) or nothing (`forecast: none`).

```{note}
A demand revealed after the vehicle has left can exceed what it carries, so random demands need a
recourse rule (step 6). The examples start from `SVRP-v1`, which has one.
```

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
| any scalar distribution for `travel_time` | parameters may be arc fields (`{from_instance: travel_time}`) | One distribution per arc, for example around a time matrix |
| `fixed` | `value` | A constant (the deterministic case) |

**Poisson demands, the instance's demand as the mean, revealed on arrival:**

```yaml
# base: SVRP-v1
uncertainty:
  demand: {dist: poisson, mean: from_instance, revealed: on_arrival}
```

**Integer demands within 3 of the instance's, known when the vehicle leaves for the customer:**

```yaml
# base: SVRP-v1
uncertainty:
  demand: {dist: discrete_uniform, center: from_instance, half_width: 3, floor: 1, revealed: on_departure}
```

**Low, medium or high demand, and the agent sees nothing before arrival:**

```yaml
# base: SVRP-v1
uncertainty:
  demand:
    dist: scaled_categorical
    scale: from_instance
    factors: [0.5, 1.0, 1.5]
    probs: [0.25, 0.5, 0.25]
    revealed: on_arrival
    forecast: none
```

**Random service and travel times:**

```yaml
# base: CVRP-v1
uncertainty:
  service_time: {dist: gamma, shape: 2.0, mean: 5.0, revealed: on_completion}
  travel_time: {dist: gamma_per_distance, shape: 1.0, scale: 1.0, revealed: on_arrival}
```

**Travel times around the instance's time matrix** (any scalar distribution per arc; masks and
plans use each arc's mean, the instance's `travel_time` here):

```yaml
# base: VRPTW-v1
# not run: needs instances with a `travel_time` arc field
uncertainty:
  travel_time: {dist: gamma, shape: 4, mean: {from_instance: travel_time}, revealed: on_arrival}
constraints:
  capacity: {}
  time_windows: {mode: soft}
  route_duration: null
objective: {distance: 1.0, lateness: 1.0}
```

**Random service and travel times with soft time windows** (the instance's service time as the
mean):

```yaml
# base: VRPTW-v1
uncertainty:
  service_time: {dist: gamma, shape: 2.0, mean: from_instance, revealed: on_completion}
  travel_time: {dist: gamma_per_distance, shape: 1.0, scale: 1.0, revealed: on_arrival}
constraints:
  capacity: {}
  time_windows: {mode: soft, depot: ignore}
  route_duration: null
objective: {distance: 1.0, lateness: 1.0}
```

**Demands that rise and fall together** (one shared factor, such as the weather, moves every
customer's demand; the agent observes it at the start, in `obs["context"]`):

```yaml
# base: SVRP-v1
uncertainty:
  weather: {dist: normal, mean: 0, std: 1, scope: global, revealed: a_priori}
  demand:
    dist: affine_context
    context: weather
    base: from_instance
    coef: 3.0
    noise: {dist: normal, mean: 0, std: 2}
    lower: 0
    revealed: on_arrival
```

**Several weather variables and their products** (here temperature and humidity: `terms: products`
gives the three products `t t`, `t h`, `h h`, with one coefficient each; `relative: true` makes the
effects and the noise shares of the customer's own demand):

```yaml
# base: SVRP-v1
uncertainty:
  weather: {dist: uniform, low: -1, high: 1, size: 2, scope: global, revealed: a_priori}
  demand:
    dist: affine_context
    context: weather
    base: from_instance
    terms: products
    coef: [0.3, 0.1, -0.2]
    relative: true
    noise: {dist: normal, mean: 0, std: 0.1}
    lower: 0
    revealed: on_arrival
```

When every customer (or every arc, for `travel_time`) has its own coefficients, the instance gives
the distribution, with one row of coefficients per node (per arc, row by row), and the YAML keeps
only `demand: {revealed: on_arrival}`. Example `21_svrp_weather` writes such instances.

A source with a name of your own (`weather`) is a **context**: `scope: global`, drawn once per
episode (`size` values), revealed at the start. Other sources use it through `affine_context`
(`base + coef . terms + noise`, clipped at `lower`) or through any parameter written
`{source: <name>}`:

```yaml
# base: SVRP-v1
uncertainty:
  busy: {dist: uniform, low: 2, high: 8, scope: global, revealed: a_priori}
  demand: {dist: poisson, mean: {source: busy}, revealed: on_arrival}
```

```{note}
With random service or travel times a route can run late. With hard windows, a closing depot, a
hard route duration or a shift, say what happens then: step 6, *Missed time windows and late
returns*.
```

## 5. Do requests arrive during the day?

If some customers call during the day, add `dynamics` (the examples start from `DVRP-v1`). The
arrival process and the request attributes can be given here or in each instance.

| Your problem says | Write under `dynamics` |
| --- | --- |
| Requests arrive at a constant rate | `arrivals: {process: poisson, rate: 0.1}` |
| The rate changes over the day | `arrivals: {process: nhpp, profile: {breaks: [0, 240, 480], rates: [0.2, 0.05]}}` |
| No request after time 400 | `cutoff: 400`. Left out: the instance's field `cutoff`, if it has one |
| At most 100 requests per day (observations are padded to it; the customers known at the start do not count) | `max_requests: 100` |
| Extra requests beyond that are rejected rather than an error (give `rejected` a price) | `overflow: reject` |
| A request attribute is a constant, not random (demand 10) | `request_class: {demand: {dist: fixed, value: 10}}` |
| Locations anywhere in a square | `request_class: {location: {dist: uniform, low: 0, high: 100}}` (both coordinates) |
| Locations drawn like the instance's customers | `request_class: {location: {dist: kde, data: from_instance}}` |
| Locations around a few hot spots | `request_class: {location: {dist: normal_mixture, centers: [...], std: ...}}` |
| Requests come from the instance's customers (their locations) | `request_class: {location: {dist: nodes}}` |
| Each request is a whole customer record: location, demand, service time and window | `request_class: {sample: rows}` |
| Each field of a request comes from a different customer | `request_class: {sample: rows, fields: independent}` |
| A request no vehicle could serve is drawn again / never arrives | `infeasible: redraw` / `infeasible: drop` (with `sample: rows`) |
| N requests every P time units | `arrivals: {process: batch, per_period: N, period: P}` |
| Each customer calls with its own probability, in its own part of the day | `arrivals: {process: per_customer, ...}`, usually in the instance |
| The ordered goods are at the depot and must be loaded after the order (same-day delivery) | a decision layer (7p); with dispatch waves (7m) it holds by itself |
| The requests of a recorded day (historical data, a test day) | `arrivals: {process: replay}` and the table in the instance |
| Distances given as a matrix | requests at instance nodes: `nodes`, `rows`, `per_customer` or `replay` |
| A window of 60 to 120 after the call | `request_class: {time_window_width: {dist: uniform, low: 60, high: 120}}` |
| Some requests cancel | `cancellations: {dist: bernoulli, p: 0.1}` |
| The customers known at the start must be served | `initial_requests: mandatory` |
| Only the requests of the day; the instance's customers are data | `initial_requests: none` |
| Some customers are known at the start, the others are places where requests may come from | the instance field `initial_customers: K` (the first K customers are known) |

**Constant rate, locations like the instance's customers, windows of one to two hours:**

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

**A busy morning, then a quiet afternoon; the known customers must be served:**

```yaml
# base: DVRP-v1
dynamics:
  arrivals: {process: nhpp, profile: {breaks: [0, 100, 300], rates: [0.3, 0.1]}}
  cutoff: 300
  max_requests: 120
  initial_requests: mandatory
  request_class:
    location: {dist: kde, data: from_instance}
    demand: {dist: poisson, mean: 8}
```

**Only the day's requests, around two hot spots, all of the same size:**

```yaml
# base: DVRP-v1
dynamics:
  arrivals: {process: poisson, rate: 0.2}
  max_requests: 150
  overflow: reject
  initial_requests: none
  request_class:
    location: {dist: normal_mixture, centers: [[20, 20], [60, 50]], std: 8.0, weights: [0.6, 0.4]}
    demand: {dist: fixed, value: 10}
    service_time: {dist: fixed, value: 5}
```

**Requests at the instance's customers, the busiest ones more often** (each request is at one
customer node, so it also works on a distance matrix; two requests at one customer stay two
requests):

```yaml
# base: DVRP-v1
dynamics:
  arrivals: {process: poisson, rate: 0.2}
  cutoff: 300
  max_requests: 80
  overflow: reject
  initial_requests: none
  request_class:
    location: {dist: nodes}
    demand: {dist: poisson, mean: 8}
```

`location: {dist: nodes, weights: {from_instance: <field>}}` weighs each customer by an instance
field instead (for example its order frequency).

**Whole customer records every hour, only those a vehicle can still serve:**

```yaml
# base: DVRP-v1
dynamics:
  arrivals: {process: batch, per_period: 5, period: 60}
  max_requests: 40
  overflow: reject
  initial_requests: none
  request_class: {sample: rows, infeasible: redraw, time_window: from_row}
```

With `sample: rows` a request copies a customer drawn equally likely: its node, demand, service
time and (with `time_window: from_row`) its own time window. `time_window: {width: <dist>}` opens
the window at release instead. A request is dropped and drawn again when no vehicle could serve it
leaving the depot at release.

**Known customers who may or may not call** (stochastic customers; here customer 1 calls before the
day with probability 0.5 and again between 60 and 120 with probability 0.3, and customer 2 calls
between 0 and 60 with probability 0.8):

```yaml
# base: DVRP-v1
dynamics:
  arrivals:
    process: per_customer
    node: [1, 1, 2]
    start: [0, 60, 0]
    end: [0, 120, 60]
    probability: [0.5, 0.3, 0.8]
  max_requests: 3
  initial_requests: none
```

Column by column, each entry is one possible call: who, the earliest and latest time (uniform in
between), and the probability. Entries are independent, so a customer may call never, once or
several times. A request copies the customer's record (node, demand, service time, time window),
so `request_class` stays empty. `max_requests` must be at least the number of entries. With many
customers, put the table in the instance (`distributions.arrivals`) and leave `arrivals` out of
the YAML ({doc}`../concepts/instances`; example `20_dvrptw_bent` writes such instances). A planner
that samples futures (`env.fork`) gets only calls that can still come, with the probabilities
updated for the customers who have been silent so far.

**A recorded day, replayed exactly** (historical requests, or a benchmark's test days):

```yaml
# base: DVRP-v1
# not run: needs instances with a `requests` table
dynamics:
  arrivals: {process: replay}
  max_requests: 300
```

The instance carries the day as a table in its `distributions` block: `release` (release times)
and `site` (customer nodes), and optionally `demand`, `service_time`, `tw_open`, `tw_close` (else
the site's own values) ({doc}`../concepts/instances`). Nothing is random: every episode on that
instance is the same day.

**Requests on a distance matrix:**

```yaml
# base: DVRP-v1
# not run: needs instances with a distance matrix
network: {type: matrix}
dynamics:
  max_requests: 80
  request_class:
    location: {dist: nodes}
```

On a matrix network every request must be at an instance node (`nodes`, `rows`, `per_customer` or
`replay`): a point distribution such as `kde` has no row in the matrix. Node fields of the instance (for example
`outsourcing_costs`) apply to each request at that node.

**Requests whose demand is known only when the vehicle arrives** (the request's drawn demand is
the expected one; the vehicle restocks when it falls short, step 6):

```yaml
# base: DVRP-v1
fleet:
  sizing: fixed
  types: [{name: van, capacity: 25, count: 4}]
dynamics: {max_requests: 60, overflow: reject}
uncertainty:
  demand: {dist: poisson, mean: from_instance, revealed: on_arrival}
recourse:
  capacity_failure: {serve: what_fits, remainder: come_back}
  time_window_failure: skip
decisions:
  requests: null
  routing: {decide: next_node, by: agent, when: vehicle_free}
objective: {distance: 1.0, unserved: 100.0, rejected: 100.0, overtime: 1.0}
```

Random demands and service times combine with requests of the day when the agent routes
(`next_node`); with a routing rule (`insertion`, `plan_choice`, `dispatch`), and random travel
times with requests, they are not built yet (`NotInScopeError`).

**The instance's process, and one request in ten cancels:**

```yaml
# base: DVRP-v1
dynamics:
  max_requests: 250
  cancellations: {dist: bernoulli, p: 0.1}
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

**Serve what fits, restock, come back** (the classical detour-to-depot recourse; `SVRP-v1`):

```yaml
# base: SVRP-v1
recourse:
  capacity_failure: {serve: what_fits, remainder: come_back}
```

**Restock first, then serve the customer in full:**

```yaml
# base: SVRP-v1
recourse:
  capacity_failure: {serve: none, remainder: come_back}
```

**Outsource what does not fit, 2 per unit:**

```yaml
# base: SVRP-v1
recourse:
  capacity_failure: {serve: what_fits, remainder: outsource, per_unit: 2.0}
objective: {distance: 1.0, outsourcing: 1.0}
```

**Split delivery: another vehicle finishes the customer:**

```yaml
# base: SVRP-v1
fleet:
  sizing: fixed
  types: [{name: van, capacity: from_instance, count: 3}]
recourse:
  capacity_failure: {serve: what_fits, remainder: open}
objective: {distance: 1.0, unserved: 100.0}
```

**The policy chooses, at the failure, between restocking and outsourcing:**

```yaml
# base: SVRP-v1
recourse:
  capacity_failure:
    serve: what_fits
    remainder: ask
    options: [return_to_depot, outsource]
    per_unit: 2.0
objective: {distance: 1.0, outsourcing: 1.0}
```

With `remainder: ask` the agent gets a `recourse` epoch at each failure (step 7): the depot (restock and
come back) or the failing customer (outsource) are the allowed actions.

### Missed time windows and late returns

With random travel times (or a restock trip that makes the vehicle come back later) a vehicle can
arrive after a hard window closes: a **time-window failure**. The mask decides with what is known,
so a route that fits on expected times can miss a window when the realized times are longer. Say
what happens under `recourse.time_window_failure`:

| Your problem says | Write under `recourse` | Charged as |
| --- | --- | --- |
| The customer is lost for the day | `time_window_failure: skip` | `unserved` |
| The customer is served anyway, late | `time_window_failure: serve_late` | `lateness` |
| A third party serves the customer | `time_window_failure: {rule: outsource, per_customer: 30}` | `outsourcing` |
| The policy chooses at the failure | `time_window_failure: {rule: agent_decides, options: [skip, serve_late]}` | as chosen |

With `agent_decides` the policy gets a `recourse` epoch: the depot action skips, the customer's
action takes the other option (`serve_late` or `outsource`, one of them).

A vehicle that comes back after the depot closes, after its duration limit or after the shift
end (random service or travel times, or a forced trip) cannot do otherwise: the excess is charged
as `overtime`, so the objective needs an `overtime` weight.

**Random travel times, hard windows; a missed customer is skipped:**

```yaml
# base: VRPTW-v1
uncertainty:
  travel_time: {dist: gamma_per_distance, shape: 1.0, scale: 1.0, revealed: on_arrival}
recourse:
  time_window_failure: skip
objective: {lexicographic: null, distance: 1.0, vehicles: 100.0, unserved: 500.0, overtime: 5.0}
```

## 7. Who decides what, and when?

The **agent** is your policy (a learned one, a heuristic, a solver). Under `decisions` the spec
lists the decisions of the problem. Every decision is written the same way, with three keys:

| Key | Says | Values |
| --- | --- | --- |
| `decide` | **what** is decided | depends on the decision (below) |
| `by` | **who** decides | `agent`, or a rule: `{rule: <name>}` |
| `when` | **when** the agent decides | depends on the decision (below) |

There are two decisions, a third one under `recourse`, and any of your own under `layers` (7p):

| Decision | `decide` | `when` |
| --- | --- | --- |
| `requests`: what happens to a request that arrives during the day. Leave it out to accept every request. | `accept_reject`: accept or reject it (or outsource it, with the `outsourcing` constraint). `assign`: choose its vehicle, or reject it. | `on_release` (as soon as it arrives; the default) or `on_vehicle_arrival` (when a vehicle next arrives at a node; planned routes only) |
| `routing`: how the vehicles move. Left out: the agent picks the next node of each vehicle. | With the agent: `next_node` (a vehicle's next node), `plan_choice` (one of K plans proposed for a new request) or `dispatch` (which pending requests leave now). With a rule: `insertion` (the rule inserts accepted requests into planned routes). | `next_node`: `vehicle_free` (each time a vehicle is free; vehicles move at the same time; the default) or `sequential` (one vehicle builds its whole route, then the next; static problems). `dispatch`: `periodic`, with `period`. A rule and `plan_choice` take no `when`: a rule acts whenever needed, and a plan is chosen together with the request decision. |
| `recourse` (step 6): what happens when a vehicle cannot serve as planned | `remainder` | at the failure; the agent decides with `remainder: ask` |

A **decision epoch** is any moment the agent must decide. Its **kind** is the decision it is for:
`requests`, `routing` or `recourse` (or the name of your layer). The observation says which kind the current epoch is
(`obs["epoch_kind"]`, one-hot in that order, and `info["epoch_kind"]`), and the action mask allows
only that kind's actions. A last key, `commitment`, says what a decision fixes: `next_stop` (the
default), `vehicle` (a request stays with the vehicle it was assigned to) or `route` (a dispatched
route is fixed in full).

```{note}
A child spec that changes what a decision decides (`decide`) replaces the parent's decision; one
that changes only `when` (or `by` within the same kind) keeps the rest. To drop a decision the
parent has, write it as `null`: `DVRP-v1` decides on requests, so a child that accepts every
request writes `requests: null`.
```

Find the row that describes your policy, then its example below:

| Your policy decides | Example |
| --- | --- |
| The next customer, one route at a time (static) | 7a |
| The next customer of each vehicle, all vehicles moving (static) | 7b |
| The next customer after seeing each demand (VRPSD) | 7c |
| One agent per vehicle (multi-agent) | 7d |
| Accept or reject each new request; a heuristic inserts it | 7e |
| Accept, reject or outsource each new request | 7f |
| Which vehicle takes each new request; a heuristic inserts it | 7g |
| Accept or reject the requests at the vehicle's next stop (Ulmer et al.) | 7h |
| The next customer; every request is accepted | 7i |
| Accept or reject each request **and** the next customer | 7j |
| The vehicle of each request (binding) **and** the next customer | 7k |
| One of K plans a heuristic proposes for each request (route-based MDP) | 7l |
| Which pending requests leave now, every P time units (dispatch waves) | 7m |
| A whole plan computed by your own solver | 7n |
| Your own heuristic for the decisions the agent does not take | 7o |
| Something tied to the routing: which parcels to load before a trip | 7p |
| The next customer, with actions of your own (directly, or through the depot) | 7q |

The {doc}`../concepts/simulation` page lists the action space of each setting.

### Static problems: the agent builds the routes

#### 7a. One route at a time

The classical construction setting of neural combinatorial optimization (Kool et al. 2019): a
vehicle picks customers one after the other until it returns to the depot, then the next vehicle
starts. Every epoch is a `routing` epoch. Action: the next node (`Discrete(max_nodes)`, the depot
is node 0). This is what `CVRP-v1` sets.

```yaml
# base: CVRP-v1
decisions:
  routing: {decide: next_node, by: agent, when: sequential}
```

#### 7b. All vehicles move at once

Each vehicle decides its next node when it becomes free, in time order. Same action as 7a; the
observation says which vehicle must decide.

```yaml
# base: CVRP-v1
fleet:
  sizing: fixed
  types: [{name: van, capacity: from_instance, count: 3}]
decisions:
  routing: {decide: next_node, by: agent, when: vehicle_free}
objective: {distance: 1.0, unserved: 100.0}
```

#### 7c. Next customer after seeing each demand (VRPSD)

Demands are revealed on arrival; after each service the vehicle picks its next customer (or the
depot, to restock) knowing what it carries. A failure is handled by the recourse rule (step 6);
with `remainder: ask` it is a `recourse` epoch for the agent.

```yaml
# base: SVRP-v1
fleet:
  sizing: fixed
  multi_trip: true
  types: [{name: truck, capacity: from_instance, count: 1}]
decisions:
  routing: {decide: next_node, by: agent, when: vehicle_free}
objective: {distance: 1.0, unserved: 1000.0}
```

#### 7d. One agent per vehicle

The same decisions, one agent per vehicle (PettingZoo; make it with `fleetgym.make_multi`).
`api: parallel` lets every free vehicle act at once, `conflict` says who wins when two pick the
same customer. How the agents share the reward is not part of the problem: it is an argument of
`make_multi` ({doc}`../concepts/multi-agent`).

```yaml
# base: CVRP-v1
fleet:
  sizing: fixed
  types: [{name: van, capacity: from_instance, count: 3}]
decisions:
  routing: {decide: next_node, by: agent, when: vehicle_free}
objective: {distance: 1.0, unserved: 100.0}
agents: {mode: multi, api: parallel, conflict: priority}
```

### Dynamic problems: the agent decides on requests, a heuristic routes

Every epoch is a `requests` epoch: the agent decides on the request that just arrived; the routing
rule (`cheapest_insertion`) inserts accepted requests into the vehicles' planned routes and drives
the vehicles. The mask allows only requests that fit somewhere.

#### 7e. Accept or reject

Action: 0 rejects, 1 accepts (`Discrete(3)`; action 2, outsource, is masked unless 7f). This is
what `DVRP-v1` sets.

```yaml
# base: DVRP-v1
decisions:
  requests: {decide: accept_reject, by: agent, when: on_release}
  routing: {decide: insertion, by: {rule: cheapest_insertion}}
objective: {distance: 1.0, rejected: 50.0}
```

By default a vehicle drives to its next stop at once and waits there for the window to open. With
`departure: wait_first` it waits where it is and leaves just in time, so the rest of its plan stays
open to new requests for longer (also with `assign` and `plan_choice`):

```yaml
# base: DVRP-v1
decisions:
  requests: {decide: accept_reject, by: agent, when: on_release}
  routing: {decide: insertion, by: {rule: cheapest_insertion}, departure: wait_first}
```

#### 7f. Accept, reject or outsource

The same decisions; the `outsourcing` constraint unmasks action 2, which hands the request to a
third party at `value` per request, charged as the `outsourcing` cost.

```yaml
# base: DVRP-v1
decisions:
  requests: {decide: accept_reject, by: agent, when: on_release}
  routing: {decide: insertion, by: {rule: cheapest_insertion}}
constraints:
  capacity: {}
  time_windows: {mode: hard}
  outsourcing: {cost: per_request, value: 30.0}
objective: {distance: 1.0, rejected: 50.0, outsourcing: 1.0}
```

#### 7g. Assign to a vehicle

Action: the vehicle that takes the request, or the last action to reject it
(`Discrete(V + 1)` for V vehicles). The rule inserts it in that vehicle's route.

```yaml
# base: DVRP-v1
decisions:
  requests: {decide: assign, by: agent, when: on_release}
  routing: {decide: insertion, by: {rule: cheapest_insertion}}
objective: {distance: 1.0, rejected: 50.0}
```

#### 7h. Decide at the vehicle's next stop

Requests are not decided when they arrive but when a vehicle next arrives at a node: then the
requests released since are decided one by one, in release order (Ulmer et al.). The customers
known at the start must be served.

```yaml
# base: DVRP-v1
dynamics: {max_requests: 250, initial_requests: mandatory}
decisions:
  requests: {decide: accept_reject, by: agent, when: on_vehicle_arrival}
  routing: {decide: insertion, by: {rule: cheapest_insertion}}
objective: {distance: 1.0, rejected: 50.0}
```

### Dynamic problems: the agent routes

The agent drives the vehicles node by node (`routing` epochs); with dynamic requests it may also
**wait** (the last action). `wait` says what that means:

| `routing.wait` | The vehicle decides again |
| --- | --- |
| `next_event` (the default) | when something happens: a request arrives or cancels, another vehicle arrives or finishes a service |
| a number, `wait: 10` | exactly 10 time units later, whatever happens meanwhile. To wait longer, it waits again |
| `from_instance` | after the instance's `wait` |

Add `wait_at: depot` if vehicles may wait at the depot only.

A wait can run past the window of a customer, so choose a length your deadlines allow. Waiting is masked
when the vehicle could not be back in time, and once no more requests can arrive. A limit such as "at
most three waits in a row" is a small constraint of your own ({doc}`build-your-own-variant`, step 4).

A vehicle on the road may serve requests released after it left the depot. If the goods must be loaded
first, see 7p.

#### 7i. Every request is accepted; the agent routes

No request decision (`requests: null` removes the one `DVRP-v1` has): every request is accepted
and the agent decides which to serve and when. Requests left at the end of the day are charged as
`unserved`.

```yaml
# base: DVRP-v1
decisions:
  requests: null
  routing: {decide: next_node, by: agent, when: vehicle_free}
objective: {distance: 1.0, unserved: 100.0}
```

**The vehicle may also wait ten minutes at a time:**

```yaml
# base: DVRP-v1
decisions:
  requests: null
  routing: {decide: next_node, by: agent, when: vehicle_free, wait: 10}
objective: {distance: 1.0, unserved: 100.0}
```

#### 7j. Accept or reject, and route

Two kinds of epochs: at a `requests` epoch the agent accepts or rejects the new request, at a
`routing` epoch it picks a vehicle's next node. One action space serves both; the epoch kind says
which it is, and the mask allows only that kind's actions.

```yaml
# base: DVRP-v1
decisions:
  requests: {decide: accept_reject, by: agent, when: on_release}
  routing: {decide: next_node, by: agent, when: vehicle_free}
objective: {distance: 1.0, rejected: 50.0, unserved: 100.0}
```

#### 7k. Assign to a vehicle, and route

The agent assigns each request to a vehicle at `requests` epochs; `commitment: vehicle` makes it
binding (only that vehicle may serve it). At `routing` epochs it picks the next node.

```yaml
# base: DVRP-v1
decisions:
  requests: {decide: assign, by: agent, when: on_release}
  routing: {decide: next_node, by: agent, when: vehicle_free}
  commitment: vehicle
objective: {distance: 1.0, rejected: 50.0, unserved: 100.0}
```

### Route-based decisions

#### 7l. Choose among K proposed plans

At each `requests` epoch a **plan generator** proposes up to K plans that include the new request
(by default the K cheapest insertions, `cheapest_insertions`); the agent keeps the current plans
(action 0: the request is rejected) or adopts plan i (action i). `Discrete(K + 1)`; the candidate
plans are in the observation (`candidate_*`). The plan is chosen with the request decision, so
`routing` has no `when`. Add `commitment: vehicle` to keep each accepted request on its vehicle
when later plans are chosen.

```yaml
# base: DVRP-v1
decisions:
  requests: {decide: accept_reject, by: agent, when: on_release}
  routing:
    decide: plan_choice
    by: agent
    candidates: 5
    generator: {name: cheapest_insertions}
objective: {distance: 1.0, rejected: 50.0}
```

#### 7m. Dispatch waves

Every `period` time units (a `routing` epoch) the agent marks which pending requests leave now
(`MultiBinary`, one entry per node); requests that cannot wait until the next epoch are forced. A
routing rule (the `builder`, by default `cheapest_insertion`) builds new routes for them, and a
dispatched route is fixed (`commitment: route`). Every request is served (`requests: null`), and
the fleet is unlimited: each route is a vehicle.

```yaml
# base: DVRP-v1
fleet: {sizing: unlimited}
decisions:
  requests: null
  routing:
    decide: dispatch
    by: agent
    when: periodic
    period: 60
    builder: {rule: cheapest_insertion}
  commitment: route
objective: {distance: 1.0}
```

Planned settings (7e to 7h, 7l) can start from routes given by the instance: the node fields
`plan_vehicle` and `plan_order` ({doc}`../concepts/instances`).

#### 7n. Plans from your own solver

An operations research planner can submit a whole plan instead of an action:
`env.step_plan(SetPlan(routes))`, with one route (a list of nodes) per vehicle, in any setting
with planned routes (7e to 7h, 7l, 7m). The environment checks it against the constraints and the
commitment; see `fleetgym.baselines.pyvrp_reopt.PyVRPReoptimization` for a re-optimization policy.

### Your own rules

#### 7o. Plug in your own heuristic

Every `rule` and `generator` above is a registered plugin, and yours register the same way: a
routing rule (`fg.register_routing_rule`), a rule that decides requests
(`fg.register_request_rule`, then `by: {rule: <name>}` under `requests`) or a plan generator
(`fg.register_plan_generator`). See {doc}`build-your-own-variant`.

```yaml
# needs plugin: my.accept_if_close (a request rule)
decisions:
  requests: {decide: accept_reject, by: {rule: my.accept_if_close}, when: on_release}
  routing: {decide: next_node, by: agent, when: vehicle_free}
```

#### 7p. Add a decision layer

A choice tied to the routing that FleetGym does not have, for example which parcels a van loads before a
trip. You write it as a class (`fg.DecisionLayer`) and list it under `layers`, with `by` and `when` like
every other decision: {doc}`decision-layers`.

A decision made once before the routing, such as outsourcing, stays outside the spec; it can use a routing
policy trained here as its cost oracle ({doc}`policy-as-oracle`).

```yaml
# needs plugin: loading (examples/23_decision_layers/plugins.py)
decisions:
  requests: null
  layers: {loading: {by: agent, when: vehicle_free}}
  routing: {decide: next_node, by: agent, when: vehicle_free, wait: 5}
objective: {served_demand: -1.0}
```

#### 7q. Your own routing decision

Replace `next_node` by a decision of your own, for example the next customer "directly or through the depot"
(Dastpak, Errico and Jabali). You write a class that inherits from `fg.NextNode`, with two methods, and name it in
`decide`;
FleetGym masks the actions and carries them out. The template is in {doc}`custom-routing`.

```yaml
# needs plugin: direct_or_via_depot (examples/25_custom_routing/plugins.py)
extends: SVRP-v1
fleet: {sizing: fixed, multi_trip: true}
recourse: {capacity_failure: {serve: what_fits, remainder: open}}
decisions:
  routing: {decide: direct_or_via_depot, by: agent, when: vehicle_free}
objective: {distance: 1.0, unserved: 100.0}
```

## 8. What do you minimize?

A weighted sum of cost components, or a lexicographic order:

| You count | Component |
| --- | --- |
| Distance driven / time driven | `distance` / `time` |
| Vehicles used | `vehicles` |
| Requests rejected / left unserved | `rejected` / `unserved` |
| Lateness / earliness / waiting at customers / overtime | `lateness` / `earliness` / `waiting` / `overtime` |
| Time spent waiting by choice (`routing.wait: 1`) | `idle` |
| Outsourcing | `outsourcing` |
| Demand delivered, as a revenue | `served_demand` with a negative weight |

Rules of thumb: a fleet that can leave customers unserved needs `unserved`; requests that can be
rejected need `rejected` (a weight of 0 is allowed); soft windows need `lateness` (and `earliness`
with `early: serve`). Writing `objective` in a child spec replaces the parent's: write every weight
again, also those you keep.

**Fewest vehicles first, then distance** (Solomon's objective; what `VRPTW-v1` sets):

```yaml
# base: VRPTW-v1
objective: {lexicographic: [vehicles, distance]}
```

**Distance plus a price per vehicle used:**

```yaml
# base: CVRP-v1
objective: {distance: 1.0, vehicles: 100.0}
```

**Driving time and waiting time:**

```yaml
# base: VRPTW-v1
objective: {lexicographic: null, time: 1.0, waiting: 0.5}
```

**Maximize revenue: 2 per unit delivered, minus distance; rejecting is free:**

```yaml
# base: DVRP-v1
objective: {distance: 1.0, rejected: 0.0, served_demand: -2.0}
```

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
instance: `{from_instance: <field>}` (see the top of the {doc}`../reference/spec`). Your own
instance fields are declared in an instance schema ({doc}`../concepts/instances`).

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
from fleetgym.testing.random_play import random_masked_rollout
from fleetgym.testing.validator import validate

env = fg.make("my.yaml")
random_masked_rollout(env, np.random.default_rng(0), seed=0)
assert validate(env.event_log, env.problem_spec, env.base_instance, scenario=env.scenario).ok
```

`fleetgym validate` checks the spec alone first; the checks that need an instance (an objective
that prices unserved requests, the instance's fields, the fleet against the decisions) run when it
builds the environment, so give it an instance. If an error names a key
(`decisions.routing: ...`), the {doc}`../reference/spec` lists that key's allowed values. Features
that are designed but not built yet raise `NotInScopeError` naming them.
