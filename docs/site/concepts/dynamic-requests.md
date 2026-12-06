# Requests arriving during the day

```yaml
# base: DVRP-v1
dynamics:
  arrivals: {process: nhpp, profile: {breaks: [0, 120, 300, 480], rates: [0.2, 0.5, 0.1]}}
  request_class:
    location: {dist: kde, data: from_instance}
    demand: {dist: categorical, values: [5, 10, 20], probs: [0.5, 0.3, 0.2]}
    time_window_width: {dist: uniform, low: 60, high: 180}
  cutoff: 360
  cancellations: {dist: bernoulli, p: 0.02}
  max_requests: 250
```

Arrivals follow a homogeneous Poisson process or a time-of-day rate (thinning), until the cutoff, the
depot's closing time or the shift end. Each request gets a location (`kde`, `uniform` on a square,
or `normal_mixture` clusters), demand, time window and service time. The numbers usually come
from the instance's `distributions` block ({doc}`instances`). The instance's customers are requests
known at the start (`initial_requests: instance`); with `initial_requests: mandatory` they must be
served and are accepted at the start by the routing rule. If they do not fit, `initial_infeasible`
decides: `error` (the default) raises, `serve_all` serves them all late and accepts no other request
that day (Ulmer, Mattfeld and Köster 2017). Unreleased requests are invisible to the agent.

## Where requests come from

`dynamics.request_class.sample` says how a request's attributes are drawn:

- `attributes` (the default): each attribute from its own distribution and stream. The location is
  a point (`kde`, `uniform`, `normal_mixture`) or an instance customer node (`nodes`, with
  optional `weights`).
- `rows`: each request copies a customer record of the instance (node, demand, service time, and
  with `time_window: from_row` its own window), or takes each field from a customer of its own
  (`fields: independent`). `infeasible` says what happens to a request no vehicle could serve from
  the depot at release: `keep`, `redraw` or `drop`.
- a sampler you register with `fg.register_request_sampler`.

`arrivals: {process: batch}` releases `per_period` requests every `period`; `arrivals: {process:
per_customer}` lets each customer call with its own probability in its own part of the day;
`arrivals: {process: replay}` replays the instance's `distributions.requests` table exactly. A request at an instance
node keeps the node as its **site**: travel uses the site (so matrix networks work), the instance's
node fields apply, and two requests at one site stay two requests (two slots).

## Where the goods are

A request of the day is served **where it is**, like a service call or a pickup. A vehicle that is
already on the road may serve a request released after it left the depot, also with
`fleet: {multi_trip: true}`: a return to the depot restores capacity, it does not load particular
orders.

```{warning}
In **same-day delivery** the ordered goods wait at the depot, so a vehicle must come back to load them.
Without that rule the spec is valid and the validator accepts the episodes, but they solve an easier
problem. Add the rule as a decision layer ({doc}`../guides/decision-layers` has it as its main example).
With `dispatch`, routes leave the depot after their requests are released, so the rule holds by itself.
```

## Who decides, and when

Each decision is written with what is decided (`decide`), who decides (`by`: the agent or a rule)
and when (`when`); {doc}`../guides/write-your-yaml` (step 7) has an example of every setting.

- **Request decisions** (`requests: {decide: accept_reject | assign}`): the agent decides on each
  request; a routing rule (`routing: {decide: insertion, by: {rule: cheapest_insertion}}`) inserts
  accepted requests and drives the vehicles. Accept is masked exactly when no feasible insertion
  exists. `requests.when` says when: `on_release` (at once, the default) or `on_vehicle_arrival`
  (at the next arrival of a vehicle, the requests made since then one by one in release order, as
  in Ulmer et al.; at once while a vehicle waits with nothing planned).
- **Routing decisions** (`routing: {decide: next_node, by: agent, when: vehicle_free}`, no
  `requests`): requests are accepted automatically and become customers the vehicles can choose.
  A vehicle may also **wait**, return to the depot to reload and leave again, or end its route at
  the depot while another vehicle is still working. By default a wait ends at the next event (a
  request arrives or cancels, another vehicle arrives or finishes a service), at the end of the
  arrival window, or when the vehicle must leave to be back in time, whichever is first. With
  `wait: 10` it lasts exactly 10 time units. With `fleet: {multi_trip: false}` a return to the depot
  ends the route.
- **Your own decisions** (`layers`): which parcels to load, whom to outsource
  ({doc}`../guides/decision-layers`).

```yaml
# base: DVRP-v1
decisions:
  requests: {decide: accept_reject, by: agent, when: on_release}
  routing: {decide: insertion, by: {rule: cheapest_insertion}}
```

```yaml
# needs plugin: my_near_depot (registered with fg.register_request_rule)
decisions:   # a rule decides on requests, the agent routes
  requests: {decide: accept_reject, by: {rule: my_near_depot, radius: 40}, when: on_release}
  routing: {decide: next_node, by: agent, when: vehicle_free}
```

The agent can also decide on requests **and** route (Bent and Van Hentenryck's flexible and
commitment settings): `requests: {decide: accept_reject, by: agent}` with `routing: {decide:
next_node, by: agent}` and `commitment: next_stop`, or `requests: {decide: assign, by: agent}`
with `commitment: vehicle`, where only the assigned vehicle may serve the request. A `requests`
epoch comes before any vehicle moves; accept (or assign) is always allowed, and an accepted
request left unserved costs `unserved`.

**Route-based decisions** (`routing: {decide: plan_choice, by: agent, candidates: K}` with
`requests: {decide: accept_reject, by: agent}`): at each `requests` epoch a plan generator
(`cheapest_insertions` by default, or your own with `fg.register_plan_generator`) proposes up to
K fleet plans with the request; action 0 keeps the plans and rejects it, action `i` adopts
candidate `i - 1`. The observation carries the candidates (`candidate_stops`, `candidate_costs`).
OR planners can submit any plan with `env.step_plan(SetPlan(routes))` in planned routing.

**Dispatching** (`routing: {decide: dispatch, by: agent, when: periodic, period: P}`,
`commitment: route`, no `requests`, an unlimited fleet): at every period the agent marks which
pending requests leave now (a 0/1 array); requests that could not be served by a direct trip after
the next epoch must go. The routing rule `routing.builder` builds new routes from the depot for
them, and each route is driven as built.

A request rule (`fg.register_request_rule`) sees what the decision maker knows; a rejected request
costs one `rejected` and can no longer be served. Every observation carries `epoch_kind`, a one-hot
of the current epoch's kind (`routing`, `requests`, `recourse`).

Travel times can be rounded up to whole units (`network: {time_rounding: ceil}`), for example
kilometers at 25 km/h in whole minutes (`speed: 0.4166666666666667`).

`degree_of_dynamism` and `effective_degree_of_dynamism` summarize how dynamic a day was.
