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

## Two ways to decide

- **Request decisions** (`accept_reject`, `assign`): the agent decides on each request; a built-in
  routing rule (`cheapest_insertion`) drives the vehicles. Accept is masked exactly when no feasible
  insertion exists. `requests.when` (in the shorthand, `request_epochs`) says when: `on_release` (at once, the default) or
  `on_vehicle_arrival` (at the next arrival of a vehicle, the requests made since then one by one
  in release order, as in Ulmer et al.; at once while a vehicle waits with nothing planned).
- **Routing decisions** (`next_node`): requests are accepted automatically and become customers the
  vehicles can choose. A vehicle may also **wait** until the next event, return to the depot to reload
  and leave again, or end its route at the depot while another vehicle is still working.

These are shorthands. The full form says who takes each decision, the agent or a registered rule
(ADR 0028); both forms give the same spec and hash, and a child config may use either form:

```yaml
decisions:   # = {interface: accept_reject, routing: cheapest_insertion}
  epochs: on_event
  requests: {decide: accept_reject, by: agent, when: on_release}
  routing: {by: {rule: cheapest_insertion}}
```

```yaml
# needs plugin: my_near_depot (registered with fg.register_request_rule)
decisions:   # a rule decides on requests, the agent routes
  requests: {decide: accept_reject, by: {rule: my_near_depot, radius: 40}}
  routing: {by: agent, action: next_node}
```

The agent can also decide on requests **and** route (Bent and Van Hentenryck's flexible and
commitment settings): `requests: {decide: accept_reject}` with `routing: {by: agent, action:
next_node}` and `commitment: next_stop`, or `requests: {decide: assign}` with `commitment:
vehicle`, where only the assigned vehicle may serve the request. A request epoch comes before any
vehicle moves; accept (or assign) is always allowed, and an accepted request left unserved costs
`unserved`.

**Route-based decisions** (`routing: {by: agent, action: plan_choice, candidates: K}` with
`requests: {decide: accept_reject, by: agent}`): at each request epoch a plan generator
(`cheapest_insertions` by default, or your own with `fg.register_plan_generator`) proposes up to
K fleet plans with the request; action 0 keeps the plans and rejects it, action `i` adopts
candidate `i - 1`. The observation carries the candidates (`candidate_stops`, `candidate_costs`).
OR planners can submit any plan with `env.step_plan(SetPlan(routes))` in planned routing.

**Dispatching** (`epochs: periodic`, `routing: {by: agent, action: dispatch}`, `commitment:
route`, an unlimited fleet): at every period the agent marks which pending requests leave now
(a 0/1 array); requests that could not be served by a direct trip after the next epoch must go.
The routing rule `routing.builder` builds new routes from the depot for them, and each route is
driven as built.

A request rule (`fg.register_request_rule`) sees what the decision maker knows; a rejected request
costs one `rejected` and can no longer be served. Every observation carries `epoch_kind`, a one-hot
of the current epoch's kind (routing, request, recourse).

Travel times can be rounded up to whole units (`network: {time_rounding: ceil}`), for example
kilometers at 25 km/h in whole minutes (`speed: 0.4166666666666667`).

`degree_of_dynamism` and `effective_degree_of_dynamism` summarize how dynamic a day was.
