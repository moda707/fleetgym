# Glossary: paper terms to spec keys

Terms from the vehicle routing literature and the keys that express them. Every key is described in
the {doc}`spec`; {doc}`../guides/write-your-yaml` shows how to choose them.

| Term in papers | In FleetGym |
| --- | --- |
| Static, deterministic problem | no `uncertainty`, no `dynamics` |
| Stochastic demands (VRPSD) | `uncertainty: {demand: {revealed: on_arrival}}` and a `recourse` rule |
| Correlated demands, shared factors, weather, observed covariates | a context source (`scope: global`) used by `affine_context` or a `{source: <name>}` parameter |
| Interaction or quadratic effects of covariates | `affine_context` with `terms: products` |
| Stochastic service or travel times | `uncertainty.service_time`, `uncertainty.travel_time` |
| Revealed / observed / learned on arrival | `revealed: on_arrival` (also `a_priori`, `on_request`, `on_departure`, `on_completion`) |
| Dynamic requests, online customers, stochastic requests | `dynamics` (arrival process, request attributes, `cutoff`) |
| Customers sampled from a known set, requests at known locations | `request_class: {location: {dist: nodes}}` or `{sample: rows}` |
| Requests every hour, batch arrivals, waves of orders | `arrivals: {process: batch, per_period: N, period: P}` |
| Stochastic customers, customers present with a probability, customer regions with request probabilities | `arrivals: {process: per_customer}` with the instance's table of possible calls |
| Wait-first / drive-first, waiting strategy | `decisions.routing: {departure: wait_first}` (planned routes) |
| Historical days, test days, replaying data | `arrivals: {process: replay}` with the instance's `distributions.requests` table |
| Infeasible requests are filtered out, resampled | `request_class: {sample: rows, infeasible: drop}`, `infeasible: redraw` |
| Early requests / late requests | customers known at the start (`dynamics.initial_requests`) / requests released during the day |
| Known locations, of which some have an order at the start | instance field `initial_customers` |
| Early requests must be served | `dynamics.initial_requests: mandatory` |
| Degree of dynamism | share of requests released during the day: set by the arrivals and the instance; `fleetgym.uncertainty.dynamism.degree_of_dynamism` measures it |
| Decision epoch, decision point | a moment the agent decides: each decision's `when` (`on_release`, `vehicle_free`, `sequential`, `periodic`, ...); its kind is `requests`, `routing` or `recourse` |
| Accept / reject a request (order acceptance) | `decisions.requests: {decide: accept_reject}` |
| Assign a request to a vehicle | `decisions.requests: {decide: assign}` |
| Next customer, routing decision | `decisions.routing: {decide: next_node, by: agent}` |
| Route-based MDP, choose a route plan | `decisions.routing: {decide: plan_choice, by: agent}`, or `env.step_plan(SetPlan(...))` |
| Waves, dispatching, batching at fixed times | `decisions.routing: {decide: dispatch, by: agent, when: periodic, period: P}` |
| Must-go (dispatch) | requests that cannot wait for the next epoch: forced by the dispatch mask |
| Commitment (next stop, vehicle, route) | `decisions.commitment: next_stop \| vehicle \| route` |
| Insertion heuristic, cheapest insertion | routing rule `cheapest_insertion` (`routing: {decide: insertion, by: {rule: cheapest_insertion}}`) |
| Recourse, route failure | `recourse: {capacity_failure: ...}` |
| Missed time window, skipped customer, failure to serve in time | `recourse.time_window_failure` (`skip`, `serve_late`, `outsource`, `agent_decides`) |
| Route ends late, overtime from random times | a `late_return`, charged as `overtime` |
| Restock / return to the depot and come back | `remainder: come_back` |
| Split delivery | `remainder: open` |
| Outsourcing, third-party delivery | `remainder: outsource` (recourse) or the `outsourcing` constraint (requests) |
| Preventive restocking | a custom recourse rule with `after_service` ({doc}`../guides/build-your-own-variant`) |
| Collection instead of delivery (waste, parcels to pick up) | the same: the load of a vehicle grows with every customer, and reloading is emptying |
| Preventive unloading or restocking by choice | `fleet: {multi_trip: true}`: go to the depot at any time; in one decision with the next customer: your own routing decision ({doc}`../guides/custom-routing`) |
| Custom or composite routing actions | `decisions.routing.decide: <your own>` ({doc}`../guides/custom-routing`) |
| Multi-trip, reloading | `fleet: {multi_trip: true, reload_time: ...}` |
| Same-day delivery, order release dates, loading at the depot | a decision layer ({doc}`../guides/decision-layers`); holds by itself with `dispatch` |
| Selecting customers to outsource before the routes (VRP-SDO) | outside FleetGym, with a trained routing policy as cost oracle ({doc}`../guides/policy-as-oracle`) |
| Waiting a fixed time, time slots, waiting strategy | `decisions.routing.wait: 10`; the strategy is your policy |
| Heterogeneous fleet | several entries in `fleet.types` |
| Fleet size fixed / limited / unlimited | `fleet.sizing` |
| Working day, shift | `fleet.shift` |
| Duration limit, maximum route length | `constraints.route_duration` |
| Lunch break, no service in a period | `time_windows: {breaks: from_instance}` with the instance's `service_breaks` |
| Hard / soft time windows | `constraints.time_windows.mode` |
| Lateness, earliness, overtime penalties | objective components `lateness`, `earliness`, `overtime` |
| Number of vehicles first, then distance | `objective: {lexicographic: [vehicles, distance]}` |
| Maximize served demand / served requests | `served_demand` with a negative weight / `rejected` as a cost |
| Myopic policy | a baseline that ignores the future, for example `fleetgym.baselines.NearestNeighbor` |
| Initial routes, a plan given at the start of the day | instance node fields `plan_vehicle`, `plan_order` ({doc}`../concepts/instances`) |
| Re-optimization | `fleetgym.baselines.pyvrp_reopt.PyVRPReoptimization` (extra `solvers`) |
| Perfect information, hindsight bound | `fleetgym.baselines.PerfectInformation` |
| Rollout | `fleetgym.baselines.Rollout` |
| Common random numbers | fixed scenarios per seed: every policy sees the same realizations |

Not in this version: pickup and delivery (dial-a-ride, meal delivery; designed, planned for later),
time-dependent travel times and electric vehicle routing with several customers; using them raises
`NotInScopeError` naming the feature. Relocation (repositioning) is not available either: a vehicle can
only drive to a released request or to the depot, not to a place where requests are likely.
