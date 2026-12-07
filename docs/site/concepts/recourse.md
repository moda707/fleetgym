# Recourse

A **capacity failure** happens when a revealed demand does not fit in the vehicle. The spec says what
the vehicle delivers first (`serve`) and what happens to the rest (`remainder`):

```yaml
# base: SVRP-v1
recourse:
  capacity_failure: {serve: what_fits, remainder: come_back}
```

| `remainder` | Rule | Behavior |
| --- | --- | --- |
| `come_back` | `return_to_depot` | restock at the depot and come back (the classical detour) |
| `outsource` | `outsource` | the rest goes to a third party at `per_customer + per_unit * quantity` |
| `ask` | `agent_decides` | the policy chooses at a recourse epoch (depot = restock, the customer = outsource) |
| `open` | `split` | the rest stays open for any vehicle; a full vehicle goes to the depot, and any trip to the depot restocks (Dastpak, Errico and Jabali) |

`serve: what_fits` delivers what fits first; `serve: none` restocks first. The same rule can be
written with its name and parameters; both forms give the same spec and hash:

```yaml
# base: SVRP-v1
recourse:
  capacity_failure: {rule: return_to_depot, partial_service: true, on_exact_depletion: continue}
```

The conventions that change expected costs are parameters: `partial_service` (serve what fits before
restocking, or restock first) and `on_exact_depletion` (an exactly emptied vehicle continues, or
restocks right away). An empty vehicle always serves what fits, so demand above capacity cannot loop.
Each visit that delivers something takes the customer's service time.

With `split`, the policy decides when to restock: every trip to the depot during the day empties
the vehicle and the route goes on. `fleet: {end_route: when_nothing_reachable}` (the paper's rule)
lets a vehicle end its day only when no customer is reachable. Because `split` never forces travel, it is the one rule that may
be combined with a route-duration or shift limit (presets `dastpak2022-vcsd`, `dastpak2022-goodson`).

Expected costs are verified exactly: over all 1,024 scenarios of a small instance, the environment's
expected cost of an a priori route equals an independent dynamic program to 1e-9 for every
combination of these parameters.

Write your own rule by subclassing `fleetgym.RecourseRule` (see
{doc}`../guides/build-your-own-variant`). The design and the list of planned extensions are in
[docs/recourse.md](https://github.com/moda707/fleetgym/blob/main/docs/recourse.md).

## Time-window failures and late returns

Random travel times, or a forced trip such as a restock and come-back, can make a vehicle arrive
after a hard window closes (`time_window_failure`). The rule says what happens: `skip` (the
customer is lost for the day: `unserved`), `serve_late` (served anyway: `lateness` = the service
start minus the window's close), `outsource` (`per_customer + per_unit * quantity`:
`outsourcing`) or `agent_decides` (a recourse epoch; the depot action skips, the customer's action
takes the other option). The event log has a `window_missed` row for each failure.

A vehicle that returns after the depot closes, after a hard duration limit or after the shift end
because of realized times is not a choice: a `late_return` row records the excess over the
tightest limit, charged as `overtime` (ADR 0038). Without random times or forced trips, the masks
keep every route within its limits and neither can happen.

## Splitting a demand

With `{serve: what_fits, remainder: open}` a vehicle with any free capacity may visit any open customer, on
the first visit and on later ones, and takes what fits. The rest stays open for every vehicle.

A vehicle that is back at the depot while nobody is open normally ends its day. If it should stay ready for
a remainder that another vehicle may leave, give it a wait action:

```yaml
# base: SVRP-v1
fleet: {sizing: fixed, multi_trip: true, end_route: while_others_work}
constraints: {route_duration: {mode: soft, max: 220}}
recourse: {capacity_failure: {serve: what_fits, remainder: open}}
decisions:
  routing: {decide: next_node, by: agent, when: vehicle_free, wait: 1, wait_at: depot}
objective: {time: 1.0, idle: 1.0, overtime: 1.0, unserved: 1000.0}
```

It may wait while another vehicle is on its way to a customer. `idle` charges that time, and it counts
toward the route duration: these vehicles are on duty from the start of the day. This is the routing
problem of Dastpak, Errico and Jabali (arXiv 2607.16875).
