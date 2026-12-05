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
