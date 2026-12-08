# Your own routing decision

With `next_node`, an action is the next stop of a vehicle. You can replace `next_node` by a decision of your
own, with its own list of actions. The example is from Dastpak, Errico and Jabali (arXiv 2607.16875): a vehicle
away from the depot reaches each customer **directly** or **through the depot**, to unload first. One decision
replaces two.

## The template

```{literalinclude} ../../../examples/25_custom_routing/plugins.py
:language: python
```

```yaml
# needs plugin: direct_or_via_depot (registered above)
extends: SVRP-v1
fleet: {sizing: fixed, multi_trip: true}
recourse: {capacity_failure: {serve: what_fits, remainder: open}}
decisions:
  routing: {decide: direct_or_via_depot, by: agent, when: vehicle_free}
objective: {distance: 1.0, unserved: 100.0}
```

Your class inherits from `fg.NextNode`, so it starts with one action per node and you write only what is
different, in two methods:

| Method | Says |
| --- | --- |
| `size()` | how many actions there are. If the spec has a wait action, FleetGym adds it as the last one |
| `stops(action, info, vehicle)` | what an action means for this vehicle now (below). `info` is what is known ({doc}`../reference/state`) |

| `stops` returns | Meaning |
| --- | --- |
| `(customer,)` | go there |
| `(0, customer)` | go to the depot, reload, go to the customer. No other vehicle can take that customer meanwhile. Needs `multi_trip: true` |
| `(0,)` | go to the depot; at the depot: end the day |
| `None` | not offered now |

Everything else stays as with `next_node`: `when`, `wait`, the constraints, the objective. You do not check
feasibility: FleetGym masks an action that breaks a constraint, also after the reload. If your decision leaves
a vehicle nothing to do, an error names it. A decision with parameters is written
`decide: {name: my_decision, k: 5}`.

Not in this version: your own decision together with request decisions, layers or the multi-agent API. `NearestNeighbor`,
`CheapestInsertion` and `PyVRPReoptimization` play your decision: they choose a node and take the action that leads there.

## A complete example

```{literalinclude} ../../../examples/25_custom_routing/custom_routing.py
:language: python
```
