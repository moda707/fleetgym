# Your own decision layers

FleetGym's decisions are about routing: where a vehicle goes next, and whether a request is accepted.
Some problems add a decision of another kind that the routing depends on:

| Problem | The extra decision | When |
| --- | --- | --- |
| Same-day delivery | which parcels a van loads for its next trip | each time a van is at the depot |
| Routing with outsourcing | which customers a third party serves | once, before the day starts |

You write such a decision as a **layer**, and FleetGym combines it with the routing.

## How it works

Just before a vehicle gets its routing decision, the layer is asked. While it has something to decide,
the agent gets a decision epoch of the layer's kind. Then the routing decision follows at the same
moment, limited by what the layer decided:

```text
van at the depot -> [loading: 4] -> [loading: 7] -> [loading: done] -> [routing: 7] -> drives to 7
```

```yaml
# needs plugin: loading (registered below)
extends: DVRP-v1
fleet: {sizing: fixed, multi_trip: true}
decisions:
  requests: null
  layers:
    loading: {by: agent, when: vehicle_free}
  routing: {decide: next_node, by: agent, when: vehicle_free, wait: 5}
objective: {served_demand: -1.0}
```

| Key | Values |
| --- | --- |
| the layer's name | the name you register; also its epochs' kind in `info["epoch_kind"]` |
| `by` | `agent` (the default): one policy learns the layer and the routing together, with one reward. `{rule: <name>}`: a heuristic decides the layer, and the agent sees routing decisions only |
| `when` | `vehicle_free` (the default): before each routing decision of a vehicle. `start_of_day`: once, before any vehicle moves |
| your own parameters | the fields of your parameter model, a subclass of `fg.LayerParams` |

Several layers are asked in the order they are written.

## What you write

A class that answers these questions. `state` is the layer's own memory (what `init_state` returned),
`info` is what is known now ({doc}`../reference/state`), and `vehicle` is the vehicle about to decide
(`None` with `start_of_day`).

| Method | Question |
| --- | --- |
| `init_state(info)` | what does the layer remember? Plain data: dicts, lists, arrays |
| `due(state, info, vehicle)` | is there something to decide now? Asked again after each decision |
| `options(state, info, vehicle)` | what can be chosen? One boolean per node; entry 0 (the depot) is free to mean "done" |
| `apply(state, info, vehicle, action)` | what does the choice change? |
| `restrict(state, info, vehicle, nodes)` | which routing actions remain? Entry 0 of `nodes` is the depot. Optional |
| `allow_wait(state, info, vehicle)` | may the vehicle wait? Optional |
| `observe(state, info, vehicle)` | one number per node for the agent, in `obs["layers"]`. Optional |

## Example: loading parcels at the depot

The goods are at the depot, so a van must be there after the order. The van that loads a parcel
delivers it, and it delivers everything on board before it returns. That last rule needs a check that
some order of the stops is in time (`deliverable`).

```{literalinclude} ../../../examples/23_decision_layers/plugins.py
:language: python
:start-at: "# 1. Loading"
:end-before: "# 2. A rule"
```

To let a driver return with parcels instead, drop `deliverable` and the condition on `allowed[0]`, and
forget a parcel's van when the van is back at the depot. It is another problem: without a capacity
limit, loading everything would cost nothing.

## Example: a rule decides the layer

```{literalinclude} ../../../examples/23_decision_layers/plugins.py
:language: python
:start-at: "# 2. A rule"
:end-before: "# 3. Outsourcing"
```

Use it with `loading: {by: {rule: earliest_deadline}}`.

## Example: outsourcing before the day starts

`apply` may return `fg.OutsourceRequest(node)` or `fg.Reject(node)`. FleetGym then closes the request
and charges `outsourcing` (the cost in `constraints.outsourcing`) or `rejected`; the validator checks
both.

```{literalinclude} ../../../examples/23_decision_layers/plugins.py
:language: python
:start-at: "# 3. Outsourcing"
:end-before: "# 4. A limit"
```

```yaml
# needs plugin: outsource (registered above)
extends: SVRP-v1
fleet: {sizing: fixed}
constraints: {outsourcing: {cost: per_customer, value: from_instance}}   # the field outsourcing_costs
decisions:
  layers:
    outsource: {by: agent, when: start_of_day}
  routing: {decide: next_node, by: agent, when: vehicle_free}
objective: {distance: 1.0, outsourcing: 1.0, unserved: 100.0}
```

## Run it

Import the file that registers the layer before you build the environment. On the command line, name it
with `--plugins`: `fleetgym explain my.yaml --plugins plugins.py`.

The script of example 23 plays both problems, with a policy that decides both kinds of epochs:

```{literalinclude} ../../../examples/23_decision_layers/decision_layers.py
:language: python
:start-at: "class LoadAndDrive"
:end-before: "def describe"
```

## What FleetGym guarantees, and what it cannot

- Layers see only what is known. `check_non_anticipativity` covers their options, what they show the
  agent and their rules.
- Clones, forks and saved states include the layer's state.
- A layer can only remove routing actions. If nothing is left to do, an error names the layer.
- The validator checks the physics of the episode and what a layer closes, but it does not know your
  layer's own rule. Every layer decision is a `layer` row in the event log, so you can check the rule
  yourself; example 23 does it in a few lines.
- Not in this version: layers with planned routes or `dispatch`, and with the multi-agent API.
