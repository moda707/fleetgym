# What policies and plugins can read

A policy gets `obs` and `info` at every decision. A plugin (constraint, layer, rule) gets the
**information state**; a policy reads the same object as `env.simulator.info`. It has only what is known
now, never the future.

## A policy of your own

```python
import numpy as np

from fleetgym.baselines import run_episode
from fleetgym.baselines.protocol import PolicyBase


class MostUrgent(PolicyBase):
    """Drive to the customer whose window closes first; wait when there is none."""

    name = "most_urgent"

    def act(self, obs, info):
        state = self.env.simulator.info
        valid = np.flatnonzero(info["action_mask"])
        customers = valid[(valid > 0) & (valid < state.n_nodes)]
        if customers.size:
            return int(min(customers, key=lambda i: state.time_windows[i, 1]))
        return int(valid[-1])  # wait if allowed (the last action), else the depot (0)


episode = run_episode(env, MostUrgent(), seed=0)
```

It fits `next_node` on a problem with time windows. With other decisions, look at
`info["epoch_kind"]` first.

## `info`, returned by `reset` and `step`

| Key | Content |
| --- | --- |
| `action_mask` | which actions are valid now |
| `epoch_kind` | the kind of decision: `routing`, `requests`, `recourse`, or the name of a layer |
| `vehicle` | the vehicle that decides (`None` at `requests` epochs) |
| `time` | the clock |
| `costs`, `total_costs` | cost components since the previous decision, and since the start |

## `env.simulator.info`, the information state

| Name | Content |
| --- | --- |
| `time` | the clock |
| `n_nodes`, `n_vehicles` | node 0 is the depot; with requests of the day, every request has its own node |
| `distances`, `travel_times` | matrices; travel times are the expected ones |
| `time_windows` | `[open, close]` per node, or `None` |
| `demands`, `service_times` | per node: the value if known, else the forecast |
| `open_demands` | what is still to be served: less than `demands` at a customer served in part |
| `known("demand")` | per node, whether the value is known |
| `pending()` | which customers can still be served and have no vehicle on the way |
| `request_status()` | the status of each node (below) |
| `release_times` | when each request became known; NaN if not yet |
| `vehicle(i)` | vehicle `i` (below) |
| `layer(name)` | the state of a decision layer |
| `problem.instance`, `problem.value("a.b")` | the instance, and a spec value with `from_instance` resolved |

For a request that has not arrived, every value above is NaN (its status is 5). One exception:
`problem.instance` of a dynamic episode holds the whole day, also the requests that have not arrived. A
policy or plugin must not read those there; `check_non_anticipativity` (plugins) and
`check_policy_non_anticipative` (policies) find the ones that do.

**Status of a node** (`fleetgym.sim.state.RequestStatus`): 0 pending, 1 a vehicle is on its way,
2 served, 3 unserved at the end, 4 the depot, 5 not released yet, 6 rejected, 7 canceled,
8 outsourced.

**Vehicle `info.vehicle(i)`:**

| Name | Content |
| --- | --- |
| `node` | where it is; while it drives, where it is going |
| `time` | when it became free; while it drives, its expected arrival; from its arrival at a customer until the service ends, the arrival (also while it waits for the window to open) |
| `status` | 0 not started, 1 idle, 2 driving, 3 serving, 4 done |
| `capacity`, `load` | `load` is what it has delivered since it last left the depot full |
| `route`, `route_start` | the nodes visited, and when it first left the depot |
| `waiting`, `waits` | whether it waits now, and its waits in a row |

## `obs`, the default observation

Every array has a fixed size and is padded with zeros. Values are not normalized.

| Key | Shape | Columns |
| --- | --- | --- |
| `nodes` | `(max_nodes, 10)` | x, y, demand, window open, window close, service time, pending, is depot, demand known, under decision |
| `node_valid` | `(max_nodes,)` | 1 for a real node that is known |
| `vehicle` | `(6,)` | the deciding vehicle: x, y, free capacity, time, time since its first departure, at the depot |
| `vehicles` | `(max_vehicles, 6)` | status, x, y, free capacity, time, has left the depot |
| `vehicle_valid` | `(max_vehicles,)` | 1 for a vehicle that exists |
| `globals` | `(4,)` | time, pending requests, vehicles used, share of requests served |
| `action_mask` | `(n_actions,)` | 1 for a valid action |
| `epoch_kind` | `(3 + layers,)` | one-hot: routing, requests, recourse, then each layer |
| `layers` | `(max_nodes, layers)` | with decision layers: what each layer shows |
| `context` | `(values,)` | with global uncertainty sources: their values |

## `env.scenario`, the realized day

For analysis after an episode, never for a policy. With requests of the day it has the keys
`request.release`, `request.site`, `request.x`, `request.y`, `request.demand`, `request.service_time`,
`request.tw_open`, `request.tw_close` and `request.cancel`. Each has **one entry per node**: entry 0 is
the depot, and the release time of an unused slot is infinite.

## `env.event_log`, what happened

One row per event, as a dict that has **only the keys of its kind**: use `row.get("vehicle")` when you go
through all rows. `env.event_log.of_kind("depart")` gives the rows of one kind, `env.event_log.to_table()`
an Arrow table with every column. The rows you will need most:

| `kind` | Keys besides `time` |
| --- | --- |
| `request` | `node`: a request arrives |
| `accept`, `reject`, `cancel` | `node` |
| `layer` | `component` (the layer), `vehicle`, `action` (the option taken) |
| `depart` | `vehicle`, `from_node`, `node`, `value` (the distance) |
| `arrive` | `vehicle`, `node` |
| `service_start`, `service_end` | `vehicle`, `node`; at the start also `quantity` and `load` |
| `restock` | `vehicle`: it reloads at the depot |
| `route_end` | `vehicle`, `value` (the route's duration) |
| `unserved` | `node`, at the end of the day (no `time`) |
| `cost` | `component`, `amount`, and `vehicle` or `node` if it belongs to one |

The docstring of `fleetgym.eventlog.schema` lists every kind (`help(fleetgym.eventlog.schema)`).
