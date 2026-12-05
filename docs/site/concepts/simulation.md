# Simulation and decisions

FleetGym simulates with a **discrete-event engine**. Time jumps from event to event (a vehicle
arrives, a service starts or ends, a request arrives), and the agent is asked only at **decision
epochs**.

## Epochs and actions

Every decision epoch has a **kind**: `routing` (a vehicle chooses its next move), `request` (a
released request is decided) or `recourse` (a capacity failure is resolved). The observation says
which (`obs["epoch_kind"]`, one-hot), and one action space serves all kinds; the mask disables the
actions of the other kinds. What an action means follows from `decisions` ({doc}`../guides/write-your-yaml`, step 7):

| `decisions` | The agent chooses | Action space |
| --- | --- | --- |
| `next_node` (default) | the next node of the vehicle that must decide | `Discrete(max_nodes)` (`+1` wait with dynamic requests) |
| `accept_reject` + a routing rule | reject, accept or outsource the request that just arrived | `Discrete(3)` |
| `assign` + a routing rule | the vehicle for the request that just arrived, or reject | `Discrete(V + 1)` |
| `requests` and `routing: next_node` both by the agent | at request epochs the request decision, at routing epochs the next node | `Discrete` of the larger part |
| `plan_choice` with K candidates | keep the current plans (reject) or adopt one of K proposed plans | `Discrete(K + 1)` |
| `dispatch` | which pending requests leave now | `MultiBinary(max_nodes)` (masks in pairs) |

OR planners can also submit a whole plan with `env.step_plan(SetPlan(routes))` (planned routing
and dispatch).

With `epochs: sequential` one vehicle builds its whole route before the next starts (the classical
construction setting of neural combinatorial optimization). With `epochs: on_event` all vehicles move
concurrently and decide when they become free. With `epochs: periodic` decisions fall every
`period` time units.

## What the agent sees

Constraints, masks and observations read the simulator only through an **information state**: what
is known now. Unrevealed values appear as forecasts, and the observation says which values are known.
A mask allows exactly the actions that keep the plan feasible given what is known, including the
return to the depot; under uncertainty an allowed action can still fail later, and recourse handles
that.

## Rewards

The reward of a step is minus the weighted cost realized since the previous epoch; the components
are in `info["costs"]`. Summed over an episode, the rewards equal minus the total cost recomputed by
the validator (tested). Lexicographic objectives are scalarized with a factor of 10⁶ per level.

Objectives that maximize something use a revenue component with a negative weight:
`{served_demand: -1}` rewards each unit of demand when it is delivered (preset `dastpak2022-vcsd`). Only revenue
components may have negative weights.

## Snapshots

`env.get_state()` and `env.set_state()` copy everything, including random generator states, and
`env.clone()` makes an independent copy that shares the true future. Planners must use
`env.fork(seed)` instead, which keeps the revealed past and redraws the hidden future
({doc}`uncertainty`).
