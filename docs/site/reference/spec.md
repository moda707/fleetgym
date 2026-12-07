# Spec reference

Every key a problem spec (YAML) can have, generated from FleetGym's models (`scripts/build_spec_reference.py`; do not edit by hand). For how to choose the keys for your problem, read {doc}`../guides/write-your-yaml` first.

Keys left out take their default.

**Values from the instance.** Wherever a value can be read from the instance, write `{from_instance: <field>}` (any field the instance has, for example `{from_instance: demands}`). Some keys also accept the bare `from_instance`, which reads their default field:

| Key | Bare `from_instance` reads |
| --- | --- |
| `fleet.types.*.capacity` | `capacity` |
| `fleet.types.*.count` | `n_vehicles` |
| `uncertainty.demand.*` | `demands` |
| `uncertainty.service_time.*` | `service_times` |
| `constraints.route_duration.max` | `max_route_duration` |
| `fleet.reload_time` | `reload_time` |
| `decisions.routing.wait` | `wait` |
| `constraints.outsourcing.value` | `outsourcing_costs` |
| `constraints.time_windows.breaks` | `service_breaks` |
| `dynamics.request_class.location.data` | `customer_coords` |

## Top level

| Key | Value | Default | Meaning |
| --- | --- | --- | --- |
| `id` | text (optional) | none | Environment ID, for example ``CVRP-v1``. Optional for ad-hoc specs. |
| `meta` | mapping with `name`, `description`, `status`, `references`, `instances`, `expected` | `{status: experimental, references: []}` | Documentation and replication data (not hashed). |
| `instance_source` | mapping with `type`, `paths`, `format` or mapping with `type`, `collection`, `name`, `first_customers`, `drop` (optional) | none | Where instances come from when none is passed to the environment. |
| `network` | `{type: <name>, ...}`, see [network type](#catalogue-networks) | `{type: euclidean}` | How distances and travel times are computed (``{type: euclidean}`` by default). |
| `fleet` | mapping with `sizing`, `types`, `shift`, `multi_trip`, `reload_time`, `end_route` | required | The vehicles: types, sizing (``fixed``, ``limited``, ``unlimited``) and shift. |
| `constraints` | mapping, see [constraints](#keyed-constraints) | (empty) | Constraints by name (capacity, time windows, route duration, outsourcing, your own). |
| `uncertainty` | mapping, see [uncertainty](#keyed-uncertainty) | (empty) | Uncertain parameters by source (``demand``, ``service_time``, ``travel_time``): their distribution and when they are revealed. Absent: everything is known. |
| `dynamics` | mapping with `arrivals`, `request_class`, `cutoff`, `cancellations`, `max_requests`, `overflow`, `initial_requests`, `initial_infeasible` (optional) | none | Requests released during the day. Absent: every request is known at the start. |
| `decisions` | mapping with `requests`, `routing`, `layers`, `commitment`, `observation` | see the section below | When decisions are taken, who takes which (the agent or a rule) and what they commit. |
| `recourse` | mapping, see [recourse](#keyed-recourse) | (empty) | What happens on a failure (``capacity_failure``), by failure type. |
| `objective` | mapping, see [objective](#keyed-objective) | required | Weighted cost components, or a lexicographic order. |
| `agents` | mapping with `mode`, `api`, `reward`, `reward_mix`, `conflict` | `{mode: single, api: aec, reward: global, conflict: priority}` | Single agent, or one agent per vehicle. |
| `ev` | `Any` | none | Reserved for the EV module (not in this version). |

(meta)=
## meta

Documentation and replication data. Not hashed and never inherited through ``extends``.

| Key | Value | Default | Meaning |
| --- | --- | --- | --- |
| `name` | text (optional) | none | Display name. |
| `description` | text (optional) | none | One-paragraph description. |
| `status` | `stable` \| `experimental` \| `planned` | `experimental` | ``stable``: passes the replication suite. ``experimental``: implemented, not yet replicated. ``planned``: validates against the schema but cannot be made into an environment in this version. |
| `references` | list of text | (empty) | Citation keys of the defining papers. |
| `instances` | `Any` | none | Benchmark instances used for replication (free-form). |
| `expected` | `Any` | none | Replication targets (free-form until the replication suite defines its schema). |

(collectionsource)=
## instance_source (`type: collection`)

One instance of a benchmark collection with a shipped manifest, downloaded and verified.

| Key | Value | Default | Meaning |
| --- | --- | --- | --- |
| `type` | `collection` | `collection` | ``collection``. |
| `collection` | text | required | Collection name: ``cvrplib/X`` or ``solomon/100`` (listed in the spec reference). |
| `name` | text | required | Instance name in the collection's manifest, for example ``r101``. |
| `first_customers` | integer > 0 (optional) | none | Keep only the first ``n`` customers (in file order), as papers that use subsets do. |
| `drop` | list of `time_windows` \| `service_times` | (empty) | Instance fields to remove (``time_windows``, ``service_times``), for problems that ignore them. |

(filessource)=
## instance_source (`type: files`)

Load instances from files or instance sets (relative paths resolve against the config file).

A path may be an instance file (FleetGym JSON, VRPLIB or Solomon) or the folder of an instance set (`fleetgym.data.read_instance_set`); each episode draws one instance among all of them.

| Key | Value | Default | Meaning |
| --- | --- | --- | --- |
| `type` | `files` | `files` | `files`. |
| `paths` | list of text | required | Instance files or instance-set folders (relative paths resolve against the config file); each episode draws one instance among all of them. |
| `format` | `fleetgym` \| `vrplib` \| `solomon` (optional) | none | File format: `fleetgym`, `vrplib` or `solomon` (none: recognized from the file). |

(fleetspec)=
## fleet

The fleet: vehicle types, sizing mode and shift.

| Key | Value | Default | Meaning |
| --- | --- | --- | --- |
| `sizing` | `fixed` \| `limited` \| `unlimited` | `unlimited` | ``fixed``: exactly ``count`` vehicles per type are available. ``limited``: at most ``count`` may be used. ``unlimited``: as many as needed. |
| `types` | list of mapping with `name`, `capacity`, `count`, `fixed_cost` | (empty) | ``from_instance`` (the default): the instance's ``vehicle_types`` (capacity, count, fixed cost). Or explicit types, for quick experiments. |
| `shift` | list of number or `from_instance` (optional) | none | Start and end of the working day: two numbers, ``from_instance`` (the instance's ``shift_start``, 0 if absent, and ``shift_end``), or ``None`` for no shift limits. |
| `multi_trip` | true/false (optional) | none | A vehicle that returns to the depot during the day reloads and its route goes on (it may leave again); a full vehicle may only go to the depot. ``false``: returning to the depot ends the route (recourse trips excepted). Not given: ``false``, except that vehicles the agent routes reload when requests arrive during the day (ADR 0015). |
| `reload_time` | number >= 0 or `from_instance` or `{from_instance: <field>}` (optional) | none | Time a reload at the depot takes: a number, or ``from_instance`` (the instance's global ``reload_time``). ``None``: reloading is instantaneous. |
| `end_route` | `anytime` \| `while_others_work` \| `when_nothing_reachable` | `anytime` | ``anytime``: a vehicle at the depot may end its day whenever it wants (with requests of the day: while another vehicle still works, or when nothing is left to do). ``while_others_work``: that rule, also without requests of the day, so the last vehicle serves every customer it can. ``when_nothing_reachable``: only when no customer is feasible for it. |

(vehicletypespec)=
### fleet.types

One vehicle type.

| Key | Value | Default | Meaning |
| --- | --- | --- | --- |
| `name` | text | required | Type name, unique in the fleet. |
| `capacity` | number > 0 or `from_instance` or `{from_instance: <field>}` (optional) | none | Vehicle capacity; ``from_instance`` reads the instance's capacity. |
| `count` | integer > 0 or `from_instance` or `{from_instance: <field>}` (optional) | none | Number of vehicles; required for ``fixed`` and ``limited`` fleets, forbidden for ``unlimited`` ones. ``from_instance`` reads the instance's vehicle count. |
| `fixed_cost` | number >= 0.0 | `0.0` | Cost charged once per vehicle used. Not built in this version: a positive value raises `NotInScopeError` when the environment is built (use the ``vehicles`` objective weight). |

(keyed-constraints)=
## constraints

A mapping from a constraint name to its parameters. The possible keys are listed in [constraint](#catalogue-constraints).

(keyed-uncertainty)=
## uncertainty

A mapping from an uncertain parameter to how it is uncertain (below). The possible keys are listed in [uncertainty source](#catalogue-uncertainty-sources).

(uncertainspec)=
### uncertainty.<parameter>

An uncertain parameter: a distribution plus when its realization is revealed.

YAML forms (flat):

```yaml
# not a spec
demand: {revealed: on_arrival}           # the instance gives the distribution
demand: {dist: poisson, mean: from_instance, revealed: on_arrival}
```

| Key | Value | Default | Meaning |
| --- | --- | --- | --- |
| `dist` | `{dist: <name>, ...}`, see [distribution](#catalogue-distributions) (optional) | none | The distribution of the parameter, or ``None``: each instance gives it in its ``distributions`` block (ADR 0023). |
| `revealed` | `never` \| `a_priori` \| `on_request` \| `on_departure` \| `on_arrival` \| `on_completion` | required | When the realization becomes known to the agent. ``a_priori``: at the start of the episode. ``on_request``: when the request is released (at the start for customers known then). ``on_departure``: when a vehicle leaves for the customer. ``on_arrival``: when a vehicle arrives there (for ``travel_time``: when the arc has been driven, the only choice). ``on_completion``: when service ends (service times only). ``never``: not used by the built-in sources. Demand: ``a_priori``, ``on_request``, ``on_departure`` or ``on_arrival``; service time: those or ``on_completion``. |
| `forecast` | `none` \| `mean` | `mean` | What the agent sees before the realization: nothing, or the distribution's mean. |
| `scope` | `global` \| `node` \| `arc` (optional) | none | What one draw covers: ``node`` (one value per node: the default for ``demand`` and ``service_time``), ``arc`` (one per arc: ``travel_time``) or ``global`` (one draw for the whole episode, of ``size`` values: a context such as the weather, which other sources use through ``{source: <name>}`` parameters or ``affine_context``). A source with a name of your own must be ``global``. |
| `size` | integer > 0 (optional) | none | The number of values of a global source (default 1). |

(dynamicsspec)=
## dynamics

Requests arriving during the day.

The model declares that requests arrive and how they are handled; the numbers may come from each instance (ADR 0023): the instance's ``distributions`` block gives ``arrivals`` (the process, written like the spec's), ``request.location``, ``request.demand``, ``request.time_window_width``, ``request.service_time`` and ``cancellation``, and its global ``cutoff`` field the cutoff. What the spec gives is used first.

| Key | Value | Default | Meaning |
| --- | --- | --- | --- |
| `arrivals` | `{process: <name>, ...}`, see [arrival process](#catalogue-arrival-processes) (optional) | none | The arrival process, ``{process: poisson, rate: ...}`` or ``{process: nhpp, profile: ...}`` (none: the instance's ``distributions.arrivals``). |
| `request_class` | `{sample: <name>, ...}`, see [request sampler](#catalogue-request-samplers) | `{sample: attributes}` | How a request's attributes are drawn: ``sample`` names the request sampler (``attributes``, the default: one distribution per attribute, or the instance's ``distributions.request.*``; ``rows``: whole customer records), the other keys are its parameters. |
| `cutoff` | number >= 0.0 (optional) | none | Time after which no requests arrive. Left out: the instance's ``cutoff``, if it has one. |
| `cancellations` | `{dist: <name>, ...}`, see [distribution](#catalogue-distributions) (optional) | none | A 0/1 distribution (for example ``{dist: bernoulli, p: 0.1}``): whether a request cancels; it cancels at a time uniform between its release and its deadline. None: no cancellations (or the instance's ``distributions.cancellation``). |
| `max_requests` | integer > 0 | required | Upper bound on the number of requests released during the day (the customers known at the start do not count); observations are padded to it. It does not cut the arrival process: a day with more arrivals is handled by ``overflow``. |
| `overflow` | `error` \| `reject` | `error` | What happens if a scenario has more requests than ``max_requests``: ``error`` raises, ``reject`` rejects the extra requests automatically (logged and charged as rejected). |
| `initial_requests` | `instance` \| `mandatory` \| `none` | `instance` | ``instance``: the instance's customers are requests known at the start, decided like any other request. ``mandatory``: the same requests, but they must be served: they are accepted at the start, in node order, by the routing rule (an instance whose initial requests do not fit raises `InstanceError`); with interfaces that route themselves (``next_node``) it is the same as ``instance``. ``none``: only requests arriving during the day (the instance's customers serve as data, for example for the location distribution). |
| `initial_infeasible` | `error` \| `serve_all` | `error` | What happens when mandatory initial requests do not fit within the time limits. ``error`` raises `InstanceError`. ``serve_all``: they are planned without the closing times, the route may end late, and no other request is accepted that day (Ulmer, Mattfeld and Koester 2017, Section 3.1); the log records an ``initial_overtime`` row. Only time limits are relaxed: requests that exceed the capacity still raise. |

(decisionsspec)=
## decisions

Who decides what, and when (ADR 0028, 0036).

Each decision says what is decided (``decide``), who decides (``by``: ``agent`` or a rule) and when (``when``):

```yaml
# not a spec
decisions:
  requests: {decide: accept_reject, by: agent, when: on_release}
  routing: {decide: insertion, by: {rule: cheapest_insertion}}
```

A decision epoch is any moment a decision of the agent falls due; its kind (``requests``, ``routing`` or ``recourse``, for ``recourse: {remainder: ask}``) is in the observation.

| Key | Value | Default | Meaning |
| --- | --- | --- | --- |
| `requests` | mapping with `decide`, `by`, `when`, `period` (optional) | none | Decisions on released requests; absent: every released request is accepted (the routing decides whether it is served). |
| `routing` | mapping with `decide`, `by`, `when`, `period`, `candidates`, `generator`, `builder`, `departure`, `wait`, `wait_at` | see the section below | Who routes the vehicles, what the agent decides and when (default: the agent picks the next node of each vehicle when it is free). |
| `layers` | mapping from the names of your layers to `by`, `when` and their own parameters | (empty) | Your own decisions tied to the routing (``next_node``), for example which parcels a vehicle loads before it leaves. Each is a registered `fleetgym.DecisionLayer`, with who decides (``by``) and when (``when``). |
| `commitment` | `next_stop` \| `vehicle` \| `route` \| `diversion` | `next_stop` | What a decision fixes: ``next_stop`` (the next destination; planned routes may move requests between vehicles), ``vehicle`` (a request stays with the vehicle it was accepted for: required by ``decide: assign`` with agent routing, optional with planned routing), ``route`` (a dispatched route is fixed in full: ``dispatch``); ``diversion`` (the EV module's en-route changes). |
| `observation` | `{builder: <name>, ...}`, see [observation builder](#catalogue-observation-builders) | `{builder: padded_graph}` | Observation builder (``padded_graph`` by default; custom builders: ADR 0032). |

(requestdecisions)=
### decisions.requests

What happens to a released request (ADR 0028, 0036).

| Key | Value | Default | Meaning |
| --- | --- | --- | --- |
| `decide` | `accept_reject` \| `assign` | required | What is decided: ``accept_reject`` (accept, reject, or outsource with the ``outsourcing`` constraint) or ``assign`` (the request's vehicle, or reject). Leaving ``requests`` out accepts every request. |
| `by` | `agent` or `{rule: <name>, ...}`, see [request rule](#catalogue-request-rules) | `agent` | Who decides: ``agent``, or a registered request rule ``{rule: <name>, **params}``. |
| `when` | `on_release` \| `on_vehicle_arrival` \| `periodic` | `on_release` | When: ``on_release`` (as soon as the request is released), ``on_vehicle_arrival`` (at the next arrival of a vehicle at a node, the requests released since then one by one in release order, Ulmer et al.; while a vehicle waits with nothing planned, at once) or ``periodic`` (every ``period``; reserved: not built in this version). |
| `period` | number > 0.0 (optional) | none | Time between decisions; with ``when: periodic`` only. |

(routingdecisions)=
### decisions.routing

How vehicles are routed (ADR 0028, 0036).

| Key | Value | Default | Meaning |
| --- | --- | --- | --- |
| `decide` | `next_node` \| `plan_choice` \| `dispatch` \| `ev_route` \| `insertion` or `{name: <name>, ...}`, a routing decision of your own | `next_node` | What is decided. With ``by: agent``: ``next_node`` (the next node of a vehicle), ``plan_choice`` (one of the candidate plans a generator proposes for a new request, ADR 0029), ``dispatch`` (which pending requests leave now; ``builder`` routes them) or ``ev_route`` (the EV module's next station and target battery level), or a decision of your own by its registered name (a class that inherits from `fleetgym.NextNode`), for example the next customer "directly or through the depot"; it has the same settings as ``next_node``. With a rule: ``insertion`` (the rule inserts each accepted request into a vehicle's planned route). Default: ``next_node`` with the agent, ``insertion`` with a rule. |
| `by` | `agent` or `{rule: <name>, ...}`, see [routing rule](#catalogue-routing-rules) | `agent` | Who decides: ``agent``, or a registered routing rule ``{rule: cheapest_insertion, **params}``. |
| `when` | `vehicle_free` \| `sequential` \| `periodic` (optional) | `vehicle_free` | When the agent decides: ``vehicle_free`` (each time a vehicle is free to move; vehicles move at the same time; the default for ``next_node``), ``sequential`` (one vehicle builds its whole route, then the next starts; static problems, ``next_node``) or ``periodic`` (every ``period``; ``dispatch``). Not given with a rule (it acts whenever needed) nor with ``plan_choice`` (the plan is chosen with the request decision, at ``requests.when``). |
| `period` | number > 0.0 (optional) | none | Time between decisions; with ``when: periodic`` only. |
| `candidates` | integer > 0 (optional) | none | ``plan_choice`` only: K, the most candidate plans offered for a request. |
| `generator` | `{name: <name>, ...}`, see [plan generator](#catalogue-plan-generators) (optional) | none | ``plan_choice`` only: the plan generator (default ``cheapest_insertions``). |
| `builder` | `{rule: <name>, ...}`, see [routing rule](#catalogue-routing-rules) (optional) | none | ``dispatch`` only: the routing rule that builds routes from the dispatched requests (default ``cheapest_insertion``). |
| `departure` | `drive_first` \| `wait_first` (optional) | none | Planned routes (``insertion``, ``plan_choice``) only: when a vehicle leaves for the next stop of its plan. ``drive_first`` (the default): at once, waiting there for the window to open. ``wait_first``: it waits where it is and leaves just in time for the start of service, so the rest of its plan stays open to change for longer. |
| `wait` | `next_event` or number > 0 or `from_instance` or `{from_instance: <field>}` (optional) | none | ``next_node`` with requests of the day: what the wait action does. ``next_event`` (the default): the vehicle is asked again when something happens (a request arrives or cancels, another vehicle arrives or finishes a service). A number: it waits exactly that long, then decides again; to wait longer, it waits again. ``from_instance``: the instance's ``wait``. Limits on waiting are custom constraints (``Constraint.allow_wait``). Without requests of the day a vehicle waits only if a length is given and ``recourse.capacity_failure`` leaves remainders open: it may then wait while another vehicle is on its way to a customer, whose remainder it could take. |
| `wait_at` | `anywhere` \| `depot` (optional) | none | Where a vehicle may wait: ``anywhere`` (the default) or ``depot``. |

(layerparams)=
### decisions.layers.<name>

Parameters every decision layer has (ADR 0043); a layer's own parameters subclass it.

| Key | Value | Default | Meaning |
| --- | --- | --- | --- |
| `by` | `agent` or `{rule: <name>, ...}`, a layer rule of your own | `agent` | Who decides: ``agent``, or a registered layer rule ``{rule: <name>, **params}`` (the agent then sees routing decisions only). |
| `when` | `vehicle_free` | `vehicle_free` | ``vehicle_free``: just before each routing decision of a vehicle (the only value). |

(keyed-recourse)=
## recourse

A mapping from a failure type to the recourse rule: a name (`return_to_depot`) or `{rule: <name>, ...}`; see [recourse rules](#catalogue-recourse-rules). The possible keys are listed in [failure type](#catalogue-failure-types).

A recourse rule, in one of three forms.

* ``{serve: what_fits | none, remainder: come_back | open | outsource | ask | <custom rule>, <params>}``: the documented form. ``serve`` is what the vehicle delivers before the rest is resolved; ``remainder`` is what happens to the rest: the vehicle restocks at the depot and comes back (``come_back``), the rest stays open for any vehicle (``open``), a third party takes it (``outsource``), or the policy chooses at a recourse epoch (``ask``).
* ``{rule: <name>, <params>}`` or just ``<name>``: the registered rule directly (the stored form; the two forms of the same rule have the same hash).

(keyed-objective)=
## objective

A mapping from a cost component to its weight. The possible keys are listed in [cost component](#catalogue-cost-components).

(agentsspec)=
## agents

Single- or multi-agent setup.

| Key | Value | Default | Meaning |
| --- | --- | --- | --- |
| `mode` | `single` \| `multi` | `single` | ``single``: one agent decides for every vehicle. ``multi``: one agent per vehicle (PettingZoo). |
| `api` | `aec` \| `parallel` | `aec` | ``aec``: agents act one at a time. ``parallel``: every vehicle that needs a decision acts at once. |
| `reward` | `global` \| `individual` \| `mixed` | `global` | ``global``: every agent receives the total reward. ``individual``: each agent receives its own costs. ``mixed``: ``reward_mix * global + (1 - reward_mix) * individual``. |
| `reward_mix` | number >= 0.0 <= 1.0 (optional) | none | Weight of the global reward, in [0, 1]; required with ``reward: mixed`` and only then. |
| `conflict` | `priority` \| `distance` \| `lottery` \| `reject` | `priority` | Parallel API, two vehicles choosing the same customer at once: ``priority`` (the lowest vehicle index wins), ``distance`` (the nearest wins), ``lottery`` (a random winner) or ``reject`` (no decision of that step is applied; every agent is penalized). |

## Catalogue

Every registered plugin, with its parameters.

(catalogue-collections)=
### Benchmark collections

For `instance_source: {type: collection, collection: <name>, name: <instance>}`; the files are downloaded once and verified against their checksums.

- **`cvrplib/X`**: 100 instances, for example `X-n1001-k43`, `X-n101-k25`, `X-n106-k14`.
- **`euro-neurips/2022`**: 250 instances, for example `ORTEC-VRPTW-ASYM-00c5356f-d1-n258-k12`, `ORTEC-VRPTW-ASYM-01829532-d1-n324-k22`, `ORTEC-VRPTW-ASYM-02182cf8-d1-n327-k20`.
- **`solomon/100`**: 56 instances, for example `c101`, `c102`, `c103`.

(catalogue-networks)=
### Network types

- **`euclidean`**: Euclidean coordinates
  - `rounding`: `none` \| `nearest_int` \| `from_instance`; default `none`. ``none`` keeps double precision. ``nearest_int`` rounds each arc to the nearest integer, as in the TSPLIB ``EUC_2D`` convention. ``from_instance``: the instance's convention, its global ``edge_weight_type`` (``EUC_2D`` rounds to the nearest integer; no value or ``EXACT_2D`` keeps double precision).
  - `speed`: number > 0.0; default `1.0`. Travel time equals distance divided by ``speed``.
  - `time_rounding`: `none` \| `ceil`; default `none`. ``none`` keeps travel times as computed. ``ceil`` rounds each travel time up to a whole time unit (Ulmer et al.: Euclidean kilometers at 25 km/h, rounded up to whole minutes). Distances are not affected.
  - `time_model`: `Any`; default none. Reserved for time-dependent travel (not in this version).
- **`matrix`**: Explicit matrices
  - `speed`: number > 0.0; default `1.0`. Travel time = distance / speed when the instance gives no travel-time matrix.

(catalogue-constraints)=
### Constraints

- **`capacity`**: Vehicle capacity
- **`energy`** (reserved: not implemented in this version): Battery and energy (EV module)
- **`outsourcing`**: Outsourcing at a cost
  - `cost`: `per_customer` \| `per_request`; default required. `per_customer` or `per_request`; recorded for VRP-SDO (out of scope), it does not change the charge in this version.
  - `value`: number >= 0 or `from_instance` or `{from_instance: <field>}`; default required. Cost of outsourcing one request: a number, or per node from the instance (bare `from_instance` reads `outsourcing_costs`).
- **`route_duration`**: Maximum route duration
  - `mode`: `hard` \| `soft`; default `hard`. ``hard``: customers that would make the route too long are masked. ``soft``: the excess is reported as the ``overtime`` cost component when the route ends.
  - `max`: number > 0 or `from_instance` or `{from_instance: <field>}` or `depot_due_time`; default `from_instance`. The limit: ``from_instance`` (the default, the instance's ``max_route_duration``), a number, or ``depot_due_time`` (the closing time of the depot's time window).
- **`time_windows`**: Hard or soft time windows
  - `mode`: `hard` \| `soft`; default `hard`. ``hard``: windows are masked. ``soft``: lateness is allowed and reported as the ``lateness`` cost component (priced by ``objective.lateness``). ``soft: true`` is accepted for ``mode: soft``.
  - `waiting`: `allowed` \| `forbidden`; default `allowed`. Whether a vehicle arriving early may wait for the window to open.
  - `early`: `wait` \| `serve`; default `wait`. Soft windows only. ``wait``: service starts when the window opens (with ``waiting: allowed``). ``serve``: service starts on arrival, and the time before the window opens is charged as ``earliness`` (Taş et al. 2012: no waiting, early and late service penalized).
  - `depot`: `enforce` \| `ignore`; default `enforce`. ``enforce``: routes end before the depot's window closes (hard windows). ``ignore``: the depot has no time window, routes may end at any time (Errico et al. 2018). Customer windows apply either way.
  - `breaks`: `none` \| `from_instance`; default `none`. ``none``: no breaks. ``from_instance``: the instance's ``service_breaks`` (a list of ``[start, end)`` intervals, such as a lunch hour): no service starts during a break; a vehicle that would start one waits until the break ends (with ``waiting: allowed``).

(catalogue-uncertainty-sources)=
### Uncertainty sources

- **`breakdown`** (reserved: not implemented in this version): Vehicle breakdowns
- **`demand`**: Customer demand
- **`energy_consumption`** (reserved: not implemented in this version): Noise on energy consumption (EV module)
- **`presence`** (reserved: not implemented in this version): Whether a known customer requests service (stochastic customers, after v0.1)
- **`service_time`**: Service duration at a customer
- **`station_wait`** (reserved: not implemented in this version): Waiting time at a charging station (EV module)
- **`travel_time`**: Travel time of each arc, revealed on arrival: gamma_per_distance, or any scalar distribution per arc (its mean is the expected time)

(catalogue-distributions)=
### Distributions

- **`affine_context`**: base + coef . context + noise (a context source)
  - `context`: text; default required. The name of a global uncertainty source (``scope: global``).
  - `base`: number or `from_instance` or `{from_instance: <field>}`; default required. The value without context: a number, or a node field of the instance (`from_instance`).
  - `coef`: number or list of number or list of list of number or `from_instance` or `{from_instance: <field>}`; default required. The effect of each term: a number (one term), one number per term, a node field of the instance (one term, one coefficient per node), or a table with one row of coefficients per node (per arc, row by row, for travel times), usually given by the instance (``distributions.<source>``).
  - `terms`: `linear` \| `products`; default `linear`. ``linear``: the context values. ``products``: the products of every two of them, squares included, in the order ``w1 w1, w1 w2, ..., w2 w2, ...`` (``k (k + 1) / 2`` terms).
  - `noise`: `{dist: <name>, ...}`, see [distribution](#catalogue-distributions) (optional); default none. A scalar distribution added to each value (none: no noise).
  - `relative`: true/false; default `False`. Whether ``coef`` and ``noise`` are shares of ``base``.
  - `lower`: number (optional); default none. Values below it are set to it (none: no bound).
- **`bernoulli`**: 1 with probability p, else 0
  - `p`: number >= 0.0 <= 1.0; default required. Probability of 1, in [0, 1].
- **`categorical`**: Discrete values with probabilities
  - `values`: list of number; default required. The possible values.
  - `probs`: list of number; default required. Their probabilities, one per value, non-negative, summing to 1.
- **`discrete_triangular`**: Triangular discretized on a grid
  - `low`: number; default required. Lowest value.
  - `mode`: number; default required. Most likely value, with low <= mode <= high.
  - `high`: number; default required. Highest value, larger than `low`.
  - `step`: number > 0.0; default required. Grid step; (high - low) must be a whole number of steps.
- **`discrete_uniform`**: Integers center +- half width, equally likely
  - `center`: number or `from_instance` or `{from_instance: <field>}` or `{source: <global source>}`; default required. Center of the range (a number, or read from the instance: see `from_instance`).
  - `half_width`: integer >= 0; default required. Half width w, a non-negative integer.
  - `floor`: number (optional); default none. Lowest value allowed: the half width shrinks per element so no value falls below it (none: no floor).
- **`empirical`**: Resampling of observed values
  - `values`: list of number or `from_instance` or `{from_instance: <field>}`; default required. Observed values to resample, or `from_instance`.
  - `weights`: list of number (optional); default none. Optional resampling weights, one per value, non-negative, not all zero (not with `values: from_instance`).
- **`exponential`**: Exponential with mean
  - `mean`: number > 0 or `from_instance` or `{from_instance: <field>}` or `{source: <global source>}`; default required. Mean, positive; the rate is 1 / mean (a number, or read from the instance: see `from_instance`).
- **`fixed`**: Always the same value (deterministic case)
  - `value`: number or `from_instance` or `{from_instance: <field>}` or `{source: <global source>}`; default required. The value (a number, or read from the instance: see `from_instance`).
- **`gamma`**: Gamma with shape and mean
  - `shape`: number > 0.0; default required. Shape k, positive.
  - `mean`: number > 0 or `from_instance` or `{from_instance: <field>}` or `{source: <global source>}`; default required. Mean, positive; the scale is mean / shape (a number, or read from the instance: see `from_instance`).
- **`gamma_per_distance`**: Arc travel time Gamma(shape * d, scale)
  - `shape`: number > 0.0; default required. Shape per unit of distance: an arc of length d has shape `shape * d`.
  - `scale`: number > 0.0; default required. Scale of the Gamma, positive.
- **`kde`**: Gaussian kernel density estimate
  - `data`: `from_instance` or `{from_instance: <field>}` or list of list of number; default required. Points to fit (a list of points of one dimension), or `from_instance` (the instance's customer coordinates for request locations).
  - `bandwidth`: `scott` \| `silverman` or number > 0.0; default `scott`. `scott`, `silverman`, or a positive number (scipy's `gaussian_kde` factor).
- **`lognormal`**: exp(mu + sigma Z)
  - `mu`: number; default required. Mean of the underlying normal (of log X).
  - `sigma`: number > 0.0; default required. Standard deviation of the underlying normal, positive.
- **`nodes`**: An instance customer node (request locations only)
  - `weights`: list of number or `from_instance` or `{from_instance: <field>}` (optional); default none. Probability weight of each node (none: every customer equally likely), or `{from_instance: <field>}` (a node field; depots get weight 0). Non-negative, not all zero.
- **`normal`**: Normal(mean, std)
  - `mean`: number or `from_instance` or `{from_instance: <field>}` or `{source: <global source>}`; default required. Mean (a number, or read from the instance: see `from_instance`).
  - `std`: number > 0 or `from_instance` or `{from_instance: <field>}` or `{source: <global source>}`; default required. Standard deviation, positive (a number, or read from the instance: see `from_instance`).
- **`normal_mixture`**: Isotropic normal clusters with weights
  - `centers`: list of list of number; default required. Cluster centers, points of one dimension (two-dimensional for request locations).
  - `std`: number > 0.0; default required. Standard deviation of every coordinate around its center, positive.
  - `weights`: list of number (optional); default none. Probability of each center (none: equal), non-negative, not all zero.
- **`poisson`**: Poisson with mean
  - `mean`: number >= 0 or `from_instance` or `{from_instance: <field>}` or `{source: <global source>}`; default required. Mean (rate), non-negative (a number, or read from the instance: see `from_instance`).
- **`scaled_categorical`**: Multiples of a scale with probabilities
  - `scale`: number or `from_instance` or `{from_instance: <field>}` or `{source: <global source>}`; default required. The base value multiplied by each factor (a number, or read from the instance: see `from_instance`).
  - `factors`: list of number; default required. Multipliers of `scale`.
  - `probs`: list of number; default required. Their probabilities, one per factor, summing to 1.
- **`truncated_normal`**: Normal(mean, std) truncated to [low, high]
  - `mean`: number or `from_instance` or `{from_instance: <field>}` or `{source: <global source>}`; default required. Mean of the untruncated normal (a number, or read from the instance: see `from_instance`).
  - `std`: number > 0 or `from_instance` or `{from_instance: <field>}` or `{source: <global source>}`; default required. Standard deviation of the untruncated normal, positive (a number, or read from the instance: see `from_instance`).
  - `low`: number (optional); default none. Lower truncation bound (none: unbounded below). At least one of `low` and `high` is required.
  - `high`: number (optional); default none. Upper truncation bound (none: unbounded above); larger than `low`.
- **`uniform`**: Continuous uniform on [low, high)
  - `low`: number or `from_instance` or `{from_instance: <field>}` or `{source: <global source>}`; default required. Lower bound, included (a number, or read from the instance: see `from_instance`).
  - `high`: number or `from_instance` or `{from_instance: <field>}` or `{source: <global source>}`; default required. Upper bound, excluded; larger than `low` (a number, or read from the instance: see `from_instance`).
- **`weibull`**: Weibull with shape and scale
  - `shape`: number > 0.0; default required. Shape k, positive.
  - `scale`: number > 0 or `from_instance` or `{from_instance: <field>}` or `{source: <global source>}`; default required. Scale lambda, positive (a number, or read from the instance: see `from_instance`).

(catalogue-arrival-processes)=
### Arrival processes

- **`batch`**: A fixed number of requests every `period`
  - `period`: number > 0.0; default required. Time between batches, positive. Batches arrive at ``offset + k * period`` (k = 0, 1, ...) inside the arrival window, so the schedule does not depend on when sampling starts.
  - `per_period`: integer > 0; default required. Requests in each batch, a positive integer.
  - `offset`: number; default `0.0`. Time of the first batch on the grid (default 0).
- **`nhpp`**: Nonhomogeneous Poisson process
  - `profile`: mapping with `breaks`, `rates`; default required. Piecewise-constant rate: `breaks` (strictly increasing times, one more than `rates`) and `rates` (requests per time unit on `[breaks[i], breaks[i+1])`, non-negative). No request arrives outside the profile.
- **`per_customer`**: Each customer calls with its own probability in its own period
  - `node`: list of integer > 0; default required. The customer of each possible call (an instance node).
  - `start`: list of number; default required. Earliest time of the call.
  - `end`: list of number; default required. Latest time of the call, at least ``start``. Entries of one customer may not overlap.
  - `probability`: list of number >= 0 <= 1; default required. Probability that the call is made, in [0, 1].
- **`poisson`**: Homogeneous Poisson process
  - `rate`: number > 0.0; default required. Expected requests per time unit, positive.
- **`replay`**: The instance's table of requests (`distributions.requests`), replayed exactly: release times, sites and attributes; no randomness

(catalogue-request-samplers)=
### Request samplers

- **`attributes`**: Each attribute from its own distribution (location, demand, window width, service time)
  - `location`: `{dist: <name>, ...}`, see [distribution](#catalogue-distributions) (optional); default none. Where a request is: a point (`kde`, `uniform` on a square, `normal_mixture`; Euclidean networks) or an instance node (`nodes`; any network).
  - `demand`: `{dist: <name>, ...}`, see [distribution](#catalogue-distributions) (optional); default none. Its demand: a scalar distribution (0 when not given).
  - `time_window_width`: `{dist: <name>, ...}`, see [distribution](#catalogue-distributions) (optional); default none. Its window opens at release and closes this long after (capped at the depot's closing time); none: it closes with the depot. Used with the `time_windows` constraint.
  - `service_time`: `{dist: <name>, ...}`, see [distribution](#catalogue-distributions) (optional); default none. Its service time: a scalar distribution (0 when not given).
- **`rows`**: Whole customer records of the instance
  - `fields`: `together` \| `independent`; default `together`. ``together``: a request copies one customer, drawn equally likely: its node (the request's site), demand, service time and time window. ``independent``: each of the four comes from a customer drawn on its own (the EURO-NeurIPS 2022 environment).
  - `infeasible`: `keep` \| `redraw` \| `drop`; default `keep`. What happens to a request no vehicle could serve, leaving the depot at release: service cannot start within its window, the vehicle cannot be back before the depot closes (or the shift ends), or its demand exceeds every vehicle's capacity. ``keep``: it arrives anyway. ``redraw``: it is drawn again (`InstanceError` after 1,000 draws in a row), so the number of requests does not change. ``drop``: it never arrives (and does not count for ``max_requests``), so fewer requests arrive than the arrival process gives.
  - `time_window`: `from_row` or mapping with `width`; default `from_row`. ``from_row``: a customer's own window (absolute times). ``{width: <dist>}``: the window opens at release and stays open a drawn width (capped at the depot's closing time).

(catalogue-failure-types)=
### Failure types (recourse)

- **`capacity_failure`**: Demand revealed at a customer exceeds the remaining load
- **`energy_failure`** (reserved: not implemented in this version): Battery shortfall (EV module)
- **`time_window_failure`**: A vehicle arrives after a hard time window closes (random times or forced trips): rules skip, serve_late, outsource, agent_decides

(catalogue-recourse-rules)=
### Recourse rules

- **`agent_decides`**: The policy chooses at a recourse decision epoch
  - `per_customer`: number >= 0 or `from_instance` or `{from_instance: <field>}`; default `0.0`. Fixed cost per outsourced customer (a number, or read from the instance).
  - `per_unit`: number >= 0 or `from_instance` or `{from_instance: <field>}`; default `0.0`. Cost per unit of demand outsourced (a number, or read from the instance).
  - `options`: list of `return_to_depot` \| `outsource` \| `skip` \| `serve_late`; default `('return_to_depot', 'outsource')`. What the policy may choose. Capacity failures: ``return_to_depot`` (restock and come back) and/or ``outsource`` (priced like the ``outsource`` rule). Time-window failures: ``skip`` and one of ``serve_late`` and ``outsource`` (the depot action skips, the customer's action takes the other option).
  - `partial_service`: true/false; default `True`. Serve what fits before the recourse epoch.
- **`outsource`**: Outsource the demand that does not fit
  - `per_customer`: number >= 0 or `from_instance` or `{from_instance: <field>}`; default `0.0`. Fixed cost per outsourced customer (a number, or read from the instance).
  - `per_unit`: number >= 0 or `from_instance` or `{from_instance: <field>}`; default `0.0`. Cost per unit of demand outsourced (a number, or read from the instance).
  - `partial_service`: true/false; default `True`. ``True``: serve what fits and outsource the rest. ``False``: outsource the whole remaining demand of the failing customer.
- **`return_to_depot`**: Restock at the depot and come back
  - `partial_service`: true/false; default `True`. ``True``: serve what fits, restock at the depot, come back and finish. ``False``: restock first, then come back and serve (demand above capacity still needs several trips).
  - `on_exact_depletion`: `continue` \| `restock`; default `continue`. ``continue``: a vehicle emptied exactly by a customer continues, and fails at the next customer with positive demand. ``restock``: it restocks at the depot right away (when customers are still pending) and decides its next customer from there.
- **`serve_late`**: Time window missed: serve anyway, the lateness is charged
- **`skip`**: Time window missed: leave the customer unserved
- **`split`**: Serve what fits; the rest stays open for any vehicle

(catalogue-request-rules)=
### Request rules


(catalogue-routing-rules)=
### Routing rules

- **`cheapest_insertion`**: Insert at the cheapest feasible position

(catalogue-plan-generators)=
### Plan generators

- **`cheapest_insertions`**: The K cheapest feasible insertions of the request into the current plans

(catalogue-observation-builders)=
### Observation builders

- **`padded_graph`**: Padded node, vehicle and global feature arrays

(catalogue-cost-components)=
### Cost components

- **`charge`**: EV charging time (ev.shortest_path)
- **`charging_time`** (reserved: not implemented in this version): Time spent charging (EV module)
- **`distance`**: Total travel distance
- **`drive`**: EV driving time (ev.shortest_path)
- **`earliness`**: Total time served before windows open (soft windows, `early: serve`)
- **`emissions`** (reserved: not implemented in this version): Emissions
- **`energy`** (reserved: not implemented in this version): Energy cost (EV module)
- **`idle`**: Total time of wait actions (`decisions.routing.wait` with a fixed length)
- **`imbalance`** (reserved: not implemented in this version): Workload imbalance
- **`lateness`**: Total lateness under soft time windows
- **`outsourcing`**: Outsourcing cost
- **`overtime`**: Route time beyond a soft duration limit
- **`rejected`**: Requests rejected
- **`served_demand`**: Demand delivered (a revenue: give it a negative weight)
- **`time`**: Total travel time
- **`unserved`**: Requests left unserved
- **`vehicles`**: Number of vehicles used
- **`wait`**: EV waiting time at charging stations (ev.shortest_path)
- **`waiting`**: Total time vehicles wait at customers for a window to open
