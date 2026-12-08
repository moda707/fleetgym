# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the package uses
[Semantic Versioning](https://semver.org/). Environment IDs are versioned separately (`-v0`, `-v1`).

## [Unreleased]

### Documentation
- From three cold-start rebuilds of papers (M24): the guide "Your own decision layers", the page "What
  policies and plugins can read", same-day delivery, how long a wait lasts, which events reach a custom
  constraint, forks of replayed days, a worked request sampler, reading benchmark files. Corrected: a
  child's `objective` replaces the parent's (the guide said it merges). Example 03 no longer counts the
  depot in the degree of dynamism.

### Fixed
- `fg.make_vec` crashed when an episode ended. The next episode now starts in the same step, so every row of
  `obs["action_mask"]` has a valid action.
- `fleetgym eval` refused a model that was trained on other instances of the same problem, as in the README.
- `ScenarioEval` skipped evaluations with several training environments.
- `policy_settings("maskable_dqn", "gat")` returned a flat network without a word, and `policy_settings` and `fleetgym
  train` refused encoders registered by users.
- The graph networks did not see the other vehicles, the kind of epoch, the context sources or the decision layers.
  Saved models with a graph network must be trained again.
- With several actions per node (example 25), the graph policy scored all but the first without looking at the node.
- With `capacity_failure: {serve: what_fits, remainder: open}` a vehicle may visit any open customer while it has
  free capacity. Customers whose known remainder did not fit were masked. Changes episodes of such specs, among them
  the preset `dastpak2022-vcsd`.
- The guide's "overtime paid double" charged three times the normal cost: the weight is 1, not 2.
- The information state (`env.simulator.info`, what policies and plugins read) showed the windows, demands,
  service times, distances and travel times of requests that had not arrived. They are NaN until they do. The
  default observation and the built-in rules never used them: recorded episodes are unchanged.
- `fleet.multi_trip: false` holds with requests of the day and agent routing (it was ignored).
- Requests that arrive at the same moment are all known before a vehicle decides.
- `NearestNeighbor`, `CheapestInsertion` and `PyVRPReoptimization` work when the agent decides requests
  and routes.

### Changed
- `NearestNeighbor`, `CheapestInsertion` and `PyVRPReoptimization` play routing decisions of your own. Subclasses that changed
  `act` should change `choose`.
- `SB3Policy` builds the observation its model was trained on, whatever the environment shows.
- The observation is no longer part of the spec (ADR 0045): `decisions.observation` is removed, use
  `fg.make(spec, observation=...)`. Neither is the way agents share the reward: `agents.reward` and `agents.reward_mix`
  are removed, use `fg.make_multi(spec, reward=...)` with `"global"`, `"individual"` or the weight of the global reward.
  Every spec hash changes; episodes do not.
- 20 to 50% more steps per second (M25): the spec's hash is computed once per episode, the fixed part of the
  observation is kept, and spec parameters are read directly. Episodes are unchanged. Measurements and a comparison
  with RL4CO and MAEnvs4VRP: `benchmarks/`.
- Example 09 (VRP-VCSD) draws its instances by the rules of the authors' generator (github.com/moda707/vrp-sdo): the
  real zones of the paper's Figure 4, whole-number locations, at most 1.2 times the average number of customers.

### Added
- Your instances from a template (ADR 0046): `fleetgym template <spec>` writes a generator class with the methods your problem
  needs, and `check_instances` (or `fleetgym validate <spec> --instances`) lists what is missing or wrong.
- `instances=` in every environment: your generator (a new instance every episode), a list, an instance set or its folder.
- `train_reward=` for training: a factor or a function `f(reward, info)`. Evaluations report the real cost.
- `ScenarioEval` keeps the best network (`restore_best`), saves checkpoints and takes validation instances.
- `compare_policies`: several policies on the same days in one table. `evaluate` takes test instances and plain functions.
- `MaskableDQN(double_q=True, n_steps=3)`.
- Guides "Start your RL project" and "Your own RL algorithm", examples 27 and 28.
- State representations of your own (ADR 0045): the guide "Your own state representation" and example 26, with an
  observation that adds a column and a simplified attention network after Dastpak, Errico and Jabali as encoder.
- `fg.make(spec, observation=...)`: a built-in observation, a hand-made vector (`fg.vector_observation`) or a class.
- The observation `scaled_graph`: the state in units for neural networks, the same for customers and vehicles.
- Graph networks for DQN: `MaskableGraphDQNPolicy`, and `policy_settings("maskable_dqn", "gat")`.
- `scripts/train_vrpsd.py` trains DQN on the instances of arXiv 2607.16875 with different state representations.
- Routing decisions of your own (ADR 0044): `routing: {decide: <name>}` and `fg.NextNode` as the base class, in place of
  `next_node`. Example 25: to a customer directly or through the depot.
- Waiting for remainders without requests of the day: `routing: {wait: 1, wait_at: depot}`, the cost component
  `idle`, and `fleet.end_route: while_others_work`. `scripts/replicate_vrpsd.py` compares three policies with Table 3
  of Dastpak, Errico and Jabali (arXiv 2607.16875).
- Decision layers (ADR 0043): a decision of your own tied to the routing, by the agent or a rule, before a
  vehicle's next move. Example 23: loading parcels at the depot.
- `MaskableDQN.state_value`, and example 24: a trained routing policy as the cost oracle of a search outside
  FleetGym (outsourcing with an iterated local search).
- `decisions.routing.wait`: a wait of a fixed length; `Constraint.allow_wait` for limits on waiting.
- `--plugins FILE` for every command; `info.release_times`; the core instance fields `wait` and
  `outsourcing_costs`.
- Partially dynamic VRPTW of Bent and Van Hentenryck (M23): preset `bent2004-dvrptw` and example 20;
  `scripts/replicate_bent2004.py` compares its greedy algorithm with the paper's tables.
- VRP with weather-dependent demands and travel costs of Iklassov et al. (M23): preset
  `iklassov2023-svrp` and example 21.
- Dynamic VRP with planned routes of Joe and Lau (M23, structure only): preset `joelau2020-dvrpsc`
  and example 22, with whole routes as actions.
- Core instance field `initial_customers`: only the first customers are known at the start, the
  others are places where requests may come from.
- `affine_context` takes `terms: products` (products of the context values), `relative: true`
  (effects and noise as shares of the base) and one row of coefficients per node or arc.
- `arrivals: {process: per_customer}` (ADR 0041): each customer calls with its own probability in
  its own part of the day; forks condition on the customers who have been silent so far.
- `decisions.routing.departure: wait_first` (ADR 0041): planned vehicles leave just in time for
  their next service instead of at once.
- The EURO Meets NeurIPS 2022 dynamic VRPTW (M23): preset `kool2023-euro-dvrptw`, example 19 and
  the collection `euro-neurips/2022` (250 instances, downloaded). Recorded runs of the official
  environment replay exactly (must-go orders and costs).
- `request_class: {sample: rows, fields: independent}` draws each field from another customer;
  `infeasible: keep | redraw | drop` replaces `filter`; custom samplers can drop requests.
- The support matrix (M22d): `fleetgym.testing.combinations` composes features pairwise; the
  tests run every supported pair with validated, non-anticipative episodes, and
  `scripts/build_support_matrix.py` writes `reference/support-matrix`.
- Per-arc travel-time distributions (M22c, ADR 0040): `travel_time` accepts any scalar
  distribution, with arc-field parameters; masks and plans use each arc's mean (the user's
  option (a)); forks redraw arcs in progress given the elapsed time.
- Uncertain values with requests of the day (M22b, ADR 0039): random demands and service times
  combine with dynamic requests when the agent routes; a request's drawn demand is the expected
  one; forks redraw future requests and every unrevealed value given them.
- Time-window failures and late returns (M22a, ADR 0038): `recourse.time_window_failure` with
  `skip`, `serve_late`, `outsource` or `agent_decides`; a late return after a hard limit is
  charged as `overtime`. Random service or travel times now combine with hard windows, duration
  limits and shifts, and capacity recourse with time limits.
- Service breaks (M21, ADR 0037): the core global field `service_breaks` (a list of
  `[start, end)` intervals; schemas gain the `intervals` field type) and
  `time_windows: {breaks: from_instance}`: no service starts in a break; vehicles wait through it.
- Context sources and correlated uncertainty (M20a, ADR 0031): sources of your own with
  `scope: global` (a vector of `size` values, revealed at the start, in `obs["context"]`), used by
  other sources through `{source: <name>}` parameters or the `affine_context` distribution
  (`base + coef . context + noise`, `lower`); dependency-ordered sampling with cycle errors; forks
  keep the context.
- Instance generators (M19c, ADR 0034): `fleetgym.data.DeterministicGenerator`,
  `StochasticGenerator`, `DynamicGenerator` (combinable) and `InstanceGenerator`, with one hook
  per part of an instance, one random stream per instance and hook, schema validation and a
  manifest that records the generator, its parameters and the seed. Guide *Generate instances*.
  Examples 01, 02, 03, 05, 15, 16 and 17 use them (Taş and Errico instances unchanged).
- Initial plans in instances (M19b): the core node fields `plan_vehicle` and `plan_order` start
  each vehicle on its plan in planned settings (checked; `InstanceError` if infeasible), logged
  as `plan` rows that the validator checks against the instance.
- The request population (M19a, ADR 0030): requests at instance nodes
  (`request_class.location: {dist: nodes, weights: ...}`), whole customer records
  (`request_class: {sample: rows, infeasible: redraw, time_window: from_row | {width: ...}}`), batch
  arrivals (`arrivals: {process: batch, per_period, period}`), replayed days (`arrivals: {process:
  replay}` with the instance's `distributions.requests` table), dynamic requests on matrix
  networks, instance node fields for requests at nodes, and custom request samplers
  (`fg.register_request_sampler`, `fg.RequestSampler`).
- Documentation for writing specs (M18f): a generated spec reference (`reference/spec`: every key,
  allowed value, default and meaning, and every registered plugin with its parameters; a test
  fails if it is stale or a key is undocumented), the guide *Write the YAML for your problem*,
  *Papers as specs* (generated from the presets), a glossary from paper terms to keys, and
  `fleetgym explain <spec>` (the spec as a decision problem in plain words). Every YAML block in
  the docs is loaded by a test.
- `fleetgym validate` builds the environment when an instance is at hand (`--instance FILE`, or the
  spec's `instance_source`), so checks that need the simulator (an `unserved` weight for a fixed
  fleet, the instance's fields) run there too (`--spec-only` skips it). Found by the M18f pilot,
  in which an agent wrote two specs from the documentation alone.
- Periodic dispatch (M18e): `routing: {action: dispatch, builder: {rule: ...}}` with
  `epochs: periodic` and `commitment: route`; a `MultiBinary` action with paired masks (must-go
  requests forced), new committed routes per dispatch, route commitment checked by the
  validator, `step_plan` for dispatch epochs. `fleetgym.testing.strategies.random_valid_action`
  samples either kind of action.
- Route-based decisions (M18d): `routing: {action: plan_choice, candidates: K, generator: ...}`;
  plan generators (`fg.register_plan_generator`, built-in `cheapest_insertions`) propose up to K
  plans with the request, action 0 keeps the plans and rejects it; the observation carries the
  candidates. Forks propose candidates again from their redrawn future
  (`Simulator.refresh_epoch`), and recompute their mask.
- Plans as actions (ADR 0029, M18c): `env.step_plan(SetPlan(routes))` at request epochs of
  planned routing replaces every tentative plan and accepts the request if the plan has it;
  `InformationState.plan(v)` and `committed(v)`; policies may return a `SetPlan`
  (`baselines.protocol.step_action`); `commitment: vehicle` for planned routing; `plan` rows in the
  event log, replayed by the validator.
- The agent decides on requests and routes (M18b): `requests: {decide: accept_reject | assign}`
  with `routing: {by: agent, action: next_node}` (Bent and Van Hentenryck's flexible and
  commitment settings). Request epochs come before any vehicle moves; with `assign`
  (`commitment: vehicle`) only the assigned vehicle may serve a request, which the validator
  checks.
- Decisions as a composition (ADR 0028, M18a): `decisions.requests` (`decide`, `by`, `when`),
  `decisions.routing` (`by: agent | {rule: ...}`, `action`) and `decisions.commitment`; the
  `interface:` form stays as a shorthand with the same hash. Request rules
  (`fg.register_request_rule`, `RequestRule`) decide on requests while the agent routes; rule
  parameters come from the spec. Observations carry `epoch_kind` (one-hot: routing, request,
  recourse).
- `tests/regression`: event logs of every family and the planned interfaces at fixed seeds must
  stay as recorded before the decision composition.
- Extension points (ADR 0032, M17): `fg.register_arrival_process` (`ArrivalProcess`),
  `fg.register_routing_rule` (`RoutingRule`), `fg.register_observation` (`ObservationBuilder`,
  chosen by the new `decisions.observation: {builder: padded_graph}`) and
  `fg.register_cost_component` (`CostComponent`, with an optional `validator=` function). The
  built-ins (`poisson`, `nhpp`, `cheapest_insertion`, `padded_graph`) go through the same
  registries. Custom cost components without a validator function are listed in
  `ValidationReport.unvalidated` and in report cards (`unvalidated_costs`).
- `check_non_anticipativity` also compares the routing rule's insertion of the request being
  decided between an episode and its forks.
- Design for the publication milestones M16 to M27: proposal 0004 and ADRs 0028 to 0034.
- Example `09_vrp_vcsd`: two new sections, writing your own policies (largest demand, demand per
  unit of distance) and training MaskablePPO on a fixed-size state padded with zeros up to a
  maximum number of customers, with vehicles deciding one at a time. The example now needs
  `fleetgym[sb3]` for its last section.
- `fleetgym.agents.LearningCurves` (callback) and `validation_episode`: training logs and periodic
  validation, with the algorithm's own critic loss on validation episodes (ADR 0027);
  `fleetgym.viz.plot_learning_curves`.
- Example `06_train_agent` trains MaskablePPO and MaskableDQN with progress bars and learning
  curves; example `09_vrp_vcsd` trains both on its fixed-size state, with a validation set.

### Changed
- `uncertainty.<source>.correlated_with` is removed; it raises an error pointing to context
  sources. Spec hashes of stochastic families changed (ADR 0033).
- One form for `decisions` (ADR 0036): every decision has `decide` (what), `by` (the agent or a
  rule) and `when`. Removed: the `interface:` shorthand, `routing: <rule>`, `request_epochs`, the
  global `epochs` and `period` (now `routing.when`, `routing.period`) and `routing.action` (now
  `routing.decide`; a rule decides `insertion`); old keys raise an error naming the new ones. The
  epoch kind `request` is now `requests`. A child that changes `decide` replaces the parent's
  decision. Registered hashes changed (ADR 0033); event logs are unchanged.
- The documentation site uses the Read the Docs theme (`sphinx-rtd-theme`, in place of
  `pydata-sphinx-theme`; ADR 0035).
- The epoch kind `vehicle_idle` is now `routing` (`Epoch.kind`, `info["epoch_kind"]`). Spec dumps
  use the full `decisions` form; every registered hash changed again (ADR 0033).
- Every spec now dumps `decisions.observation`, so every registered hash changed; environment IDs
  are not bumped before the paper's release (ADR 0033). Observations and event logs are unchanged.
- Observation builders read the information state only (`build(info, epoch, action_mask)`
  instead of `build(sim, ...)`); simulators return their costs through `Simulator.take_costs`.
- The `sb3` extra adds `tqdm` and `rich`, for SB3's progress bar (`learn(..., progress_bar=True)`).

### Fixed
- `read_instance` reads VRPLIB files named `.txt` (the EURO-NeurIPS 2022 instances).
- A batch of requests at the cutoff arrives (it was lost).
- Instance files with `service_breaks` could be written but not read back.
- Forks kept the true cancellation time of requests released exactly at the start of the day.
- The instance's initial plans could reach requests of the day released at the start; plans with
  `initial_requests: none` are now an error.
- Instances with a global list field (`service_breaks`) could not be used with requests of the
  day: the field was taken for a node field.
- The guide *Write the YAML for your problem* has worked examples for every step (47; 15 for
  `decisions`, one per setting), and each one is now built on test instances, played and
  validated by the tests. Its earlier examples were fragments: some could not be built (a fixed
  fleet without `unserved`, time windows on `CVRP-v1`), and it offered `fixed_cost`, which is not
  built in this version (now documented as such).
- `fleetgym.testing.check_env` and `check_non_anticipativity` needed `hypothesis` (the `dev`
  extra), which also broke the Read the Docs build: random valid play moved to
  `fleetgym.testing.random_play`.
- The recourse concept page used `end_early`, a key removed in v0.1 (now `fleet.end_route`).
- Planned routing counted a customer's demand twice in a serving vehicle's load once its service
  had started, so accept masks and insertions were too conservative during service. Event logs
  of `accept_reject` settings change (digests refreshed); the Ulmer et al. myopic numbers do not.
- `invalid_action="repair"` with dynamic `next_node`: an invalid action no longer looks up the
  distance to the wait action as if it were a node (`IndexError`).
- The error for a masked depot action at the depot now gives the actual rule (end of day only when
  nothing is reachable, last vehicle working with dynamic requests, or retiring from an unlimited
  fleet) instead of always citing an unlimited fleet (new `Simulator.why_cannot_end`).

## [0.1.0] - 2026-11-21


### Added
- M14 (ADR 0026, proposal 0003): the EV shortest path with charging-station occupancy of Dastpak,
  Errico, Jabali and Malucelli: family `EVSPP-v1` (`ev.shortest_path`), `EVShortestPathEnv`
  (`fleetgym.make_ev`; `fleetgym.make_any` picks either environment), its simulator with M/M/1/kappa station queues replayed from
  scenarios, real-time occupancy indicators and diversion while driving, interface `ev_route`,
  cost components `drive`, `wait`, `charge`, instance schema `fleetgym/evspp/1`, an independent
  validator, baselines `EVGreedy` and `EVSteadyState`, preset `dastpak2023-evsppoi` (486 points)
  and example `18_evspp_dastpak`. The JSON instance reader keeps string node fields of a schema.
- M15 (ADR 0025, proposal 0002): stochastic travel times (`uncertainty.travel_time`, distribution
  `gamma_per_distance`, revealed on arrival, one draw per arc and episode); soft windows with
  service on arrival (`time_windows.early: serve`, cost component `earliness`); hard customer
  windows with stochastic service times (a customer that cannot be served in time ends unserved);
  `time_windows.depot: ignore`; distribution `discrete_triangular`; presets `tas2012-vrpsttw` and
  `errico2018-vrptwst` with examples `16_vrptw_tas` and `17_vrptw_errico`.
- The DVRP paper example (`15_dvrp_ulmer`, preset `ulmer2016-vrpssr`, ADR 0024): Ulmer, Goodson,
  Mattfeld and Hennig's single vehicle with stochastic service requests, 18 settings. New model
  features: `normal_mixture` request locations, `network.time_rounding: ceil`,
  `dynamics.initial_requests: mandatory` with `dynamics.initial_infeasible: error | serve_all`,
  `decisions.request_epochs: on_vehicle_arrival`, event kind `initial_overtime`.
- M13b steps c-d (ADR 0023): model families `CVRP-v1`, `VRPTW-v1`, `SVRP-v1`, `DVRP-v1`; paper
  presets (`fleetgym/presets/`, `fg.load_preset`, `fg.make_preset`, `fg.preset_names`):
  `solomon1987-vrptw`, `florio2023-vrpsd`, `kool2019-cvrp`, `dastpak2022-vcsd`,
  `dastpak2022-goodson`, `vera2019-hetfleet`; dynamic-request numbers from instances; distance
  rounding from the instance (`network.rounding: from_instance`); `--instances` for `fleetgym
  train/eval/render`; every example writes its own instances (the paper examples in `instances.py`);
  the concept page *Models, instances and presets*.
- M13b steps a-b (ADR 0023): instance schemas (`fleetgym/core/1`, user schemas in YAML via
  `load_schema`/`register_schema`); the FleetGym JSON instance format (`write_instance`,
  `read_instance`) with CVRPLIB and Solomon conversion; instance sets (folder plus checksummed
  manifest; `files` sources accept them); distributions given by instances; vehicle types, the
  working day and the reload time from instances; `fleet.multi_trip`, `fleet.reload_time`,
  `fleet.end_route`; recourse grammar `{serve, remainder}`; constraint modes
  (`route_duration`/`time_windows` `mode: hard|soft`, `overtime` cost component).
- M12 (ADR 0021): `VRP-VCSD-v0` and `VRPSD-Goodson-v0`, the problem settings of Dastpak, Errico and
  Jabali (arXiv 2109.10200); recourse rule `split` (serve what fits, the rest stays open for any
  vehicle, restock whenever the vehicle chooses), which works with route-duration and shift limits;
  revenue component `served_demand` (negative weight); distributions `discrete_uniform` and
  `scaled_categorical`; generator `zones`; instance source `collection`; examples
  `09_vrp_vcsd` and `10_vrpsd_goodson`.
- M13 (ADR 0022): paper-based examples `11_cvrp_kool`, `12_vrptw_solomon`, `13_vrpsd_florio` and
  `14_ma_cvrp_vera`; `05_custom_variant` is now a complete step-by-step guide;
  `fleetgym.register_generator` (to be removed with the spec/instance separation).

### Changed
- `split` recourse only leaves the remainder open; reloading trips and the end rule moved to
  `fleet.multi_trip` and `fleet.end_route`. `time_windows.soft` became `mode` (old form accepted).
  Instance fields must be declared by the instance's schema; file headers moved to `meta`. All spec
  hashes changed (new fleet defaults); the families move to `-v1` with the migration (step d).
- Examples: one folder per example, each with its script and a notebook generated from it
  (`scripts/build_example_notebooks.py`); the tests run both and check their cells are in sync
  (outputs of a local run are ignored).
- Scope (user, 2026-11-20): the EV shortest path with charging-station occupancy (EVSPP-OI) is in
  scope as M14.

### Removed
- The `-v0` configs (`CVRP-v0`, `VRPTW-v0`, `VRPSD-v0`, `DVRP-StochReq-v0`, `MA-CVRP-v0`,
  `MA-DVRP-v0`, `VRP-VCSD-v0`, `VRPSD-Goodson-v0`); planned configs are now `EVRP-NL-v1` and
  `VRPSD-Outsource-v1`. Instance generators (`uniform`, `clustered`, `zones`), the `generator`
  instance source and `register_generator`: FleetGym ships no instances (ADR 0023).

### Fixed
- Literal parameters of a request-location distribution given by the instance (for example
  `uniform` with numbers) were not found.

## [0.1.0a1] - 2026-11-20

First public pre-release: milestones M0 to M10b (v0.1 as built; Gate 2 review pending). Takes the
`fleetgym` name on PyPI.

### Changed
- VRP-SDO (`VRPSD-Outsource-v0`) is deferred after v0.1 by the user: its decision is a selection on

### Added
- M10b documentation (ADR 0020): Sphinx site (`docs/site`, extra `docs`, Read the Docs config) with
  concepts, an environment catalog, guides (notably *Build your own VRP variant*) and API reference;
  `examples/` with eight runnable examples, all run by the tests; `fleetgym.register_constraint`.

### Added
- M10 visualization (ADR 0019): map and vehicle Gantt views from the event log (`fleetgym.viz`),
  `rgb_array` and `human` render modes (with the `viz` extra), and `fleetgym render`.

### Fixed
- CI default test jobs measure coverage of the core only; they failed the coverage gate after M9
  because modules that need extras were counted as uncovered.

### Added
- M9 training stack (ADR 0018): `fleetgym.nn` (graph batch adapter, `Encoder`/`Decoder` base classes,
  registry, `MLPEncoder`, dense `GATEncoder`, `AttentionModelEncoder`, `PointerDecoder`,
  `MaskableGraphPolicy`), `fleetgym.testing.check_module`, `fleetgym.agents` (`MaskableDQN`,
  `make_sb3_vec`, `sb3_defaults`, `SB3Policy`, `ScenarioEval`, `CostComponentLogger`), and the
  `fleetgym train` and `fleetgym eval` commands. CI type-checks and tests the optional extras.

### Added
- M8 baselines and evaluation (ADR 0017): `Policy` protocol and `run_episode`; random, nearest
  neighbor, cheapest insertion, a priori route, rollout over forks, PyVRP re-optimization (extra
  `solvers`), perfect-information benchmark (exact bound or heuristic); `fleetgym.eval` with fixed
  scenario seeds, validated evaluation, CI, CVaR, paired tests and JSON report cards;
  `check_policy_non_anticipative`; `FleetGymEnv.epoch`.

### Added
- M7 multi-agent (ADR 0016): `FleetGymAECEnv` and `FleetGymParallelEnv` (one agent per vehicle),
  conflict rules (priority, distance, lottery, reject), global, individual and mixed rewards,
  `state()` for a centralized critic, per-vehicle cost attribution, `Simulator.apply_many` and
  `ready_epochs`, `fleetgym.make_multi`, `REGISTRY.ids(agents=...)`; configs `MA-CVRP-v0` and
  `MA-DVRP-v0`.

### Added
- M6b dynamic requests with `next_node` (ADR 0015): requests accepted automatically as they arrive;
  a wait action (`Discrete(max_nodes + 1)`) that resumes at the next event or at the vehicle's
  wake-up time; mid-day depot reloads; terminating a route at the depot while another vehicle works.

### Added
- M6 dynamic requests:
  - arrival processes (`poisson`, `nhpp` by thinning), request classes (KDE or uniform locations,
    demand, time-window width, service time), cutoff, cancellations, overflow handling, and
    `initial_requests`; degree of dynamism and effective degree of dynamism;
  - planned routing: `PlannedRoutingSimulator`, `routing: cheapest_insertion`, the `accept_reject`
    and `assign` interfaces, outsourcing of requests, drive-first vehicles that wait and head home in
    time;
  - scenarios with request sources (`episode_instance`), forks that redraw the future of the day;
  - validator support for releases, decisions, cancellations, overflow and assignments;
  - `DVRP-StochReq-v0` is experimental; ADR 0014.
- The documentation site and an `examples/` folder are planned as milestone M10b.

### Changed
- Node features grow to 10 (under-decision flag); unreleased requests are hidden. `Epoch.vehicle`
  can be `None`; interfaces get `max_vehicles` and explain invalid actions.
- `fleetgym.make` accepts a spec as a dict. Scenario ids hash raw float64 bytes.

### Added
- M5 uncertainty and recourse:
  - samplers for every spec distribution (`fleetgym.uncertainty.distributions`) with mean, quantile
    and finite support; `register_distribution` for custom ones;
  - `Scenario` (per-source realized values, Parquet I/O, content id), sampling from per-source
    streams, replay through `reset(options={"scenario": ...})`, mismatch errors;
  - revelation of demand and service times (`a_priori`, `on_request`, `on_departure`,
    `on_arrival`, `on_completion`) with forecasts for unrevealed values;
  - recourse rules `return_to_depot`, `outsource` and `agent_decides` (recourse epochs), custom
    rules via `register_recourse`; restock trips; outsourcing costs;
  - `FleetGymEnv.fork(seed)` (non-anticipative copy) and `env.scenario`;
  - `VRPSD-v0` (experimental); `AprioriRoute` policy; `fleetgym.testing.exact` (scenario
    enumeration, exact expected cost); `fleetgym.testing.non_anticipativity`;
  - validator support for scenarios, partial service, restocks, outsourcing and rule behavior;
  - `Registry.unregister`.
- ADRs 0012 (uncertainty, scenarios, non-anticipativity) and 0013 (recourse semantics).

### Changed
- Observations: node features grow from 8 to 9 (demand-known flag). `info` gains `epoch_kind`.
- Event log schema version 2: `reveal`, `failure`, `restock` and `outsource` rows.
- `presence` is a reserved uncertainty source; the `split` recourse rule is reserved.
- Recourse rules have parameters; `VRPSD-Outsource-v0` (planned) states its provisional outsourcing
  cost, which changes its hash.
- The validator requires a `service_start` before a `service_end`.

## [0.1.0.dev0] - 2026-11-20

First pre-release (milestones M0 to M4, Gate 1 approved). Takes the `fleetgym` name on PyPI.

### Added
- Solomon replication: checksummed SINTEF TOP manifest for the 56 instances with 100 customers
  (`solomon/100`), archive-member downloads, `fleetgym replicate VRPTW-v0`, Gate 1 fidelity tests;
  ADR 0011. Collections carry a cost `tolerance`.
- Configs are validated against the shipped JSON Schema in tests (`jsonschema` in `[dev]`).
- Project metadata for `github.com/moda707/fleetgym`: project URLs, README, `CONTRIBUTING.md`,
  issue and pull-request templates, Dependabot for GitHub Actions, and a PyPI release workflow
  using trusted publishing.

### Changed
- `CVRP-v0` and `VRPTW-v0` are `stable` (both pass the replication suite). Hashes unchanged.
- Gate 1 approved.

### Added (M4)
- M4 validator and Gate 1: independent `fleetgym.testing.validator`; `fleetgym.testing.check_env`;
  replication (`replay_solution`, `fleetgym replicate`); checksummed CVRPLIB downloads
  (`fleetgym.data.download`, manifest for all 100 X instances); Gate 1 suite (mask exactness against an
  independent oracle, 10,000 validated rollouts, brute-force golden optima, CVRPLIB X fidelity).

### Changed
- Lexicographic weights moved to `ObjectiveSpec.scalar_weights()` (spec layer).
- `EventLog.copy()` now copies rows, so copies share no mutable state.
- M3 simulator core: discrete-event engine (sequential and on-event epochs), pure-data state with exact
  snapshots, primitive decisions, capacity / time-window (hard, soft, waiting rules) / route-duration
  constraints with depot look-ahead, fleet sizing, invariant monitor; `InformationState` view;
  `next_node` interface with repair; padded observations; reward model with lexicographic
  scalarization; `FleetGymEnv` with three invalid-action modes, seeding, `get_state`/`set_state`/
  `clone`, `ansi` rendering; `fleetgym.make`, `make_vec`, Gymnasium registration (`fleetgym/<ID>`);
  event log with Parquet I/O; per-source random streams; Hypothesis strategies in `fleetgym.testing`.
- ADR 0009 (simulator semantics, rewards, environment conventions).
- M2 network and instances: immutable `Instance` with content hash; VRPLIB/CVRPLIB and Solomon readers
  (through `vrplib`); `Solution` reader; `uniform` and `clustered` generators with reachable time
  windows; `EuclideanNetwork` (`none`, `nearest_int` = `floor(d + 0.5)`) and `MatrixNetwork`;
  `bind(spec, instance)` resolving `from_instance` with documented default keys and compatibility
  checks; `instance_from_source`. `CVRP-v0` and `VRPTW-v0` gained default generator sources.
- ADR 0008 (instances, networks and binding).
- M1 spec and configs: frozen pydantic `ProblemSpec` with a stable content hash (`fg1:` + SHA-256,
  `meta` excluded); flat YAML forms for distributions, uncertain parameters, networks, arrival
  processes, recourse rules and objectives; `from_instance` references; reserved features and
  `meta.status` (stable, experimental, planned).
- Config loader: `extends` by ID or path, merge rules (deep maps, by-name constraints, `null` deletes,
  discriminator change replaces, `objective` replaced, `meta`/`id` not inherited), dotted overrides,
  duplicate-key detection, YAML 1.2 floats, one error report naming file and key path per problem.
- Config registry scanning `fleetgym/configs` and `fleetgym.configs` entry points; plugin registries
  with `fleetgym.plugins` entry points.
- Configs: `CVRP-v0`, `VRPTW-v0` (experimental); `DVRP-StochReq-v0`, `VRPSD-Outsource-v0`,
  `EVRP-NL-v0` (planned).
- JSON Schema export (`fleetgym schema`), shipped next to the configs for editor support.
- CLI: `fleetgym list`, `show`, `validate`, `schema`.
- ADRs 0006 (loading and merge rules) and 0007 (spec schema decisions).
- M0 scaffolding: `fleetgym` package skeleton (src layout, layers L0 to L7 with module docstrings),
  `pyproject.toml` (hatchling, extras `sb3`, `gnn`, `solvers`, `viz`, `all`, `dev`), `uv.lock`,
  pre-commit hooks, GitHub Actions CI (lint, type check, tests on Linux, macOS and Windows with
  Python 3.12 to 3.14, weekly slow suite), MIT license, `CITATION.cff`.
- `fleetgym.errors` exception hierarchy; `ConfigError` messages name the file and key path.
- `fleetgym --version` command.
- Static import-layer test enforcing architecture rules 1 and 11 (ADR 0004).
- Design, implementation plan and ADRs 0001 to 0005.
