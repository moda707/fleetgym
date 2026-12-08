# FleetGym

**A playground for reinforcement learning on stochastic and dynamic vehicle routing problems.**

Everyone who applies RL to vehicle routing writes the same things first: a simulator, the valid actions, the state, the
training loop, heuristics to compare with. FleetGym does that part. You describe the problem in a short YAML file, write
your instances from a template that FleetGym checks, and work on your idea: the actions, the state, the network, the reward
or the algorithm.

**New here? {doc}`guides/start-your-rl-project`** goes from a problem to a table of results in five steps.
{doc}`guides/write-your-yaml` helps you with the YAML file question by question, the {doc}`reference/spec` lists every key,
and {doc}`guides/papers` shows published models written as specs.

- **Problems as data**: CVRP, VRPTW, stochastic demands with recourse, requests arriving during
  the day, multi-agent fleets, and your own variants, from YAML models that extend each other and
  instances that follow extensible schemas.
- **Published settings as presets**: Solomon, CVRPLIB, Kool et al., Florio et al., Dastpak et al.,
  Vera and Abad, Ulmer et al., Taş et al., Errico et al., Dastpak et al. (EV shortest path), each
  with the paper's grid.
- **One simulator for everything**: a discrete-event engine with exact snapshots, an event log of
  everything that happened, and action masks that only use what is known.
- **Trustworthy results**: an independent validator re-checks every episode; benchmark solutions
  (CVRPLIB X, Solomon) replay exactly; expected costs match independent dynamic programs; every
  random value is pre-sampled into a scenario that can be replayed.
- **Easy to extend**: new distributions, constraints, recourse rules, encoders and decoders plug in
  by name ({doc}`guides/build-your-own-variant`), and so do decisions of your own that go with the
  routing ({doc}`guides/decision-layers`).
- **Batteries included**: OR baselines (nearest neighbor, insertion, rollout, PyVRP re-optimization,
  a perfect-information benchmark), an evaluation harness with confidence intervals and paired
  tests, SB3 training with graph policies, and figures of every episode.

```{toctree}
:maxdepth: 2
:caption: Getting started

getting-started/installation
getting-started/quickstart
```

```{toctree}
:maxdepth: 2
:caption: Concepts

concepts/problem-specs
concepts/instances
concepts/simulation
concepts/uncertainty
concepts/recourse
concepts/dynamic-requests
concepts/multi-agent
concepts/ev-shortest-path
concepts/validation
environments
```

```{toctree}
:maxdepth: 2
:caption: Guides

guides/start-your-rl-project
guides/write-your-yaml
guides/generate-instances
guides/papers
guides/build-your-own-variant
guides/custom-routing
guides/decision-layers
guides/stochastic-and-dynamic
guides/baselines-and-evaluation
guides/training
guides/state-representation
guides/own-algorithm
guides/policy-as-oracle
guides/visualization
```

```{toctree}
:maxdepth: 1
:caption: Reference

reference/spec
reference/support-matrix
reference/state
reference/glossary
reference/api
reference/cli
reference/design-decisions
changelog
```
