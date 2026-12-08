# Baselines and evaluation

## Policies

Baselines and trained agents implement one protocol: `reset(env)`, then `act(obs, info)`.

| Baseline | Idea |
| --- | --- |
| `RandomPolicy` | uniform over valid actions (sanity check) |
| `NearestNeighbor` | nearest valid customer; wait or return when none |
| `CheapestInsertion` | route the deciding vehicle by cheapest insertion |
| `AprioriRoute` | a fixed customer order, failures handled by recourse |
| `Rollout` | one-step lookahead on forks with a base policy |
| `PyVRPReoptimization` | re-solve the known problem with PyVRP at every epoch (`fleetgym[solvers]`) |
| `PerfectInformation` | knows the scenario: an exact lower bound on tiny instances, otherwise a labeled heuristic |

**What they leave out.** A baseline that ignores part of your objective is easy to beat, so say in your paper what it ignores:

| Baseline | Does not consider |
| --- | --- |
| `NearestNeighbor` | anything but the distance: not lateness, overtime or future demand |
| `CheapestInsertion` | lateness with soft windows; random values beyond their expected value |
| `PyVRPReoptimization` | lateness with soft windows, trips back to the depot to reload, recourse, future requests |

`Rollout` considers all costs, because it simulates. It improves any policy you give it, also a simple rule of your own:
`Rollout(lambda: my_policy, n_samples=4)`. It is much slower than the others.

`NearestNeighbor`, `CheapestInsertion` and `PyVRPReoptimization` also decide requests. When a rule
routes, they accept what can be inserted; when the agent routes, they accept every request, or assign it
to the vehicle with the fewest open ones. They do not decide your own layers: use a rule for the layer,
or write a policy ({doc}`../reference/state` has an example).

## Several policies in one table

```python
from fleetgym.eval import compare_policies

table = compare_policies("my.yaml", {"nearest": NearestNeighbor, "mine": my_policy}, seeds=[0, 1], instances=test_instances)
print(table)
```

Every policy plays each test instance once per seed. The gaps and p-values are paired, against the first policy. A policy may
be a plain function `rule(obs, info)` that returns an action. `table.rows()` gives the numbers.

## Evaluation protocol

Policies are compared on fixed test scenarios (`scenario_seeds(env_id, "test", n)`), every episode is
validated, and results carry confidence intervals, CVaR and paired tests.

```{literalinclude} ../../../examples/04_compare_policies/compare_policies.py
:language: python
```

From the command line:

```bash
fleetgym eval SVRP-v1 --instances data/svrp --baseline insertion --episodes 64 --reference nearest --out report.json
```

A report card records the spec hash, seeds, costs, summary statistics, package versions and platform;
anticipative results must say whether they are a bound or a heuristic.
