# API reference

## Environments

```{eval-rst}
.. autofunction:: fleetgym.make
.. autofunction:: fleetgym.make_multi
.. autoclass:: fleetgym.FleetGymEnv
   :members: reset, step, action_masks, get_state, set_state, clone, fork, scenario, epoch, base_instance, render
.. autoclass:: fleetgym.FleetGymAECEnv
   :members: reset, step, observe, state
.. autoclass:: fleetgym.FleetGymParallelEnv
   :members: reset, step, state
```

## Specs

```{eval-rst}
.. autofunction:: fleetgym.load_spec
.. autoclass:: fleetgym.ProblemSpec
   :members: content_hash, to_yaml, reserved_features
```

## Extending

```{eval-rst}
.. autofunction:: fleetgym.register_distribution
.. autoclass:: fleetgym.Distribution
   :members: sample, mean, quantile, support
.. autofunction:: fleetgym.register_constraint
.. autoclass:: fleetgym.Constraint
   :members: init_state, mask, allow_wait, check, update, penalty
.. autofunction:: fleetgym.register_routing_decision
.. autoclass:: fleetgym.NextNode
   :members: size, stops
.. autofunction:: fleetgym.register_decision_layer
.. autoclass:: fleetgym.DecisionLayer
   :members: init_state, due, options, apply, restrict, allow_wait, observe
.. autoclass:: fleetgym.LayerParams
.. autofunction:: fleetgym.register_layer_rule
.. autoclass:: fleetgym.LayerRule
   :members: choose
.. autofunction:: fleetgym.register_request_sampler
.. autoclass:: fleetgym.RequestSampler
   :members: sample
.. autofunction:: fleetgym.register_recourse
.. autoclass:: fleetgym.RecourseRule
   :members: serve_first, on_failure, after_service, options
```

## Uncertainty and scenarios

```{eval-rst}
.. autoclass:: fleetgym.Scenario
   :members: write, read, check, id
.. automodule:: fleetgym.uncertainty.dynamism
   :members:
```

## Baselines and evaluation

```{eval-rst}
.. automodule:: fleetgym.baselines.protocol
   :members: Policy, run_episode, Episode
.. autoclass:: fleetgym.baselines.NearestNeighbor
.. autoclass:: fleetgym.baselines.CheapestInsertion
.. autoclass:: fleetgym.baselines.Rollout
.. autoclass:: fleetgym.baselines.PerfectInformation
.. automodule:: fleetgym.baselines.ev
   :members: EVGreedy, EVSteadyState
.. automodule:: fleetgym.eval
   :members: evaluate, compare_policies, PolicyTable, scenario_seeds, compare, report_card, mean_ci, cvar
.. automodule:: fleetgym.testing.instance_checker
   :members: check_instances, InstanceReport
.. automodule:: fleetgym.spec.needs
   :members: instance_needs, generator_template, Need
```

## EV shortest path

```{eval-rst}
.. autoclass:: fleetgym.envs.ev_env.EVShortestPathEnv
   :members: reset, step, action_masks, fork, clone, get_state, set_state
.. automodule:: fleetgym.uncertainty.queues
   :members: sample_stations, stationary_distribution, steady_state_wait
```

## Testing tools

```{eval-rst}
.. autofunction:: fleetgym.testing.validator.validate
.. autofunction:: fleetgym.testing.non_anticipativity.check_non_anticipativity
.. autofunction:: fleetgym.testing.non_anticipativity.check_policy_non_anticipative
```
