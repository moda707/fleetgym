"""FleetGym: Gymnasium and PettingZoo environments for vehicle routing.

FleetGym models stochastic and dynamic vehicle routing problems as sequential decision
problems. Every environment is defined by one YAML config, and every source of randomness
is pre-sampled into a scenario so that policies can be compared on common random numbers.

Examples
--------
>>> import fleetgym as fg
>>> from fleetgym.data import read_instance
>>> env = fg.make("CVRP-v1", instance=read_instance("my_instance.json"))  # doctest: +SKIP
>>> obs, info = env.reset(seed=0)  # doctest: +SKIP

FleetGym ships no instances: models declare the problem, instances (in the FleetGym format, or
benchmark files) carry the numbers. Paper presets reproduce published settings:
``fg.make_preset("solomon1987-vrptw", instance="r101")``.
"""

from fleetgym._version import __version__
from fleetgym.constraints.base import Constraint, register_constraint
from fleetgym.envs import (
    EVShortestPathEnv,
    FleetGymAECEnv,
    FleetGymEnv,
    FleetGymParallelEnv,
    make,
    make_any,
    make_ev,
    make_multi,
    make_preset,
    make_vec,
)
from fleetgym.envs.rewards import Potential
from fleetgym.interfaces.next_node import NextNode, register_routing_decision
from fleetgym.interfaces.observations import (
    ObservationBuilder,
    ScaledGraphObservation,
    register_observation,
    vector_observation,
)
from fleetgym.sim.costs import CostComponent, register_cost_component
from fleetgym.sim.layers import (
    DecisionLayer,
    LayerRule,
    register_decision_layer,
    register_layer_rule,
)
from fleetgym.sim.plan_generators import PlanGenerator, register_plan_generator
from fleetgym.sim.recourse import RecourseRule, register_recourse
from fleetgym.sim.request_rules import RequestRule, register_request_rule
from fleetgym.sim.routing_rules import RoutingRule, register_routing_rule
from fleetgym.spec import REGISTRY, ProblemSpec, load_spec
from fleetgym.spec.models import LayerParams
from fleetgym.spec.presets import Preset, load_preset, preset_names
from fleetgym.uncertainty.arrivals import ArrivalProcess, register_arrival_process
from fleetgym.uncertainty.distributions import Distribution, register_distribution
from fleetgym.uncertainty.request_samplers import RequestSampler, register_request_sampler
from fleetgym.uncertainty.scenario import Scenario

__all__ = [
    "REGISTRY",
    "ArrivalProcess",
    "Constraint",
    "CostComponent",
    "DecisionLayer",
    "Distribution",
    "EVShortestPathEnv",
    "FleetGymAECEnv",
    "FleetGymEnv",
    "FleetGymParallelEnv",
    "LayerParams",
    "LayerRule",
    "NextNode",
    "ObservationBuilder",
    "PlanGenerator",
    "Potential",
    "Preset",
    "ProblemSpec",
    "RecourseRule",
    "RequestRule",
    "RequestSampler",
    "RoutingRule",
    "ScaledGraphObservation",
    "Scenario",
    "__version__",
    "load_preset",
    "load_spec",
    "make",
    "make_any",
    "make_ev",
    "make_multi",
    "make_preset",
    "make_vec",
    "preset_names",
    "register_arrival_process",
    "register_constraint",
    "register_cost_component",
    "register_decision_layer",
    "register_distribution",
    "register_layer_rule",
    "register_observation",
    "register_plan_generator",
    "register_recourse",
    "register_request_rule",
    "register_request_sampler",
    "register_routing_decision",
    "register_routing_rule",
    "vector_observation",
]
