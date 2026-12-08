# Design

The rules FleetGym is built on. They explain why some things are where they are.

## The problem, not the method

A spec holds the problem: what is known, what is random and when it is revealed, the decisions and when they fall due, the
physical rules and the cost. How it is solved stays outside: the state representation, the network, the training reward, the
algorithm. A rule of a paper belongs in the spec if it would still hold with another solution method.

## Your numbers are yours

FleetGym ships no instances and chooses no numbers. A spec says what an instance must have, and instances come from your data
or your generator. Every spec and every instance has a hash that is stored with logs and results.

## Randomness

- The random values of a day are drawn before it starts, into a **scenario** that can be saved and replayed. They do not depend
  on the decisions, so all policies face the same days.
- Each source of randomness has its own stream, identified by its name. Changing one source leaves the others as they were.
- Observations, masks, rules and plugins read the **information state**, which holds revealed values only.
- `clone` copies an environment with its future. `fork(seed)` draws again what is not known yet; planners use forks.

## Simulation and cost

- The simulator goes from event to event and stops when a decision is due.
- The reward of a step is minus the cost since the previous decision. The rewards of an episode add up to minus its total cost.
- A mask allows an action if the vehicle can still respect every hard constraint and return to the depot, given what is known.

## Checks

- The **validator** recomputes every episode from its event log. It shares no code with the simulator.
- Errors are never hidden by a fallback. A message names the file and the key, or the method, to change.

## Layers

Modules import only from lower layers: data, spec, network and uncertainty, simulator and constraints, interfaces and
environments, baselines and agents, evaluation. A test enforces this.
