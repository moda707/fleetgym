# Use a trained policy as a cost oracle

FleetGym is about routing decisions. Some problems have another decision **before** the routing: which
customers to outsource, which district a vehicle serves, whether to take on a new customer. Those stay
outside FleetGym, but they all ask the same question: **what does it cost to route this set of
customers?** A routing policy trained with FleetGym can answer it.

```text
FleetGym:          train a routing policy on many sets of customers
                                  |
                                  v
outside FleetGym:  your search  <->  oracle: set of customers -> expected routing cost
```

The two parts are separate. The training does not know what the policy is used for, and the search does not
simulate routes.

## How

1. **Train on sets that change.** Each episode routes another set of customers, so the policy and its
   values hold for all of them. Use `gamma=1.0`: values are then expected costs, not discounted ones.
2. **Ask for the value of the first state.** Reset the environment with the set you want to price, then
   `model.state_value(obs)` (`MaskableDQN`) is the return the network expects for the whole day: minus the
   routing cost, in the units of your reward.
3. **Check it by simulation** on some sets before you use it.

## Example: outsourcing with an iterated local search

One vehicle, ten known customers, Poisson demands seen on arrival. A third party takes any customer at a
fixed price. The DQN learns the routing in about half a minute; the search then prices sets of customers
with it, hundreds of times faster than simulating 100 days for each.

```{literalinclude} ../../../examples/24_policy_as_oracle/policy_as_oracle.py
:language: python
```
