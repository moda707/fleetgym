# Multi-agent fleets

With `agents: {mode: multi}`, each vehicle is an agent of a [PettingZoo](https://pettingzoo.farama.org)
environment (`fleetgym.make_multi`):

- **AEC**: the vehicle with a decision acts, one at a time.
- **Parallel**: every vehicle that must decide now acts at once; busy vehicles send the no-op (the last
  action). When two vehicles choose the same customer, `agents.conflict` decides: `priority`,
  `distance`, `lottery` or `reject` (with a penalty).
- **Rewards** are a choice of the learning method, so they are not in the YAML:
  `make_multi(spec, reward="global")` (the default: every agent gets the total), `"individual"` (each vehicle's own costs
  plus a share of the rest) or a number between 0 and 1, the weight of the global reward in a mix of both.
- `env.state()` gives the global state for a centralized critic.

```{literalinclude} ../../../examples/07_multi_agent/multi_agent.py
:language: python
```
