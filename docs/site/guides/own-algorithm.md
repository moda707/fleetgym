# Your own RL algorithm

`fg.make_vec` steps many copies of your problem together, with Gymnasium's vector interface. The rest is your code.

```python
envs = fg.make_vec("problem.yaml", 64, instances=MyInstances(), observation="scaled_graph", train_reward=0.01)
obs, info = envs.reset(seed=0)
obs, reward, terminated, truncated, info = envs.step(actions)   # one action per copy
```

| You get | What it is |
| --- | --- |
| `obs["action_mask"]` | which actions are valid, one row per copy. Choose only valid ones: an invalid action is an error |
| the other entries of `obs` | the state, one row per copy ({doc}`state-representation`) |
| `reward` | minus the cost of the step, or your `train_reward` |
| `terminated` | the copy finished its day. The next day has already started: `obs` is its first state |
| `info["final_obs"]`, `info["final_info"]` | the last state of the days that ended in this step, and their costs (`total_costs`) |

**Actions and networks.** With `decide: next_node` there is one action per node slot, and one more at the end if vehicles may wait
(requests of the day). Tell a pointer decoder about it: `PointerDecoder(size, n_extra=1)`. With actions of your own, use
`ActionScores(size)` and `obs["action_nodes"]`, which says where each action leads ({doc}`custom-routing`). With requests of the
day, `scaled_graph` also needs a unit: `observation={"name": "scaled_graph", "distance": 50}`.

`mode="async"` runs each copy in a process of its own. Your script then needs `if __name__ == "__main__":`. `env.clone()` and `env.fork(seed)` of a single environment copy a
state for planning; a fork draws everything again that is not known yet ({doc}`stochastic-and-dynamic`).

Networks can use FleetGym's building blocks (`fleetgym.nn`: encoders, a pointer decoder) or be entirely yours.

## Example

REINFORCE with a learned baseline, in plain PyTorch:

```{literalinclude} ../../../examples/27_own_algorithm/own_algorithm.py
:language: python
```
