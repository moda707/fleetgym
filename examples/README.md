# FleetGym examples

One folder per example, from a first environment to a custom VRP variant. Each folder has a script
and a notebook with the same code: run the script from a terminal, or open the notebook in Jupyter to
go through it cell by cell. The documentation includes the scripts verbatim, and the test suite runs
every script and every notebook (`tests/examples`), so they stay correct.

FleetGym ships no instances: every example writes the instances it needs, in the FleetGym format, with
its own function (the paper examples keep it in `instances.py`). Examples 09 to 14 each reproduce
the problem setting of a published paper through a preset (cited in the notebook, with a table
mapping the paper's definitions to the model and the instances).

| Folder | Shows | Needs |
| --- | --- | --- |
| `01_first_environment/` | make, step with masks, costs, the independent validator | |
| `02_stochastic_demands/` | scenarios, forecasts, recourse, replay, non-anticipative forks | |
| `03_dynamic_day/` | requests during the day: accept/reject, and next_node with wait | |
| `04_compare_policies/` | fixed test sets, confidence intervals, CVaR, paired tests, report card | |
| `05_custom_variant/` | **build your own variant**, step by step: your instance schema and instances, a YAML model, a custom distribution, constraint, recourse rule and policy, verification and a fair comparison | |
| `06_train_agent/` | MaskablePPO (graph attention policy) and MaskableDQN: progress bars, learning curves (objective and losses, train and validation), evaluation against a baseline | `fleetgym[sb3]`, `fleetgym[viz]` |
| `07_multi_agent/` | PettingZoo Parallel API, one agent per vehicle | |
| `08_render/` | map and vehicle Gantt figure, `rgb_array` frames | `fleetgym[viz]` |
| `09_vrp_vcsd/` | preset `dastpak2022-vcsd`: the VRP-VCSD of Dastpak, Errico and Jabali, the paper's 15 instances; writing your own policies; training MaskablePPO and MaskableDQN on a fixed-size, zero-padded state, with learning curves | `fleetgym[sb3]`, `fleetgym[viz]` (last section) |
| `10_vrpsd_goodson/` | preset `dastpak2022-goodson`: Goodson et al.'s VRPSD with duration limits on Solomon R101 (27 instances) | download |
| `11_cvrp_kool/` | preset `kool2019-cvrp`: the instance distribution of Kool et al. (2019), n = 20, 50, 100 | |
| `12_vrptw_solomon/` | preset `solomon1987-vrptw`: replaying R101's best-known solution reproduces its cost | download |
| `13_vrpsd_florio/` | preset `florio2023-vrpsd`: Poisson demands on CVRPLIB X instances (Florio et al. 2023) | download |
| `14_ma_cvrp_vera/` | preset `vera2019-hetfleet`: multi-agent CVRP with a heterogeneous fleet (Vera and Abad 2019) | |
| `15_dvrp_ulmer/` | preset `ulmer2016-vrpssr`: one vehicle, stochastic service requests decided at the vehicle's arrivals (Ulmer et al. 2016), 18 settings | |
| `16_vrptw_tas/` | preset `tas2012-vrpsttw`: stochastic travel times with soft windows, earliness, delay and overtime costs (Taş et al. 2012) | download |
| `17_vrptw_errico/` | preset `errico2018-vrptwst`: hard windows with stochastic service times; success rates of a priori plans (Errico et al. 2018) | download |
| `19_dvrptw_euro/` | preset `kool2023-euro-dvrptw`: hourly dispatch waves of the EURO Meets NeurIPS 2022 competition (Kool et al. 2023), checked against the official environment | download |
| `20_dvrptw_bent/` | preset `bent2004-dvrptw`: customers who call with known probabilities, accept or reject, vehicles wait before they leave (Bent and Van Hentenryck 2004), 12 settings | download |
| `21_svrp_weather/` | preset `iklassov2023-svrp`: demands and travel costs that follow observed weather variables (Iklassov et al. 2023), 192 settings | |
| `22_dvrp_joe_lau/` | preset `joelau2020-dvrpsc`: planned routes that change as orders arrive, whole routes as actions, soft windows and a lunch hour (Joe and Lau 2020; synthetic days) | |
| `23_decision_layers/` | **a decision of your own, tied to the routing**: loading parcels at the depot (same-day delivery); waiting in fixed steps | |
| `25_custom_routing/` | **your own routing decision** in place of `next_node`: to a customer directly or through the depot (Dastpak, Errico and Jabali); split demands, waiting at the depot | |
| `26_state_representation/` | **your own state representation**: an observation with a column of your own, and a simplified attention network after Dastpak, Errico and Jabali as encoder, compared with padded features under the same DQN | `fleetgym[sb3]` |
| `28_rl_project/` | **a complete RL project**: the problem, instances from a template, training with validation, the table of results | `fleetgym[sb3]` |
| `27_own_algorithm/` | **your own RL algorithm** in plain PyTorch on many copies of the problem | `fleetgym[sb3]` |
| `24_policy_as_oracle/` | **a trained routing policy used outside FleetGym**: a DQN learns to route any set of customers, then prices sets for an iterated local search that decides on outsourcing | `fleetgym[sb3]` |
| `18_evspp_dastpak/` | preset `dastpak2023-evsppoi`: an EV's shortest path over charging stations with queues and occupancy indicators (Dastpak et al. 2023) | |

Run a script with `python examples/01_first_environment/first_environment.py`, or open
`first_environment.ipynb` with the notebook's folder as the working directory (Jupyter's default).
Outputs go to `runs/` in the working directory.

## Editing an example

The script is the source; the notebook is generated from it. Cells are marked with `# %%` (code) and
`# %% [markdown]` (Markdown, each line starting with `# `). After editing a script, regenerate the
notebooks:

```bash
uv run python scripts/build_example_notebooks.py
```

A test fails if a notebook is out of date.
