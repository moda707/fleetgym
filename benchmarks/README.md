# Benchmarks

Speed of FleetGym's environments, measured outside the package. Apple M4 Pro, Python 3.12, 2026-12-07.

## Settings of published papers (`throughput.py`)

One process, uniformly random valid actions, resets included in the steps per second.

| Setting | Node slots | Steps/s before | Steps/s now | Time per step | Time per reset |
| --- | --- | --- | --- | --- | --- |
| CVRP, 20 customers (Kool et al. 2019) | 21 | 10,980 | 14,094 | 57 us | 0.4 ms |
| CVRP, 100 customers (Kool et al. 2019) | 101 | 11,947 | 15,371 | 60 us | 0.5 ms |
| Stochastic demands, split deliveries (Dastpak et al.) | 28 | 7,636 | 10,133 | 69 us | 0.5 ms |
| Requests during the day (Ulmer et al. 2016) | 184 | 6,115 | 7,420 | 96 us | 2.9 ms |
| Planned routes, requests assigned (Joe and Lau 2020) | 109 | 3,388 | 5,032 | 114 us | 1.3 ms |

With 8 processes side by side: 109,460 steps/s (CVRP, 100 customers), 70,646 (stochastic demands) and 53,508
(requests during the day), about 7 times one process.

"Before" is the same measurement before three changes (M25): the spec's hash is computed once per episode
instead of at every step, the fixed part of the observation is kept, and spec parameters are read directly.

## The CVRP with 100 customers in three packages (`compare_cvrp.py`)

CPU, only the environment's own work is timed (next state, observation and mask).

| Package | Version | Instances per call | Steps/s |
| --- | --- | --- | --- |
| FleetGym | 0.1.0 | 1 | 16,635 |
| MAEnvs4VRP | 0.3.1 (4b01c96) | 1 | 9,457 |
| MAEnvs4VRP | | 1,024 | 1,085,965 |
| RL4CO | 0.7.0 | 1 | 37,730 |
| RL4CO | | 1,024 | 1,899,527 |

RL4CO and MAEnvs4VRP step a batch of instances with tensor operations. FleetGym simulates one day at a
time, event by event, and scales with processes. On a static problem that is trained on millions of
instances, the batched packages are about 65 to 115 times faster on this CPU, and more on a GPU.
dvrpsim is not in the table: it has no step with an observation and a mask to time.
