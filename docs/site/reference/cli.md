# Command line

| Command | Does |
| --- | --- |
| `fleetgym list` | list registered environments (`--all` includes planned ones) |
| `fleetgym show <env>` | print the resolved spec as YAML |
| `fleetgym explain <env>` | print the spec as a decision problem in plain words (information, epochs, actions, costs) |
| `fleetgym template <env> --out FILE` | write an instance generator class with the methods your problem needs |
| `fleetgym validate <config>...` | validate configs; errors name the file and key path. `--instances FILE.py:CLASS` (or a folder) also checks your instances |
| `fleetgym schema [-o file]` | export the JSON Schema of config files |
| `fleetgym replicate <env>` | replay published best-known solutions (downloads data) |
| `fleetgym train <env> --algo --policy --steps` | train an SB3 agent (`fleetgym[sb3]`) |
| `fleetgym eval <env> --model DIR \| --baseline NAME` | evaluate on fixed test scenarios |
| `fleetgym render <env> --policy --seed --out` | save the map and Gantt figure (`fleetgym[viz]`) |

Every command takes `--plugins FILE`: a Python file that registers your own constraints, layers,
distributions or instance schemas, run before the config is read. If one of your files imports another, name
only the first.

`fleetgym <command> --help` lists every option.
