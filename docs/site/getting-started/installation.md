# Installation

FleetGym needs Python 3.12 or later.

Install the current version from GitHub:

```bash
pip install "fleetgym @ git+https://github.com/moda707/fleetgym.git"                 # environments, baselines, evaluation
pip install "fleetgym[sb3] @ git+https://github.com/moda707/fleetgym.git"            # + training: PyTorch, Stable-Baselines3
pip install "fleetgym[sb3,solvers,viz] @ git+https://github.com/moda707/fleetgym.git"  # + PyVRP and figures
```

The version on PyPI (0.1.0a1) is an early preview. It does not have what these pages describe.

## From source

```bash
git clone https://github.com/moda707/fleetgym.git
cd fleetgym
uv sync --all-extras
uv run pytest
```

## Benchmark data

Benchmark instances and best-known solutions (CVRPLIB, Solomon) are not part of the package. They
are downloaded when needed, checked against SHA-256 checksums, and cached under
`$FLEETGYM_DATA_DIR` (default `~/.cache/fleetgym`).
