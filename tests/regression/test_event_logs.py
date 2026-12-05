"""Event logs of existing settings must not change while the spec is generalized (M18 to M22).

The digests in ``tests/golden/event_log_digests.json`` were recorded before the decision
composition (ADR 0028) with the code of M17, whose event logs equal those of v0.1.0. Spec hashes
may change (ADR 0033); trajectories may not. Refresh only for an intended change of dynamics,
with ``--update-golden``, and say so in the changelog.
"""

import json
from pathlib import Path

import numpy as np
import pytest

import fleetgym as fg
from fleetgym.spec import load_spec
from fleetgym.testing.strategies import random_masked_rollout
from tests.dynamics.test_planned import DYN
from tests.families import make_env

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "event_log_digests.json"
SEEDS = range(4)


def planned(interface, **decisions):
    return {
        **DYN,
        "decisions": {
            "epochs": "on_event",
            "interface": interface,
            "routing": "cheapest_insertion",
            **decisions,
        },
    }


SETTINGS = {
    "CVRP-v1": lambda: make_env("CVRP-v1"),
    "VRPTW-v1": lambda: make_env("VRPTW-v1"),
    "SVRP-v1": lambda: make_env("SVRP-v1"),
    "DVRP-v1": lambda: make_env("DVRP-v1"),
    "EVSPP-v1": lambda: make_env("EVSPP-v1"),
    "accept_reject": lambda: fg.make(load_spec(planned("accept_reject"))),
    "assign": lambda: fg.make(load_spec(planned("assign"))),
    "accept_reject_on_arrival": lambda: fg.make(
        load_spec(planned("accept_reject", request_epochs="on_vehicle_arrival"))
    ),
}


def digests() -> dict[str, list[str]]:
    out = {}
    for name, make in SETTINGS.items():
        out[name] = []
        for seed in SEEDS:
            env = make()
            random_masked_rollout(env, np.random.default_rng(seed), seed=seed)
            out[name].append(env.event_log.digest())
    return out


def test_event_logs_match_the_recorded_ones(update_golden: bool):
    current = digests()
    if update_golden:
        GOLDEN.write_text(json.dumps(current, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        pytest.skip("event-log digests updated")
    recorded = json.loads(GOLDEN.read_text(encoding="utf-8"))
    changed = [k for k in recorded if recorded[k] != current.get(k)]
    assert not changed, f"event logs changed for {changed}"
