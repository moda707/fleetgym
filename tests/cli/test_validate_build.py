"""`fleetgym validate` builds the environment when an instance is at hand (M18f pilot finding)."""

from pathlib import Path

import yaml

from fleetgym.cli.__main__ import main

SETS = Path(__file__).resolve().parents[1] / "fixtures" / "sets"


def write(tmp_path: Path, objective: dict) -> Path:
    spec = {
        "extends": "SVRP-v1",
        "fleet": {
            "sizing": "fixed",
            "types": [{"name": "v", "capacity": "from_instance", "count": 1}],
        },
        "uncertainty": {
            "demand": {"dist": "poisson", "mean": "from_instance", "revealed": "on_arrival"}
        },
        "decisions": {"requests": None, "routing": {"decide": "next_node", "when": "vehicle_free"}},
        "objective": objective,
    }
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    return path


def test_a_spec_that_cannot_be_built_fails_with_an_instance(tmp_path, capsys):
    instance = str(SETS / "svrp" / "0001.json")
    path = write(tmp_path, {"distance": 1.0})
    assert main(["validate", str(path), "--instance", instance]) == 1
    assert "unserved" in capsys.readouterr().err
    path = write(tmp_path, {"distance": 1.0, "unserved": 1000.0})
    assert main(["validate", str(path), "--instance", instance]) == 0
    assert "environment built" in capsys.readouterr().out


def test_without_an_instance_it_says_what_was_not_checked(tmp_path, capsys):
    assert main(["validate", str(write(tmp_path, {"distance": 1.0}))]) == 0
    assert "environment not built" in capsys.readouterr().out
