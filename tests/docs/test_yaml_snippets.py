"""Every YAML block in the documentation loads (`docs/site/**/*.md`).

A block's first line may name what it extends: ``# base: <ID>`` (default ``CVRP-v1``), or
``# base: none`` for a complete spec. Blocks of other files (instance schemas, presets, CI) say
``# not a spec``, and blocks that use a plugin the page registers say ``# needs plugin: ...``;
both are only parsed.

The examples of the guide *Write the YAML for your problem* also run: each is built on its family's
test instances, plays an episode with random valid actions and passes the validator. A guide block
whose second line is ``# not run: <reason>`` is only loaded.
"""

import re
from pathlib import Path

import numpy as np
import pytest
import yaml

import fleetgym as fg
from fleetgym.spec import load_spec
from fleetgym.testing.random_play import random_masked_rollout
from fleetgym.testing.validator import validate
from tests.families import FAMILY_SETS, instance_source

DOCS = Path(__file__).resolve().parents[2] / "docs" / "site"
BLOCK = "```yaml\n"


def blocks():
    for path in sorted(DOCS.rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        start = 0
        while (i := text.find(BLOCK, start)) != -1:
            j = text.index("```", i + len(BLOCK))
            line = text.count("\n", 0, i) + 1
            yield pytest.param(text[i + len(BLOCK) : j], id=f"{path.relative_to(DOCS)}:{line}")
            start = j + 3


@pytest.mark.parametrize("block", list(blocks()))
def test_yaml_block_loads(block: str):
    data = yaml.safe_load(block)
    first = block.splitlines()[0].strip() if block.strip() else ""
    if first == "# not a spec" or first.startswith("# needs plugin:"):
        return
    base = first.removeprefix("# base:").strip() if first.startswith("# base:") else "CVRP-v1"
    if base != "none":
        data = {"extends": base, **data}
    load_spec(data)


def _guide_examples():
    for param in blocks():
        block = str(param.values[0])
        lines = block.splitlines()
        if not str(param.id).startswith("guides/write-your-yaml.md") or not lines:
            continue
        if not lines[0].startswith("# base:") or (
            len(lines) > 1 and lines[1].startswith("# not run:")
        ):
            continue
        yield param


@pytest.mark.parametrize("block", list(_guide_examples()))
def test_guide_example_runs(block: str):
    data = yaml.safe_load(block)
    if "instance_source" in data:  # names its own data
        return
    base = block.splitlines()[0].removeprefix("# base:").strip()
    if base != "none":
        data = {"extends": base, **data}
    family = data["extends"]
    spec = load_spec({**data, "instance_source": instance_source(FAMILY_SETS[family])})
    if spec.agents.mode == "multi":
        env = fg.make_multi(spec)
        env.reset(seed=0)
        return
    env = fg.make(spec)
    random_masked_rollout(env, np.random.default_rng(0), seed=0)
    report = validate(env.event_log, env.problem_spec, env.base_instance, scenario=env.scenario)
    assert report.ok, report


def _python_blocks(page: str, containing: str) -> str:
    text = (DOCS / page).read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)
    return "\n".join(b for b in blocks if containing in b)


def test_the_policy_and_the_request_sampler_of_the_docs_run():
    """`reference/state` (a policy) and `guides/build-your-own-variant` (a request sampler)."""
    from fleetgym.data import Instance
    from fleetgym.spec.registries import REQUEST_SAMPLERS
    from fleetgym.uncertainty.request_samplers import REQUEST_SAMPLER_CLASSES

    rng = np.random.default_rng(0)
    instance = Instance(
        name="docs",
        source="test",
        demands=np.r_[0.0, np.ones(6)],
        coords=rng.uniform(0, 20, (7, 2)),
        time_windows=np.tile([0.0, 480.0], (7, 1)),
        vehicle_types=({"capacity": 10.0, "count": 2},),
    )
    scope: dict = {"fg": fg, "np": np}
    exec(_python_blocks("guides/build-your-own-variant.md", "my.next_hour"), scope)
    try:
        env = fg.make(
            {
                "extends": "DVRP-v1",
                "fleet": {"sizing": "fixed"},
                "constraints": {"time_windows": {"mode": "hard"}},
                "dynamics": {
                    "arrivals": {"process": "poisson", "rate": 0.05},
                    "cutoff": 300.0,
                    "initial_requests": "none",
                    "max_requests": 60,
                    "request_class": {"sample": "my.next_hour", "width": 30},
                },
                "decisions": {"requests": None, "routing": {"decide": "next_node", "wait": 10}},
                "objective": {"distance": 1.0, "unserved": 100.0},
            },
            instance=instance,
        )
        exec(_python_blocks("reference/state.md", "class MostUrgent"), scope | {"env": env})
        released = [r["node"] for r in env.event_log.of_kind("request")]
        assert len(released) > 5
        windows = env.simulator.info.time_windows
        assert windows is not None
        assert (windows[released, 0] % 60 == 0).all()
        assert (windows[released, 1] - windows[released, 0] == 30).all()
        assert env.event_log.of_kind("service_start")
        assert validate(
            env.event_log, env.problem_spec, env.base_instance, scenario=env.scenario
        ).ok
    finally:
        REQUEST_SAMPLERS.unregister("my.next_hour")
        REQUEST_SAMPLER_CLASSES.unregister("my.next_hour")
