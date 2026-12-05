"""Every YAML block in the documentation loads (`docs/site/**/*.md`).

A block's first line may name what it extends: ``# base: <ID>`` (default ``CVRP-v1``), or
``# base: none`` for a complete spec. Blocks of other files (instance schemas, presets, CI) say
``# not a spec``, and blocks that use a plugin the page registers say ``# needs plugin: ...``;
both are only parsed.
"""

from pathlib import Path

import pytest
import yaml

from fleetgym.spec import load_spec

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
