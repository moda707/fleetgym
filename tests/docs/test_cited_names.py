"""Python names cited in the guides and the glossary exist (`fleetgym.x.y.Name`)."""

import importlib
import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[2] / "docs" / "site"
PAGES = ["reference/glossary.md", "guides/write-your-yaml.md"]
NAME = re.compile(r"`(fleetgym(?:\.\w+)+)`")


def names():
    for page in PAGES:
        for name in sorted(set(NAME.findall((DOCS / page).read_text(encoding="utf-8")))):
            yield pytest.param(name, id=f"{page}:{name}")


@pytest.mark.parametrize("dotted", list(names()))
def test_cited_name_resolves(dotted):
    parts = dotted.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:cut]))
        except ModuleNotFoundError:
            continue
        for attr in parts[cut:]:
            obj = getattr(obj, attr)
        return
    pytest.fail(f"{dotted} does not resolve")
