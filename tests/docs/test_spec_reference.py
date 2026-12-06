"""The spec reference page is generated, complete and current."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "build_spec_reference.py"


def _generator():
    spec = importlib.util.spec_from_file_location("build_spec_reference", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_key_is_documented():
    _, missing = _generator().build()
    assert not missing, f"undocumented spec keys: {missing}"


def test_the_page_is_current():
    text, _ = _generator().build()
    assert _generator().PAGE.read_text(encoding="utf-8") == text, (
        "regenerate with: python scripts/build_spec_reference.py"
    )


def test_the_papers_page_is_current():
    script = SCRIPT.parent / "build_papers_page.py"
    spec = importlib.util.spec_from_file_location("build_papers_page", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.PAGE.read_text(encoding="utf-8") == module.build(), (
        "regenerate with: python scripts/build_papers_page.py"
    )


def test_every_link_has_a_target():
    """A registry missing from the catalogue renders as an empty link (`(#)`)."""
    text, _ = _generator().build()
    assert "](#)" not in text, "add the registry to CATALOGUE in scripts/build_spec_reference.py"


def test_the_support_matrix_is_current():
    script = SCRIPT.parent / "build_support_matrix.py"
    spec = importlib.util.spec_from_file_location("build_support_matrix", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.PAGE.read_text(encoding="utf-8") == module.build(), (
        "regenerate with: python scripts/build_support_matrix.py"
    )
