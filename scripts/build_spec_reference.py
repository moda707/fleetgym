"""Generate the spec reference page (``docs/site/reference/spec.md``) from the models.

Every key of a spec is listed with its type and allowed values, its default and its meaning,
taken from the models' NumPy docstrings (``Attributes`` sections) and registries. Keys whose value
is a plugin (a distribution, a constraint, a routing rule, ...) point to the catalogue at the end
of the page, which lists every registered plugin with its parameters.

Usage::

    python scripts/build_spec_reference.py          # write the page
    python scripts/build_spec_reference.py --check  # fail if stale or a key is undocumented
"""

from __future__ import annotations

import argparse
import enum
import inspect
import re
import sys
import textwrap
import types
import typing
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined

import fleetgym  # noqa: F401  (registers every built-in plugin)
from fleetgym.data.download import collections, load_collection
from fleetgym.plugins import Registry
from fleetgym.spec.binding import DEFAULT_INSTANCE_KEYS
from fleetgym.spec.models import LayerParams, LayersSpec, ProblemSpec
from fleetgym.spec.models.base import FlatPluginModel
from fleetgym.spec.models.sections import RecourseRuleSpec
from fleetgym.spec.registries import (
    ARRIVAL_PROCESSES,
    CONSTRAINTS,
    COST_COMPONENTS,
    DISTRIBUTIONS,
    FAILURE_TYPES,
    NETWORKS,
    OBSERVATIONS,
    PLAN_GENERATORS,
    RECOURSE_RULES,
    REQUEST_RULES,
    REQUEST_SAMPLERS,
    ROUTING_RULES,
    UNCERTAINTY_SOURCES,
    PluginEntry,
)

PAGE = Path(__file__).resolve().parents[1] / "docs" / "site" / "reference" / "spec.md"

#: Catalogue sections: registry, title, anchor, how a value is written.
CATALOGUE: list[tuple[Registry[PluginEntry], str, str]] = [
    (NETWORKS, "Network types", "catalogue-networks"),
    (CONSTRAINTS, "Constraints", "catalogue-constraints"),
    (UNCERTAINTY_SOURCES, "Uncertainty sources", "catalogue-uncertainty-sources"),
    (DISTRIBUTIONS, "Distributions", "catalogue-distributions"),
    (ARRIVAL_PROCESSES, "Arrival processes", "catalogue-arrival-processes"),
    (REQUEST_SAMPLERS, "Request samplers", "catalogue-request-samplers"),
    (FAILURE_TYPES, "Failure types (recourse)", "catalogue-failure-types"),
    (RECOURSE_RULES, "Recourse rules", "catalogue-recourse-rules"),
    (REQUEST_RULES, "Request rules", "catalogue-request-rules"),
    (ROUTING_RULES, "Routing rules", "catalogue-routing-rules"),
    (PLAN_GENERATORS, "Plan generators", "catalogue-plan-generators"),
    (OBSERVATIONS, "Observation builders", "catalogue-observation-builders"),
    (COST_COMPONENTS, "Cost components", "catalogue-cost-components"),
]
ANCHOR = {id(registry): anchor for registry, _, anchor in CATALOGUE}

#: Models that have a section of their own on the page (filled before the catalogue is written).
RENDERED: set[type] = set()

#: Sections rendered by hand (maps keyed by a registry), with their catalogue.
KEYED_SECTIONS = {
    "constraints": (CONSTRAINTS, "constraint name", "its parameters"),
    "uncertainty": (UNCERTAINTY_SOURCES, "uncertain parameter", "how it is uncertain (below)"),
    "objective": (COST_COMPONENTS, "cost component", "its weight"),
    "recourse": (
        FAILURE_TYPES,
        "failure type",
        "the recourse rule: a name (`return_to_depot`) or `{rule: <name>, ...}`; see "
        "[recourse rules](#catalogue-recourse-rules)",
    ),
}


# --------------------------------------------------------------------------- docstrings


def attribute_docs(cls: type) -> dict[str, str]:
    """``name -> description`` from the ``Attributes`` section of ``cls``'s docstring."""
    doc = inspect.getdoc(cls) or ""
    match = re.search(r"^Attributes\n-+\n(.*?)(?=^\w[\w ]*\n-+\n|\Z)", doc, re.S | re.M)
    if not match:
        return {}
    out: dict[str, str] = {}
    name = None
    for line in match.group(1).splitlines():
        if line and not line.startswith(" "):
            name = line.split(":")[0].strip()
            out[name] = ""
        elif name is not None and line.strip():
            out[name] = (out[name] + " " + line.strip()).strip()
    return out


def summary(cls: type) -> str:
    """First paragraph of ``cls``'s docstring."""
    doc = inspect.getdoc(cls) or ""
    return doc.split("\n\n")[0].replace("\n", " ").strip()


def description(cls: type) -> str:
    """``cls``'s docstring before its ``Attributes`` section, as Markdown.

    Paragraphs are joined into lines; an indented paragraph is a YAML block.
    """
    doc = (inspect.getdoc(cls) or "").split("\nAttributes\n")[0].strip()
    out: list[str] = []
    for paragraph in doc.split("\n\n"):
        lines = paragraph.splitlines()
        if lines and all(line.startswith("    ") for line in lines):
            out += ["```yaml", "# not a spec", textwrap.dedent(paragraph), "```"]
        elif paragraph.lstrip().startswith(("* ", "- ")):
            items = re.split(r"\n(?=[*-] )", paragraph.strip())
            out += [" ".join(item.split()) for item in items]
        else:
            text = " ".join(paragraph.split())
            out.append(text[:-1] if text.endswith("::") else text)
        out.append("")
    return "\n".join(out).strip()


def describe(cls: type, name: str, info: FieldInfo) -> str | None:
    """The documented meaning of field ``name`` of ``cls`` (``None`` if undocumented)."""
    for base in cls.__mro__:  # inherited fields are documented on their base class
        found = attribute_docs(base).get(name)
        if found:
            return found
    return info.description


# --------------------------------------------------------------------------- types


def _plugin_classes(annotation: Any) -> list[type[FlatPluginModel]]:
    found = []
    for t in (annotation, *typing.get_args(annotation)):
        if isinstance(t, type) and issubclass(t, FlatPluginModel):
            found.append(t)
    return found


def _models(annotation: Any) -> list[type[BaseModel]]:
    out: list[type[BaseModel]] = []
    stack = [annotation]
    while stack:
        t = stack.pop()
        if isinstance(t, type) and issubclass(t, BaseModel):
            internal = issubclass(t, FlatPluginModel) or t.__name__ in ("InstanceRef", "SourceRef")
            if t is LayersSpec:  # every layer is the user's: document what they share
                out.append(LayerParams)
            elif not internal and t.__module__.startswith("fleetgym"):
                out.append(t)
            continue
        stack.extend(typing.get_args(t))
    return out


def render_type(annotation: Any) -> str:
    """A short, reader-facing description of a type."""
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if annotation is type(None):
        return "`null`"
    if origin is typing.Literal:
        return " \\| ".join(f"`{a}`" for a in args)
    if origin is typing.Annotated:
        base, *meta = args
        bounds = []
        for m in meta:
            for key, symbol in (("gt", ">"), ("ge", ">="), ("lt", "<"), ("le", "<=")):
                value = getattr(m, key, None)
                if value is not None:
                    bounds.append(f"{symbol} {value}")
            for m2 in getattr(m, "metadata", []):
                for key, symbol in (("gt", ">"), ("ge", ">="), ("lt", "<"), ("le", "<=")):
                    value = getattr(m2, key, None)
                    if value is not None:
                        bounds.append(f"{symbol} {value}")
        text = render_type(base)
        return f"{text} {' '.join(bounds)}".strip()
    if origin in (typing.Union, types.UnionType):
        parts = [render_type(a) for a in args if a is not type(None)]
        text = " or ".join(dict.fromkeys(parts))
        return text + (" (optional)" if type(None) in args else "")
    if origin in (tuple, list):
        inner = [a for a in args if a is not Ellipsis]
        return "list of " + (render_type(inner[0]) if inner else "values")
    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        return " \\| ".join(f"`{member.value}`" for member in annotation)
    if isinstance(annotation, type) and annotation.__name__ == "InstanceRef":
        return "`from_instance` or `{from_instance: <field>}`"
    if isinstance(annotation, type) and annotation.__name__ == "SourceRef":
        return "`{source: <global source>}`"
    if isinstance(annotation, type):
        if issubclass(annotation, FlatPluginModel):
            registry = annotation.registry
            anchor = ANCHOR.get(id(registry), "")
            written = f"`{{{annotation.discriminator}: <name>, ...}}`"
            if not anchor:  # only users register these
                return f"{written}, a {registry.kind} of your own"
            return f"{written}, see [{registry.kind}](#{anchor})"
        if annotation is LayersSpec:
            return "mapping from the names of your layers to `by`, `when` and their own parameters"
        if issubclass(annotation, BaseModel):
            if annotation in RENDERED:
                return f"mapping ([{annotation.__name__}](#{annotation.__name__.lower()}))"
            keys = ", ".join(f"`{k}`" for k in annotation.model_fields)
            return f"mapping with {keys}"
        names = {bool: "true/false", int: "integer", float: "number", str: "text"}
        if annotation in names:
            return names[annotation]
    text = str(annotation).replace("typing.", "")
    if "InstanceRef" in text:
        return "number, or `from_instance` (the instance's field)"
    return f"`{text}`"


def field_type(info: FieldInfo) -> str:
    """`render_type` of a field, with the bounds pydantic keeps in its metadata."""
    text = render_type(info.annotation)
    bounds = []
    for meta in info.metadata:
        for key, symbol in (("gt", ">"), ("ge", ">="), ("lt", "<"), ("le", "<=")):
            value = getattr(meta, key, None)
            if value is not None:
                bounds.append(f"{symbol} {value}")
    return f"{text} {' '.join(bounds)}".strip()


def render_default(info: FieldInfo) -> str:
    """The default of a field as the reader would write it."""
    if info.is_required():
        return "required"
    factory = info.default_factory
    value = factory() if factory is not None else info.default  # pyright: ignore[reportCallIssue]
    if isinstance(value, FlatPluginModel):
        return f"`{{{value.discriminator}: {value.name}}}`"
    if value is PydanticUndefined:
        return "required"
    if isinstance(value, BaseModel):
        value = _drop_none(value.model_dump(mode="json"))
        if not value:
            return "(empty)"
        if not isinstance(value, dict):  # a model written as a scalar (`from_instance`)
            return f"`{value}`"
        text = yaml.safe_dump(value, default_flow_style=True, sort_keys=False).strip()
        return f"`{text}`" if len(text) <= 60 else "see the section below"
    if value in ({}, (), []):
        return "(empty)"
    return f"`{value}`" if value is not None else "none"


def _drop_none(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _drop_none(v) for k, v in value.items() if v is not None}
    return value


# --------------------------------------------------------------------------- page


class Page:
    """The page being built, and the keys found without a description."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.missing: list[str] = []
        self.done: set[type] = set()

    def add(self, *lines: str) -> None:
        """Append lines."""
        self.lines.extend(lines)

    def model(self, cls: type[BaseModel], path: str, level: int) -> None:
        """A section for model ``cls`` at ``path``, then its nested models."""
        if cls in self.done:
            return
        self.done.add(cls)
        RENDERED.add(cls)
        title = path
        kind = cls.model_fields.get("type")
        if kind is not None and typing.get_origin(kind.annotation) is typing.Literal:
            title = f"{path} (`type: {typing.get_args(kind.annotation)[0]}`)"
        self.add(f"({cls.__name__.lower()})=", f"{'#' * level} {title}", "")
        if description(cls):
            self.add(description(cls), "")
        self.add("| Key | Value | Default | Meaning |", "| --- | --- | --- | --- |")
        nested: list[tuple[type[BaseModel], str]] = []
        for name, info in cls.model_fields.items():
            meaning = describe(cls, name, info)
            if not meaning:
                self.missing.append(f"{path}.{name}")
                meaning = ""
            annotation = info.annotation
            self.add(
                f"| `{info.alias or name}` | {field_type(info)} | {render_default(info)} "
                f"| {meaning.replace('|', '/')} |"
            )
            for sub in _models(annotation):
                nested.append((sub, f"{path}.{name}" + (".<name>" if sub is LayerParams else "")))
        self.add("")
        for sub, sub_path in nested:
            self.model(sub, sub_path, min(level + 1, 4))

    def keyed(self, section: str, level: int) -> None:
        """A section that is a mapping keyed by a registry."""
        registry, key, value = KEYED_SECTIONS[section]
        anchor = ANCHOR[id(registry)]
        self.add(
            f"(keyed-{section})=",
            f"{'#' * level} {section}",
            "",
            f"A mapping from {'an' if key[0] in 'aeiou' else 'a'} {key} to {value}. The possible "
            "keys are listed in "
            f"[{registry.kind}](#{anchor}).",
            "",
        )
        if section == "recourse":
            self.add(description(RecourseRuleSpec), "")

    def plugin(self, name: str, entry: PluginEntry) -> None:
        """One catalogue entry with its parameters."""
        status = " (reserved: not implemented in this version)" if entry.reserved else ""
        self.add(f"- **`{name}`**{status}: {entry.description or ''}".rstrip())
        params = entry.params.model_fields
        if not params:
            return
        for pname, info in params.items():
            meaning = describe(entry.params, pname, info)
            if not meaning and not entry.reserved:
                self.missing.append(f"{name}.{pname} ({entry.params.__name__})")
            self.add(
                f"  - `{info.alias or pname}`: {field_type(info)}; default "
                f"{render_default(info)}. {meaning or ''}".rstrip()
            )


def build() -> tuple[str, list[str]]:
    """The page text and the undocumented keys."""
    page = Page()
    page.add(
        "# Spec reference",
        "",
        "Every key a problem spec (YAML) can have, generated from FleetGym's models "
        "(`scripts/build_spec_reference.py`; do not edit by hand). For how to choose the keys "
        "for your problem, read {doc}`../guides/write-your-yaml` first.",
        "",
        "Keys left out take their default.",
        "",
        "**Values from the instance.** Wherever a value can be read from the instance, write "
        "`{from_instance: <field>}` (any field the instance has, for example "
        "`{from_instance: demands}`). Some keys also accept the bare `from_instance`, which reads "
        "their default field:",
        "",
        "| Key | Bare `from_instance` reads |",
        "| --- | --- |",
        *[f"| `{path}` | `{key}` |" for path, key in DEFAULT_INSTANCE_KEYS],
        "",
    )
    page.add("## Top level", "", "| Key | Value | Default | Meaning |", "| --- | --- | --- | --- |")
    top = attribute_docs(ProblemSpec)
    sections: list[tuple[str, FieldInfo]] = []
    for name, info in ProblemSpec.model_fields.items():
        meaning = top.get(name) or summary_of_section(info) or ""
        if not meaning:
            page.missing.append(f"spec.{name}")
        value = (
            f"mapping, see [{name}](#keyed-{name})"
            if name in KEYED_SECTIONS
            else render_type(info.annotation)
        )
        page.add(f"| `{name}` | {value} | {render_default(info)} | {meaning} |")
        sections.append((name, info))
    page.add("")
    for name, info in sections:
        if name in KEYED_SECTIONS:
            page.keyed(name, 2)
            if name == "uncertainty":
                for sub in _models(info.annotation):
                    page.model(sub, "uncertainty.<parameter>", 3)
            continue
        for sub in _models(info.annotation):
            page.model(sub, name, 2)
    page.add("## Catalogue", "", "Every registered plugin, with its parameters.", "")
    page.add(
        "(catalogue-collections)=",
        "### Benchmark collections",
        "",
        "For `instance_source: {type: collection, collection: <name>, name: <instance>}`; "
        "the files are downloaded once and verified against their checksums.",
        "",
    )
    for name in collections():
        coll = load_collection(name)
        names = coll.names()
        page.add(
            f"- **`{name}`**: {len(names)} instances, for example "
            + ", ".join(f"`{n}`" for n in names[:3])
            + "."
        )
    page.add("")
    for registry, title, anchor in CATALOGUE:
        page.add(f"({anchor})=", f"### {title}", "")
        for name, entry in sorted(registry.items()):
            page.plugin(name, entry)
        page.add("")
    return "\n".join(page.lines).rstrip() + "\n", page.missing


def summary_of_section(info: FieldInfo) -> str:
    """The summary of the model a section holds."""
    models = _models(info.annotation)
    return summary(models[0]) if models else ""


def main(argv: list[str] | None = None) -> int:
    """Write or check the page."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="fail if stale or incomplete")
    args = parser.parse_args(argv)
    text, missing = build()
    if missing:
        print("undocumented keys:\n  " + "\n  ".join(missing), file=sys.stderr)
    if args.check:
        stale = not PAGE.exists() or PAGE.read_text(encoding="utf-8") != text
        if stale:
            print(f"{PAGE} is stale: run python scripts/build_spec_reference.py", file=sys.stderr)
        return 1 if (stale or missing) else 0
    PAGE.write_text(text, encoding="utf-8")
    print(f"wrote {PAGE} ({len(text.splitlines())} lines)")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
