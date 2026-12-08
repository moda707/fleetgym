"""`fleetgym validate`: validate configs, and build their environment when an instance is at hand.

The spec checks (schema, values, merge rules, reserved features) need nothing else. The checks
that combine the spec with an instance and the simulator (an objective that can price unserved
requests, a fleet that fits the decisions, the instance's fields) run when the environment is
built: with ``--instance FILE``, or with the spec's own ``instance_source``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from fleetgym.errors import ConfigError, FleetGymError
from fleetgym.spec import REGISTRY, load_spec

__all__ = ["add_parser"]


def add_parser(subparsers: Any) -> None:
    """Register ``fleetgym validate``."""
    parser: argparse.ArgumentParser = subparsers.add_parser(
        "validate", help="check configs against the schema and merge rules"
    )
    parser.add_argument("configs", nargs="*", help="environment IDs or YAML paths")
    parser.add_argument(
        "--all", action="store_true", help="validate every registered config, planned included"
    )
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument(
        "--instance",
        metavar="FILE",
        help="an instance to build the environment with (default: the spec's instance_source)",
    )
    parser.add_argument(
        "--instances",
        metavar="FOLDER|FILE:NAME",
        help="check your instances against the config: an instance set, or your generator, for "
        "example days.py:MyInstances (a class that needs no arguments, or an object)",
    )
    parser.add_argument("--spec-only", action="store_true", help="skip building the environment")
    parser.set_defaults(handler=_run)


def _build(spec: Any, instance: str | None) -> str:
    """Build and reset the environment; a short note on what was checked."""
    from fleetgym.data.readers import read_instance
    from fleetgym.envs import make_any

    if instance is not None:
        env = make_any(spec, instance=read_instance(instance))
    elif spec.instance_source is not None:
        env = make_any(spec)
    else:
        return "  (environment not built: give --instances FILE.py:CLASS or --instance FILE)"
    env.reset(seed=0)
    return "  environment built"


def load_generator(reference: str) -> Any:
    """The generator ``FILE.py:NAME`` names: an object, or a class made without arguments."""
    import runpy

    from fleetgym.data.generation import InstanceGenerator

    file, _, name = reference.rpartition(":")
    if not Path(file).is_file():
        raise ConfigError(f"{file}: no such file")
    found = runpy.run_path(file).get(name)
    if isinstance(found, type) and issubclass(found, InstanceGenerator):
        try:
            return found()
        except TypeError as error:
            if abstract := sorted(getattr(found, "__abstractmethods__", ())):
                raise ConfigError(f"{reference}: write the method(s) {abstract}") from None
            raise ConfigError(
                f"{reference} needs arguments ({error}): give them defaults, or make an object in "
                f"the file (`days = {name}(...)`) and name that"
            ) from None
    if not isinstance(found, InstanceGenerator):
        raise ConfigError(f"{file} has no instance generator named {name!r}")
    return found


def _run(args: argparse.Namespace) -> int:
    targets = list(args.configs)
    if args.all:
        targets += list(REGISTRY.ids(include_planned=True))
    if not targets:
        print("error: give at least one config, or --all", file=sys.stderr)
        return 2
    failed = 0
    for target in targets:
        try:
            spec = load_spec(target, overrides=args.overrides)
        except ConfigError as exc:
            failed += 1
            print(f"FAIL {target}\n{exc}", file=sys.stderr)
            continue
        status = spec.meta.status
        reserved = spec.reserved_features()
        note = f"  reserved: {', '.join(reserved)}" if reserved else ""
        if not reserved and status != "planned" and not args.spec_only and not args.all:
            try:
                if args.instances is not None:
                    from fleetgym.testing.instance_checker import check_instances

                    given = args.instances
                    source = load_generator(given) if ".py:" in given else given
                    note += f"\n{check_instances(spec, source)}"
                else:
                    note += _build(spec, args.instance)
            except FleetGymError as exc:
                failed += 1
                print(f"FAIL {target} (building the environment)\n{exc}", file=sys.stderr)
                continue
        print(f"OK   {target}  [{status}]  {spec.short_hash()}{note}")
    return 1 if failed else 0
