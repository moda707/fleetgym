"""Entry point of the ``fleetgym`` command."""

from __future__ import annotations

import argparse
import runpy
import sys
from collections.abc import Sequence
from pathlib import Path

from fleetgym._version import __version__
from fleetgym.cli import eval as eval_cmd
from fleetgym.cli import render, replicate, schema, show, train, validate
from fleetgym.errors import FleetGymError
from fleetgym.plugins import PluginError

_COMMANDS = {
    "list": show.add_list_parser,
    "show": show.add_show_parser,
    "explain": show.add_explain_parser,
    "template": show.add_template_parser,
    "validate": validate.add_parser,
    "schema": schema.add_parser,
    "replicate": replicate.add_parser,
    "train": train.add_parser,
    "eval": eval_cmd.add_parser,
    "render": render.add_parser,
}


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser.

    Returns
    -------
    argparse.ArgumentParser
        Parser with one subcommand per CLI command.
    """
    parser = argparse.ArgumentParser(
        prog="fleetgym",
        description="FleetGym: RL environments for vehicle routing.",
    )
    parser.add_argument("--version", action="version", version=f"fleetgym {__version__}")
    subparsers = parser.add_subparsers(dest="command", metavar="<command>")
    for add in _COMMANDS.values():
        add(subparsers)
    for command in subparsers.choices.values():
        command.add_argument(
            "--plugins",
            type=Path,
            action="append",
            default=[],
            metavar="FILE",
            help="Python file to run first: it registers your constraints, layers, distributions "
            "or instance schemas (repeatable)",
        )
    return parser


def _load_plugins(path: Path) -> None:
    """Run a user's plugin file, which may import its neighbors."""
    if not path.is_file():
        raise PluginError(f"--plugins {path}: no such file")
    sys.path.insert(0, str(path.resolve().parent))
    runpy.run_path(str(path))


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface.

    Parameters
    ----------
    argv
        Arguments without the program name; ``None`` reads ``sys.argv``.

    Returns
    -------
    int
        Process exit code: 0 on success, 1 when a FleetGym error is reported.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        for path in args.plugins:
            _load_plugins(path)
        return int(args.handler(args))
    except FleetGymError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
