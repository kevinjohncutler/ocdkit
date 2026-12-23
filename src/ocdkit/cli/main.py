"""Top-level ``ocdkit`` command dispatcher.

Subcommands register themselves by exposing an ``add_parser(subparsers)``
callable that wires a ``func(args)`` handler onto the returned parser.
New subcommands are added by importing their module below.
"""

from __future__ import annotations

import argparse
import sys
from importlib.metadata import PackageNotFoundError, version

from . import migrate as _migrate_cmd
from . import paths as _paths_cmd


def add_version_option(parser: argparse.ArgumentParser) -> None:
    try:
        installed = version("ocdkit")
    except PackageNotFoundError:  # run from a source folder that was never installed
        installed = "(version unknown)"
    parser.add_argument("--version", action="version", version=f"ocdkit {installed}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ocdkit",
        description="ocdkit — Obsessive Coder's Dependency Toolkit.",
    )
    add_version_option(parser)
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    # Subcommand registration — one line per new subcommand.
    _paths_cmd.add_parser(sub)
    _migrate_cmd.add_parser(sub)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 0
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
