"""Command-line entry point: ``humannet <command>``.

Every command accepts ``--config PATH`` (extra YAML layered over ``config/default.yaml``)
and ``--set KEY=VALUE`` (single overrides), both repeatable.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from humannet.config import ConfigError, dump_yaml, load_config


def _common_options() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config",
        action="append",
        default=[],
        metavar="PATH",
        help="extra YAML file merged over config/default.yaml (repeatable)",
    )
    common.add_argument(
        "--set",
        action="append",
        default=[],
        dest="overrides",
        metavar="KEY=VALUE",
        help="override one value, e.g. --set train.batch_size=256 (repeatable)",
    )
    return common


def build_parser() -> argparse.ArgumentParser:
    """Argument parser with one sub-command per pipeline step."""
    parser = argparse.ArgumentParser(
        prog="humannet", description="Chess network trained only on human games."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    common = _common_options()
    sub.add_parser("config", parents=[common], help="print the effective configuration as YAML")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(extra_files=args.config, overrides=args.overrides)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    if args.command == "config":
        sys.stdout.write(dump_yaml(cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
