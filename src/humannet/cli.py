"""Command-line entry point: ``humannet <command>``.

Every command accepts ``--config PATH`` (extra YAML layered over ``config/default.yaml``)
and ``--set KEY=VALUE`` (single overrides), both repeatable.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from humannet.config import ConfigError, dump_yaml, load_config, load_env, load_players
from humannet.paths import Paths, check_month, get_paths

INGEST_SOURCES = ("chesscom", "lichess_elite", "lichess_top", "lichess_dump")
_logging_ready = False


def _setup_logging(paths: Paths) -> None:
    global _logging_ready
    if _logging_ready:
        return
    paths.logs.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for handler in (
        logging.StreamHandler(),
        logging.FileHandler(paths.logs / "humannet.log", encoding="utf-8"),
    ):
        handler.setFormatter(fmt)
        root.addHandler(handler)
    # httpx logs every request at INFO, which drowns everything else.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    _logging_ready = True


def _month(value: str) -> str:
    try:
        return check_month(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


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

    ingest = sub.add_parser("ingest", parents=[common], help="fetch new human games")
    ingest.add_argument("--source", default="all", choices=["all", *INGEST_SOURCES, "local"])
    ingest.add_argument(
        "--months", nargs="+", type=_month, metavar="YYYY-MM", help="dump months (lichess_dump)"
    )
    ingest.add_argument(
        "--max-games", type=int, metavar="N", help="accepted games per dump month, 0 = no cap"
    )
    ingest.add_argument(
        "--max-gb",
        type=float,
        metavar="GB",
        help="compressed GB streamed per dump month, 0 = no cap",
    )
    ingest.add_argument(
        "--file", type=Path, help="one PGN to import (--source local); default: all of data/import"
    )
    ingest.add_argument(
        "--player", help="folder name for --file, normally a player_id (default: the file name)"
    )
    prep = sub.add_parser("prep", parents=[common], help="turn stored games into shards")
    prep.add_argument(
        "--rebuild", action="store_true", help="delete every shard and build them all again"
    )
    prep.add_argument("--workers", type=int, metavar="N", help="processes, default: auto")

    train = sub.add_parser("train", parents=[common], help="pretrain or fine-tune the network")
    train.add_argument("mode", choices=["pretrain", "finetune"])
    train.add_argument(
        "--resume",
        nargs="?",
        const="latest",
        metavar="RUN_ID|PATH",
        help="continue a run: its id, a checkpoint file, or nothing for the newest run",
    )
    train.add_argument("--smoke", action="store_true", help="200 quick steps on a tiny sample")
    train.add_argument("--steps", type=int, metavar="N", help="total steps (default train.steps)")
    train.add_argument("--run-id", help="name for a new run (default: mode + timestamp)")
    train.add_argument(
        "--init", type=Path, metavar="PATH", help="finetune start (default models/best/model.pt)"
    )

    sub.add_parser(
        "verify-players", parents=[common], help="check the accounts in config/players.yaml"
    )
    sub.add_parser("stats", parents=[common], help="games and positions per source/player/month")
    sub.add_parser(
        "maintain",
        parents=[common],
        help="re-check stored games (human-only rules), drop orphans, build dedup keys",
    )
    return parser


def _verify_players(paths: Paths) -> int:
    from humannet.ingest.http import HttpClient
    from humannet.ingest.verify import check_chesscom, check_lichess
    from humannet.stats import format_table

    env = load_env(paths)
    players = load_players(paths=paths)
    with (
        HttpClient(env.user_agent, token=env.lichess_token) as lichess,
        HttpClient(env.user_agent) as plain,
    ):
        checks = check_lichess(lichess, players) + check_chesscom(plain, players)
    rows = [
        [
            c.player_id,
            c.platform,
            c.handle,
            c.status,
            c.title or "-",
            c.real_name or "-",
            c.last_seen or "-",
            c.reason,
        ]
        for c in checks
    ]
    headers = ["player", "platform", "handle", "status", "title", "real name", "last seen", "why"]
    print(format_table(headers, rows))
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    out = paths.runs / f"verify-players-{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([asdict(c) for c in checks], indent=1), encoding="utf-8")
    print(f"\nreport written to {out}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(extra_files=args.config, overrides=args.overrides)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    paths = get_paths()
    if args.command == "config":
        sys.stdout.write(dump_yaml(cfg))
    elif args.command == "ingest":
        from humannet.ingest.runner import run_ingest

        files = None
        if args.file or args.player:
            if args.source != "local" or not args.file:
                print("--file/--player go with --source local", file=sys.stderr)
                return 2
            if not args.file.is_file():
                print(f"no such file: {args.file}", file=sys.stderr)
                return 2
            files = [(args.file, args.player or args.file.stem)]
        _setup_logging(paths)
        summaries = run_ingest(
            cfg,
            paths,
            args.source,
            months=args.months,
            max_games=args.max_games,
            max_gb=args.max_gb,
            files=files,
        )
        print()
        for summary in summaries:
            print(summary.describe())
    elif args.command == "prep":
        from humannet.prep.shards import run_prep

        _setup_logging(paths)
        paths.ensure_dirs()
        workers = args.workers if args.workers is not None else cfg.data.prep_workers
        summary = run_prep(
            cfg, paths, load_players(paths=paths), rebuild=args.rebuild, workers=workers
        )
        print(summary.describe())
    elif args.command == "train":
        from humannet.train.train import train

        _setup_logging(paths)
        paths.ensure_dirs()
        result = train(
            cfg,
            paths,
            mode=args.mode,
            run_id=args.run_id,
            resume=args.resume,
            steps=args.steps,
            smoke=args.smoke,
            init=args.init,
        )
        best = "-" if result.best_val_top1 is None else f"{result.best_val_top1:.4f}"
        print(
            f"\nrun {result.run_id}: {result.steps:,} steps, "
            f"{result.positions_per_s:,.0f} positions/s, best val top-1 {best}\n"
            f"checkpoints in {result.checkpoint_dir}\nmetrics in {result.run_dir / 'metrics.jsonl'}"
        )
    elif args.command == "verify-players":
        _setup_logging(paths)
        return _verify_players(paths)
    elif args.command == "stats":
        from humannet.stats import report

        print(report(paths))
    elif args.command == "maintain":
        from humannet.ingest.maintenance import maintain
        from humannet.ingest.session import PlayerIndex
        from humannet.ingest.state import StateDB

        _setup_logging(paths)
        paths.ensure_dirs()
        with StateDB(paths.state_db) as state:
            result = maintain(paths, state, PlayerIndex(load_players(paths=paths)))
        print(result.describe())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
