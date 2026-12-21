"""Command-line entry point: ``manticore <command>``.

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

from manticore.config import Config, ConfigError, dump_yaml, load_config, load_env, load_players
from manticore.paths import Paths, check_month, get_paths

INGEST_SOURCES = ("chesscom", "lichess_elite", "lichess_top", "lichess_dump")
EVAL_KINDS = ("move-match", "calibration", "match", "ladder")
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
        logging.FileHandler(paths.logs / "manticore.log", encoding="utf-8"),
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
        prog="manticore", description="Chess network trained only on human games."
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

    evaluate = sub.add_parser(
        "eval", parents=[common], help="move-match, calibration, matches and the benchmark ladder"
    )
    evaluate.add_argument("what", choices=EVAL_KINDS)
    evaluate.add_argument(
        "--model", type=Path, help="checkpoint (default models/best/model.pt, else newest best.pt)"
    )
    evaluate.add_argument("--run-id", help="output folder name under runs/ (default: timestamped)")
    evaluate.add_argument(
        "--max-positions", type=int, metavar="N", help="test positions per source, 0 = all"
    )
    evaluate.add_argument(
        "--search-positions", type=int, metavar="N", help="positions move-match also searches"
    )
    evaluate.add_argument(
        "--nodes", type=int, metavar="N", help="search nodes (matches: per move, not movetime)"
    )
    evaluate.add_argument("--workers", type=int, default=3, help="data loader processes")
    evaluate.add_argument("--games", type=int, metavar="N", help="games per match or level")
    evaluate.add_argument("--movetime", type=int, metavar="MS", help="time per move")
    evaluate.add_argument(
        "--tc",
        type=_time_control,
        metavar="BASE+INC",
        help="`match`: play on a chess clock instead, e.g. 10+0.1 (seconds); losing on "
        "time loses the game",
    )
    evaluate.add_argument(
        "--elo", type=int, help="benchmark strength for `match`, 0 = full strength"
    )
    evaluate.add_argument("--elos", type=int, nargs="+", metavar="ELO", help="ladder levels")
    evaluate.add_argument(
        "--opponent", default="bench", help="`match` opponent: bench (default) or a checkpoint"
    )
    evaluate.add_argument(
        "--opponent-set",
        action="append",
        default=[],
        metavar="K=V",
        help="extra override for a checkpoint opponent only, e.g. search.draw_score=0 "
        "(repeatable; with --opponent set to the same model this A/B-tests a setting)",
    )
    evaluate.add_argument(
        "--sprt", action="store_true", help="stop a match once the SPRT (gate.sprt) decides"
    )

    gate = sub.add_parser(
        "gate", parents=[common], help="check a candidate against the current best model"
    )
    gate.add_argument("--candidate", type=Path, required=True, help="checkpoint to test")
    gate.add_argument("--baseline", type=Path, help="model to beat (default models/best/model.pt)")
    gate.add_argument("--run-id", help="output folder name under runs/ (default: timestamped)")
    gate.add_argument("--promote", action="store_true", help="promote the candidate if it passes")
    gate.add_argument("--workers", type=int, default=3, help="data loader processes")

    cycle = sub.add_parser(
        "cycle", parents=[common], help="ingest, prep, fine-tune, gate and promote (one cycle)"
    )
    cycle.add_argument(
        "--force",
        action="store_true",
        help="fine-tune and gate even when fewer than cycle.min_new_positions arrived",
    )
    cycle.add_argument("--skip-ingest", action="store_true", help="use the games already stored")
    cycle.add_argument("--workers", type=int, default=3, help="data loader processes")

    promote = sub.add_parser(
        "promote",
        parents=[common],
        help="make a checkpoint the best model without a gate (e.g. the first one)",
    )
    promote.add_argument("--model", type=Path, required=True, help="checkpoint to promote")
    promote.add_argument(
        "--force", action="store_true", help="replace an existing best model without a gate"
    )

    export = sub.add_parser("export", parents=[common], help="export a model to ONNX")
    export.add_argument(
        "--model", type=Path, help="checkpoint (default models/best/model.pt, else newest best.pt)"
    )
    export.add_argument("--out", type=Path, help="output file (default: next to the model)")

    book = sub.add_parser("book", parents=[common], help="build or look into the opening book")
    book_sub = book.add_subparsers(dest="book_command", required=True)
    book_sub.add_parser("build", parents=[common], help="count the train shards' opening plies")
    probe = book_sub.add_parser("probe", parents=[common], help="show the book moves of a position")
    probe.add_argument("moves", nargs="*", help="UCI moves from the start position")
    probe.add_argument("--fen", help="position to look up instead of moves from the start")

    label = sub.add_parser(
        "label",
        parents=[common],
        help="label training positions with engine evaluations and optional moves",
    )
    label.add_argument("--positions", type=int, default=4_000_000, metavar="N")
    label.add_argument("--nodes", type=int, default=20_000, help="Stockfish nodes per position")
    label.add_argument("--workers", type=int, default=8, help="Stockfish processes")
    label.add_argument("--stockfish", metavar="PATH", help="native Stockfish binary")
    label.add_argument("--policy", action="store_true", help="also save the engine’s best move")
    label.add_argument("--chunk-positions", type=int, default=200_000, metavar="N")
    label.add_argument(
        "--out", type=Path, metavar="DIR", help="default data/sflabels or data/sfpolicy"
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


def _book(cfg: Config, paths: Paths, args: argparse.Namespace) -> int:
    import chess

    from manticore.engine.book import Book, build_book

    if args.book_command == "build":
        print(build_book(paths, cfg.book).describe())
        return 0
    if not paths.book.is_file():
        print("no book yet: run `manticore book build`", file=sys.stderr)
        return 1
    board = chess.Board(args.fen) if args.fen else chess.Board()
    for text in args.moves:
        board.push_uci(text)
    book = Book.load(paths.book)
    entries = book.entries(board)
    if not entries:
        print("position not in the book")
        return 0
    scored = dict((m.move, v) for m, v in book.candidates(board, cfg.book))
    choice = book.choose(board, cfg.book)
    total = sum(m.games for m in entries)
    print(f"{board.fen()}\n{total:,} games")
    print(f"{'move':<8}{'games':>10}{'share':>8}{'score':>8}{'excess':>9}{'ranked':>9}")
    for m in entries:
        ranked = f"{scored[m.move]:+.4f}" if m.move in scored else "-"
        mark = "  <- book move" if choice is not None and m.move == choice.move else ""
        print(
            f"{board.san(m.move):<8}{m.games:>10,}{m.games / total:>8.1%}{m.score:>8.3f}"
            f"{m.excess:>+9.3f}{ranked:>9}{mark}"
        )
    return 0


def _verify_players(paths: Paths) -> int:
    from manticore.ingest.http import HttpClient
    from manticore.ingest.verify import check_chesscom, check_lichess
    from manticore.stats import format_table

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


def _time_control(text: str) -> tuple[float, float]:
    """``BASE+INC`` in seconds (``60`` alone means no increment)."""
    base, _, inc = text.partition("+")
    try:
        clock = (float(base), float(inc or 0))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected BASE+INC in seconds, got {text!r}") from None
    if clock[0] <= 0 or clock[1] < 0:
        raise argparse.ArgumentTypeError(f"expected BASE > 0 and INC >= 0, got {text!r}")
    return clock


def _engine_args(args: argparse.Namespace) -> list[str]:
    """The --config/--set options again, for engine subprocesses."""
    passthrough = [x for c in args.config for x in ("--config", str(c))]
    return passthrough + [x for o in args.overrides for x in ("--set", o)]


def _gate(args: argparse.Namespace, cfg: Config, paths: Paths) -> int:
    from manticore.cycle import baseline_window, promote_model
    from manticore.eval.common import new_run_dir
    from manticore.eval.gate import run_gate
    from manticore.registry import load_registry, relative

    log = logging.getLogger("manticore.gate").info
    if not args.candidate.is_file():
        print(f"no such file: {args.candidate}", file=sys.stderr)
        return 2
    baseline = args.baseline or paths.best_model
    if not baseline.is_file():
        print(
            "no baseline: promote a first model with `manticore promote --model PATH` "
            "or pass --baseline",
            file=sys.stderr,
        )
        return 2
    best = load_registry(paths).best
    name = f"Best {best}" if args.baseline is None and best else "Baseline"
    run_dir = new_run_dir(paths, "gate", args.run_id)
    report = run_gate(
        cfg,
        paths,
        args.candidate,
        baseline,
        run_dir,
        baseline_name=name,
        engine_args=_engine_args(args),
        workers=args.workers,
        log=log,
    )
    print(f"\n{report.summary()}\nreport: {run_dir / 'gate.md'}")
    if args.promote and report.passed:
        shards, digest, _note = baseline_window(paths, args.candidate)
        entry = promote_model(
            cfg,
            paths,
            args.candidate,
            kind="gate",
            train_shards=shards,
            manifest_hash=digest,
            gate={
                "passed": True,
                "report": relative(paths, run_dir / "gate.json"),
                "summary": report.summary(),
            },
            metrics=report.candidate_metrics,
            log=log,
        )
        print(f"promoted as {entry['name']}")
    return 0 if report.passed else 1


def _promote(args: argparse.Namespace, cfg: Config, paths: Paths) -> int:
    from manticore.cycle import baseline_window, promote_model
    from manticore.registry import load_registry

    if not args.model.is_file():
        print(f"no such file: {args.model}", file=sys.stderr)
        return 2
    registry = load_registry(paths)
    if registry.best and not args.force:
        print(
            f"{registry.best} is already the best model; use `manticore gate --candidate "
            "PATH --promote`, or --force to replace it without a gate",
            file=sys.stderr,
        )
        return 2
    shards, digest, note = baseline_window(paths, args.model)
    log = logging.getLogger("manticore.promote").info
    log("data window: %s train shards (%s)", f"{len(shards):,}", note)
    entry = promote_model(
        cfg,
        paths,
        args.model,
        kind="manual",
        train_shards=shards,
        manifest_hash=digest,
        gate={"passed": None, "note": "promoted by hand, no gate"},
        data={"note": note},
        log=log,
    )
    print(f"promoted {args.model} as {entry['name']} (models/best/ now holds it)")
    print(entry["onnx_parity"])
    return 0


def _evaluate(args: argparse.Namespace, cfg: Config, paths: Paths) -> int:
    from manticore.eval.common import new_run_dir, resolve_model

    log = logging.getLogger("manticore.eval").info
    model = resolve_model(paths, args.model)
    run_dir = new_run_dir(paths, args.what, args.run_id)
    log("evaluating %s; output in %s", model, run_dir)
    ev = cfg.eval
    max_positions = ev.max_positions if args.max_positions is None else args.max_positions
    if args.what == "move-match":
        from manticore.eval.move_match import run_move_match

        summary = run_move_match(
            cfg,
            paths,
            model,
            run_dir=run_dir,
            max_positions=max_positions,
            search_positions=(
                ev.search_positions if args.search_positions is None else args.search_positions
            ),
            nodes=args.nodes or cfg.search.nodes,
            workers=args.workers,
            log=log,
        )
        policy = summary["policy"]
        print(
            f"\npolicy top-1 {policy['top1']:.2%}, top-3 {policy['top3']:.2%} over "
            f"{policy['positions']:,} test positions"
        )
        if "search" in summary:
            s = summary["search"]
            print(
                f"search ({s['nodes']} nodes) top-1 {s['search_top1']:.2%} vs policy "
                f"{s['policy_top1']:.2%} on the same {s['positions']:,} positions"
            )
        print(f"reports: {run_dir / 'move_match.md'}, {run_dir / 'calibration.md'}")
        return 0
    if args.what == "calibration":
        from manticore.eval.calibration import run_calibration

        summary = run_calibration(
            cfg,
            paths,
            model,
            run_dir=run_dir,
            max_positions=max_positions,
            workers=args.workers,
            log=log,
        )
        print(
            f"\nBrier {summary['brier']:.4f} (base rate {summary['brier_base_rate']:.4f}), "
            f"ECE {summary['ece']:.4f}, log loss {summary['log_loss']:.4f}"
        )
        print(f"report: {run_dir / 'calibration.md'}")
        return 0

    from manticore.eval.ladder import run_ladder
    from manticore.eval.match import Adjudication, bench_spec, manticore_spec, run_match
    from manticore.eval.openings import save_openings, select_openings
    from manticore.eval.sprt import SPRT

    games = args.games or (ev.match_games if args.what == "match" else ev.ladder_games)
    if games % 2:
        print("--games must be even (each opening is played with both colours)", file=sys.stderr)
        return 2
    movetime = args.movetime or ev.movetime_ms
    openings = select_openings(
        paths,
        games // 2,
        seed=cfg.seed,
        min_plies=ev.opening_min_plies,
        max_plies=ev.opening_max_plies,
    )
    save_openings(run_dir / "openings.json", openings)
    passthrough = _engine_args(args)
    settings = {"movetime_ms": movetime, "nodes": args.nodes, "extra_args": passthrough}
    candidate = manticore_spec(model, name="Manticore", **settings)
    if args.what == "ladder":
        summary = run_ladder(
            candidate,
            cfg,
            paths,
            elos=args.elos or ev.ladder_elos,
            games=games,
            movetime_ms=movetime,
            openings=openings,
            out_dir=run_dir,
            log=log,
        )
        print()
        print((run_dir / "ladder.md").read_text(encoding="utf-8"))
        return 0
    if args.opponent == "bench":
        elo = ev.match_elo if args.elo is None else args.elo
        opponent = bench_spec(paths, cfg.bench, movetime_ms=movetime, elo=elo or None)
    else:
        extra = [*passthrough, *(x for o in args.opponent_set for x in ("--set", o))]
        opponent = manticore_spec(
            Path(args.opponent), name="Manticore opponent", **{**settings, "extra_args": extra}
        )
    if args.tc is not None:
        candidate.clock = opponent.clock = args.tc
    sprt = SPRT(**asdict(cfg.gate.sprt)) if args.sprt else None
    match = run_match(
        candidate,
        opponent,
        openings,
        games=games,
        out_dir=run_dir,
        name="match",
        rules=Adjudication.from_config(ev),
        sprt=sprt,
        log=log,
    )
    s = match.summary()
    print(
        f"\n{s['candidate']} vs {s['opponent']}: +{s['wins']} ={s['draws']} -{s['losses']} "
        f"({s['points']:g}/{s['games']}), Elo {s['elo']:+.0f} "
        f"[{s['elo_low']:+.0f}, {s['elo_high']:+.0f}], illegal moves: {s['illegal_moves'] or 0}"
    )
    if s["sprt"]:
        print(f"SPRT: {s['sprt']} (LLR {s['llr']:.2f})")
    print(f"games: {run_dir / 'matches' / 'match.pgn'}")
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
        from manticore.ingest.runner import run_ingest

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
    elif args.command == "book":
        return _book(cfg, paths, args)
    elif args.command == "prep":
        from manticore.prep.shards import run_prep

        _setup_logging(paths)
        paths.ensure_dirs()
        workers = args.workers if args.workers is not None else cfg.data.prep_workers
        summary = run_prep(
            cfg, paths, load_players(paths=paths), rebuild=args.rebuild, workers=workers
        )
        print(summary.describe())
    elif args.command == "train":
        from manticore.train.train import train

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
    elif args.command == "eval":
        _setup_logging(paths)
        return _evaluate(args, cfg, paths)
    elif args.command == "gate":
        _setup_logging(paths)
        return _gate(args, cfg, paths)
    elif args.command == "cycle":
        from manticore.cycle import run_cycle

        _setup_logging(paths)
        result = run_cycle(
            cfg,
            paths,
            force=args.force,
            skip_ingest=args.skip_ingest,
            engine_args=_engine_args(args),
            workers=args.workers,
            log=logging.getLogger("manticore.cycle").info,
        )
        print(f"\n{result.summary}")
        return 0 if result.ok else 1
    elif args.command == "promote":
        _setup_logging(paths)
        paths.ensure_dirs()
        return _promote(args, cfg, paths)
    elif args.command == "export":
        from manticore.eval.common import resolve_model
        from manticore.model.checkpoint import is_trusted
        from manticore.model.export import export_model

        model = resolve_model(paths, args.model)
        result = export_model(
            model,
            args.out,
            paths=paths,
            positions=cfg.gate.parity_positions,
            tolerance=cfg.gate.parity_tolerance,
            seed=cfg.seed,
            safe=not is_trusted(model, paths),
        )
        print(f"wrote {result.path}\n{result.describe()}")
        return 0 if result.ok else 1
    elif args.command == "label":
        from manticore.prep.sflabel import run_label

        _setup_logging(paths)
        run_label(
            paths,
            dict(cfg.data.source_weights),
            positions=args.positions,
            nodes=args.nodes,
            workers=args.workers,
            seed=cfg.seed,
            stockfish=args.stockfish,
            policy=args.policy,
            chunk_positions=args.chunk_positions,
            out_dir=args.out,
            log_fn=logging.getLogger("manticore.label").info,
        )
    elif args.command == "verify-players":
        _setup_logging(paths)
        return _verify_players(paths)
    elif args.command == "stats":
        from manticore.stats import report

        print(report(paths))
    elif args.command == "maintain":
        from manticore.ingest.maintenance import maintain
        from manticore.ingest.session import PlayerIndex
        from manticore.ingest.state import StateDB

        _setup_logging(paths)
        paths.ensure_dirs()
        with StateDB(paths.state_db) as state:
            result = maintain(paths, state, PlayerIndex(load_players(paths=paths)))
        print(result.describe())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
