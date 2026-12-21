"""Run one or all ingest sources with shared state, storage and HTTP plumbing."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

import httpx

from manticore.config import Config, load_env, load_players
from manticore.ingest import chesscom, lichess_api, lichess_dump, local_pgn
from manticore.ingest.filters import FilterSettings
from manticore.ingest.http import DEFAULT_LIMITER, HttpCache, HttpClient
from manticore.ingest.pgn_store import PgnStore
from manticore.ingest.session import IngestSession, IngestSummary, PlayerIndex
from manticore.ingest.state import StateDB
from manticore.paths import Paths

log = logging.getLogger(__name__)

# Elite sources go first so games involving elite players are attributed to them.
SOURCES = ("chesscom", "lichess_elite", "lichess_top", "lichess_dump")


def run_ingest(
    cfg: Config,
    paths: Paths,
    source: str = "all",
    *,
    months: list[str] | None = None,
    max_games: int | None = None,
    max_gb: float | None = None,
    transport: httpx.BaseTransport | None = None,
    sleep: Callable[[float], None] = time.sleep,
    today: date | None = None,
    files: list[tuple[Path, str]] | None = None,
) -> list[IngestSummary]:
    """Ingest ``source`` (one of SOURCES, or "all") and return a summary per source.

    ``months``, ``max_games`` and ``max_gb`` only apply to the dump. With "all", the dump
    streams only the months listed in ``ingest.dump.months``; on its own it defaults to the
    most recent complete month. "local" imports ``files`` as (path, partition) pairs, or
    every ``*.pgn`` in ``data/import`` when ``files`` is empty.
    """
    if source == "local":
        return _run_local(cfg, paths, files)
    if source != "all" and source not in SOURCES:
        raise ValueError(f"unknown source {source!r}")
    paths.ensure_dirs()
    env = load_env(paths)
    players = PlayerIndex(load_players(paths=paths))
    http = cfg.ingest.http
    DEFAULT_LIMITER.configure(
        min_interval=http.min_interval_s, backoff=http.backoff_s, backoff_max=http.backoff_max_s
    )
    today = today or datetime.now(UTC).date()

    def client(token: str | None = None) -> HttpClient:
        return HttpClient(
            env.user_agent,
            token=token,
            transport=transport,
            timeout=http.timeout_s,
            max_retries=http.max_retries,
            retry_wait=http.retry_wait_s,
            sleep=sleep,
        )

    names = SOURCES if source == "all" else (source,)
    summaries = []
    with StateDB(paths.state_db) as state, client(env.lichess_token) as lichess, client() as plain:
        store = PgnStore(paths)
        for name in names:
            min_elo = cfg.data.min_elo_dump if name == "lichess_dump" else None
            settings = FilterSettings.from_config(cfg, min_elo=min_elo)
            session = IngestSession(name, state, store, settings, players, cfg.ingest.batch_size)
            try:
                if name == "chesscom":
                    chesscom.ingest_chesscom(
                        session,
                        plain,
                        HttpCache(state, paths.http_cache),
                        players,
                        backfill_months=cfg.ingest.chesscom.backfill_months,
                        today=today,
                    )
                elif name == "lichess_elite":
                    lichess_api.ingest_lichess_elite(session, lichess, cfg, players)
                elif name == "lichess_top":
                    lichess_api.ingest_lichess_top(session, lichess, cfg, today)
                else:
                    wanted = months or cfg.ingest.dump.months
                    if not wanted and source == "lichess_dump":
                        wanted = [lichess_dump.latest_complete_month(today)]
                    cap = cfg.ingest.dump.max_games if max_games is None else max_games
                    gb = cfg.ingest.dump.max_gb if max_gb is None else max_gb
                    lichess_dump.ingest_dump(
                        session,
                        plain,
                        wanted,
                        min_elo=cfg.data.min_elo_dump,
                        max_games=cap,
                        max_bytes=int(gb * 1e9),
                    )
            except KeyboardInterrupt:
                summaries.append(session.finish())
                raise
            except Exception as exc:  # one broken source should not stop the others
                log.exception("%s failed", name)
                session.error(f"{name} stopped early: {exc!r}")
            summaries.append(session.finish())
    return summaries


def _run_local(
    cfg: Config, paths: Paths, files: list[tuple[Path, str]] | None
) -> list[IngestSummary]:
    """Import local PGN files given as (path, partition), or everything in data/import."""
    paths.ensure_dirs()
    if not files:
        files = [(path, path.stem) for path in sorted(paths.imports.glob("*.pgn"))]
        if not files:
            log.info("nothing to import in %s", paths.imports)
    players = load_players(paths=paths)
    known = {p.player_id for p in players}
    for path, partition in files:
        if partition not in known:
            log.info(
                "%s goes into folder %r, which is not a player_id; elite players inside are "
                "still recognised by FIDE id or by the names in players.yaml",
                path.name,
                partition,
            )
    local = cfg.ingest.local
    settings = replace(
        FilterSettings.from_config(cfg, min_elo=local.min_elo or None),
        require_time_control=False,
    )
    workers = local.workers or local_pgn.default_workers()
    with StateDB(paths.state_db) as state:
        session = IngestSession(
            local_pgn.SOURCE,
            state,
            PgnStore(paths),
            settings,
            PlayerIndex(players),
            cfg.ingest.batch_size,
        )
        for path, partition in files:
            local_pgn.ingest_file(session, path, partition, players, workers=workers)
        return [session.finish()]
