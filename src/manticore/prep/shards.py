"""Stored PGN -> training shards, split by time.

Layout: ``data/shards/{split}/{source}/{YYYY-MM}/shard-00000.npz`` plus
``data/shards/manifest.json``. Here ``source`` is a shard source, the unit used for
sampling weights and per-source metrics:

  elite         any game with an elite player, and everything fetched from their accounts
  lichess_dump  filtered lichess database games
  lichess_top   games of the lichess leaderboard players
  local_otb     imported PGNs (over the board)
  local_online  imported PGNs from files named like ``*online*``

Splits are by month, per shard source: its newest month is ``test``, the month before (the
newest earlier month that has games) is ``val``, everything older is ``train``. A test or
val split smaller than ``data.min_split_games`` games extends to the next older month. A game lives
in exactly one month directory, so it can only ever be in one split. When a newer month
arrives, whole month directories move from test to val to train.

A shard holds the record fields of :data:`manticore.prep.encode.RECORD_DTYPE` as separate
columns (they compress far better than packed rows), the positions of each game kept in ply
order, ``game_offsets`` (G + 1 start indices) and ``game_hash`` (G x 20 bytes). Game order
inside a shard is shuffled.

Prep is incremental: games already in a shard are skipped, shards holding games that have
since left the state DB are rewritten without them.
"""

from __future__ import annotations

import hashlib
import json
import logging
import multiprocessing
import os
import re
import shutil
import time
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path

import chess
import numpy as np

from manticore.config import Config, Player, config_hash
from manticore.ingest.game import RESULTS, IngestGame, parse_headers, parse_movetext, split_pgn
from manticore.ingest.local_pgn import is_online, iter_raw_games
from manticore.ingest.session import PlayerIndex
from manticore.ingest.state import StateDB, utc_now
from manticore.paths import SPLITS, Paths
from manticore.prep.encode import RECORD_DTYPE, encode_game

log = logging.getLogger(__name__)

FORMAT_VERSION = 1
SHARD_SOURCES = ("lichess_dump", "lichess_top", "elite", "local_otb", "local_online")
# Record ``source`` ids; 0 is left for synthetic or unknown data.
SOURCE_IDS = {name: i + 1 for i, name in enumerate(SHARD_SOURCES)}
ELITE_SOURCES = frozenset({"chesscom", "lichess_elite"})
_HASH_RE = re.compile(rb'\[ManticoreHash "([0-9a-f]{40})"\]')
_SHARD_RE = re.compile(r"^shard-(\d{5})\.npz$")
HASH_DTYPE = np.dtype("S20")


def shard_source(source: str, partition: str, player_ids: str) -> str:
    """The shard source of a stored game, from its state DB row."""
    if player_ids or source in ELITE_SOURCES:
        return "elite"
    if source in ("lichess_dump", "lichess_top"):
        return source
    if source == "local":
        return "local_online" if "online" in partition.lower() else "local_otb"
    raise ValueError(f"no shard source for ingest source {source!r}")


def assign_splits(
    months: Mapping[str, Mapping[str, int]], min_games: int = 0
) -> dict[str, dict[str, str]]:
    """``{source: {month: split}}`` from games per month of each source.

    The newest month is test and the one before is val, everything older is train. A split
    that would hold fewer than ``min_games`` games takes in the next older month too, so a
    few stray late games can't end up as a whole test set.
    """
    out: dict[str, dict[str, str]] = {}
    for source, counts in months.items():
        ordered = sorted(counts, reverse=True)
        splits = {m: "train" for m in ordered}
        i = 0
        for split in ("test", "val"):
            games = 0
            while i < len(ordered) and (games == 0 or games < min_games):
                splits[ordered[i]] = split
                games += counts[ordered[i]]
                i += 1
        out[source] = splits
    return out


@dataclass
class Shard:
    """One loaded shard: records in game order, per-game offsets and hashes."""

    records: np.ndarray
    offsets: np.ndarray
    hashes: np.ndarray

    @property
    def games(self) -> int:
        return len(self.hashes)


def save_shard(path: Path, records: np.ndarray, offsets: np.ndarray, hashes: np.ndarray) -> None:
    """Write a shard atomically (temp file + rename)."""
    if len(offsets) != len(hashes) + 1 or offsets[-1] != len(records):
        raise ValueError("game offsets do not match the records")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    columns = {name: np.ascontiguousarray(records[name]) for name in RECORD_DTYPE.names}
    np.savez_compressed(
        tmp,
        **columns,
        game_offsets=offsets.astype(np.uint32),
        game_hash=hashes.astype(HASH_DTYPE),
        format=np.array(FORMAT_VERSION, dtype=np.uint16),
    )
    os.replace(tmp, path)


def load_shard(path: Path) -> Shard:
    with np.load(path) as data:
        offsets = data["game_offsets"].astype(np.int64)
        records = np.zeros(int(offsets[-1]), dtype=RECORD_DTYPE)
        for name in RECORD_DTYPE.names:
            records[name] = data[name]
        return Shard(records, offsets, data["game_hash"])


def load_shard_hashes(path: Path) -> np.ndarray:
    with np.load(path) as data:
        return data["game_hash"]


def stable_seed(*parts: object) -> int:
    """A 64-bit seed derived from any values, the same in every process."""
    digest = hashlib.sha1("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "little")


@dataclass
class ShardEntry:
    """Manifest line for one shard. ``rel`` is ``{source}/{month}/shard-NNNNN.npz``."""

    split: str
    source: str
    month: str
    index: int
    positions: int
    games: int
    players: dict[str, int] = field(default_factory=dict)

    @property
    def rel(self) -> str:
        return f"{self.source}/{self.month}/shard-{self.index:05d}.npz"

    def path(self, paths: Paths) -> Path:
        return paths.shard_path(self.split, self.source, self.month, self.index)


def _entry_for(path: Path, split: str, source: str, month: str, index: int) -> ShardEntry:
    with np.load(path) as data:
        players = np.bincount(data["player"].astype(np.int64))
        positions = int(data["game_offsets"][-1])
        games = len(data["game_hash"])
    counts = {str(i): int(n) for i, n in enumerate(players) if i and n}
    return ShardEntry(split, source, month, index, positions, games, counts)


class ShardWriter:
    """Collects encoded games and writes shards of about ``shard_size`` positions."""

    def __init__(
        self,
        paths: Paths,
        split: str,
        source: str,
        month: str,
        start_index: int,
        shard_size: int,
        seed: int,
    ) -> None:
        self.paths = paths
        self.split, self.source, self.month = split, source, month
        self.index = start_index
        self.shard_size = shard_size
        self.seed = seed
        self.games: list[tuple[bytes, np.ndarray]] = []
        self.pending = 0
        self.written: list[ShardEntry] = []

    def add(self, game_hash: bytes, records: np.ndarray) -> None:
        self.games.append((game_hash, records))
        self.pending += len(records)
        if self.pending >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self.games:
            return
        rng = np.random.default_rng(stable_seed(self.seed, self.source, self.month, self.index))
        order = rng.permutation(len(self.games))
        games = [self.games[i] for i in order]
        lengths = np.array([len(r) for _, r in games], dtype=np.int64)
        offsets = np.zeros(len(games) + 1, dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])
        records = np.concatenate([r for _, r in games])
        hashes = np.array([h for h, _ in games], dtype=HASH_DTYPE)
        path = self.paths.shard_path(self.split, self.source, self.month, self.index)
        save_shard(path, records, offsets, hashes)
        self.written.append(_entry_for(path, self.split, self.source, self.month, self.index))
        self.index += 1
        self.games.clear()
        self.pending = 0


def _platform(source: str, partition: str, headers: dict[str, str]) -> str:
    """The platform the ingester gave a stored game, needed to attribute elite players."""
    if source == "chesscom":
        return "chesscom"
    if source.startswith("lichess"):
        return "lichess"
    return "online" if "online" in partition.lower() or is_online(headers) else "otb"


def _rating(value: str | None) -> int | None:
    return int(value) if value and value.isdigit() else None


def encode_stored_game(
    text: str,
    *,
    source_id: int,
    sides: tuple[int, int] = (0, 0),
) -> np.ndarray:
    """Records for one stored PGN game. Raises ValueError on a bad result or move."""
    headers, movetext = split_pgn(text)
    result = headers.get("Result", "*")
    if result not in RESULTS:
        raise ValueError(f"unfinished game (result {result!r})")
    fen = headers.get("FEN") if headers.get("SetUp") == "1" else None
    parsed = parse_movetext(movetext, fen)
    return encode_game(
        parsed.moves,
        result,
        board=chess.Board(fen) if fen else None,
        players=sides,
        ratings=(_rating(headers.get("WhiteElo")), _rating(headers.get("BlackElo"))),
        source=source_id,
    )


def elite_sides(
    text: str, source: str, partition: str, index: PlayerIndex, numbers: dict[str, int]
) -> tuple[int, int]:
    """(white, black) player indices of a stored game; 0 for non-elite sides."""
    headers = parse_headers(text.split("\n\n", 1)[0])
    game = IngestGame(
        source=source,
        platform=_platform(source, partition, headers),
        game_id="",
        white=headers.get("White", ""),
        black=headers.get("Black", ""),
        result=headers.get("Result", "*"),
        date=headers.get("Date", "").replace(".", "-"),
        rated=True,
        headers=headers,
    )
    white = index.side_id(game, "White")
    black = index.side_id(game, "Black")
    return numbers.get(white or "", 0), numbers.get(black or "", 0)


@dataclass
class PrepTask:
    split: str
    source: str
    month: str
    start_index: int
    # (stored PGN path relative to data/raw, hashes wanted from it, elite flag per hash)
    files: list[tuple[str, np.ndarray, np.ndarray]]

    @property
    def games(self) -> int:
        return sum(len(h) for _, h, _ in self.files)


@dataclass
class TaskResult:
    entries: list[ShardEntry]
    games: int = 0
    errors: Counter[str] = field(default_factory=Counter)
    missing: int = 0
    unattributed: int = 0


_WORKER: dict[str, object] = {}


def _init_worker(root: str, players: list[Player], shard_size: int, seed: int) -> None:
    _WORKER.update(
        paths=Paths(Path(root)),
        index=PlayerIndex(players),
        numbers={p.player_id: p.index for p in players},
        shard_size=shard_size,
        seed=seed,
    )


def run_task(task: PrepTask) -> TaskResult:
    """Encode the wanted games of one source/month into new shards."""
    paths: Paths = _WORKER["paths"]  # type: ignore[assignment]
    index: PlayerIndex = _WORKER["index"]  # type: ignore[assignment]
    numbers: dict[str, int] = _WORKER["numbers"]  # type: ignore[assignment]
    writer = ShardWriter(
        paths,
        task.split,
        task.source,
        task.month,
        task.start_index,
        int(_WORKER["shard_size"]),  # type: ignore[call-overload]
        int(_WORKER["seed"]),  # type: ignore[call-overload]
    )
    result = TaskResult(entries=[])
    seen: set[bytes] = set()
    source_id = SOURCE_IDS[task.source]
    for rel, hashes, elite in task.files:
        # numpy drops trailing zero bytes when handing out S20 values, so pad them back.
        wanted = {
            h.ljust(20, b"\0"): e for h, e in zip(hashes.tolist(), elite.tolist(), strict=True)
        }
        ingest_source, partition = rel.split("/")[:2]
        path = paths.raw / rel
        if not path.is_file():
            result.missing += len(wanted)
            continue
        found = 0
        for raw in iter_raw_games(path):
            match = _HASH_RE.search(raw)
            if not match:
                continue
            game_hash = bytes.fromhex(match.group(1).decode())
            if game_hash in seen or game_hash not in wanted:
                continue
            seen.add(game_hash)
            found += 1
            text = raw.decode("utf-8", "replace")
            sides = (0, 0)
            if wanted[game_hash]:
                sides = elite_sides(text, ingest_source, partition, index, numbers)
                if sides == (0, 0):
                    result.unattributed += 1
            try:
                records = encode_stored_game(text, source_id=source_id, sides=sides)
            except ValueError as exc:
                result.errors[type(exc).__name__ + ": " + str(exc)[:60]] += 1
                continue
            if len(records):
                writer.add(game_hash, records)
                result.games += 1
        result.missing += len(wanted) - found
    writer.flush()
    result.entries = writer.written
    return result


@dataclass
class PrepSummary:
    added_games: int = 0
    added_positions: int = 0
    new_shards: int = 0
    moved_months: int = 0
    pruned_games: int = 0
    missing_games: int = 0
    unattributed: int = 0
    errors: Counter[str] = field(default_factory=Counter)
    seconds: float = 0.0
    totals: dict[str, dict[str, int]] = field(default_factory=dict)

    def describe(self) -> str:
        lines = [
            f"prep: added {self.added_games:,} games / {self.added_positions:,} positions in "
            f"{self.new_shards:,} new shards ({self.seconds:.0f}s); moved {self.moved_months} "
            f"month dirs, pruned {self.pruned_games:,} games, {self.missing_games:,} games "
            f"missing from raw files, {sum(self.errors.values()):,} unreadable",
        ]
        if self.unattributed:
            lines.append(f"  {self.unattributed:,} elite games where no side matched a player")
        for split in SPLITS:
            t = self.totals.get(split, {})
            lines.append(
                f"  {split:<5} {t.get('positions', 0):>13,} positions  {t.get('games', 0):>11,} "
                f"games  {t.get('shards', 0):>6,} shards"
            )
        for reason, n in self.errors.most_common(5):
            lines.append(f"  error x{n}: {reason}")
        return "\n".join(lines)


@dataclass
class _DbGames:
    """The state DB's game index as arrays, one row per game."""

    hashes: np.ndarray
    source: np.ndarray
    month: np.ndarray
    path: np.ndarray
    elite: np.ndarray
    sources: list[str]
    months: list[str]
    paths: list[str]


def _read_db(state: StateDB) -> _DbGames:
    hashes, source, month, path, elite = [], [], [], [], []
    codes: dict[tuple[str, ...], dict[str, int]] = {}

    def code(kind: tuple[str, ...], value: str) -> int:
        table = codes.setdefault(kind, {})
        return table.setdefault(value, len(table))

    cursor = state.conn.execute("SELECT hash, source, path, player_ids, date FROM games")
    while rows := cursor.fetchmany(100_000):
        for game_hash, ingest_source, rel, player_ids, date in rows:
            partition = rel.split("/")[1] if "/" in rel else ""
            hashes.append(bytes.fromhex(game_hash))
            source.append(code(("s",), shard_source(ingest_source, partition, player_ids)))
            month.append(code(("m",), date[:7]))
            path.append(code(("p",), rel))
            elite.append(bool(player_ids))

    def names(kind: str) -> list[str]:
        table = codes.get((kind,), {})
        return sorted(table, key=table.__getitem__)

    return _DbGames(
        hashes=np.array(hashes, dtype=HASH_DTYPE),
        source=np.array(source, dtype=np.int32),
        month=np.array(month, dtype=np.int32),
        path=np.array(path, dtype=np.int32),
        elite=np.array(elite, dtype=bool),
        sources=names("s"),
        months=names("m"),
        paths=names("p"),
    )


def scan_shards(paths: Paths) -> list[tuple[str, str, str, int]]:
    """(split, source, month, index) of every shard file on disk."""
    found = []
    for split in SPLITS:
        base = paths.shards / split
        if not base.is_dir():
            continue
        for path in sorted(base.glob("*/*/shard-*.npz")):
            match = _SHARD_RE.match(path.name)
            if match:
                found.append((split, path.parent.parent.name, path.parent.name, int(match[1])))
    return found


def load_manifest(paths: Paths) -> dict:
    """The shard manifest, or an empty one if prep has not run yet."""
    try:
        return json.loads(paths.shard_manifest.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"shards": []}


def manifest_entries(manifest: dict) -> list[ShardEntry]:
    return [ShardEntry(**item) for item in manifest.get("shards", [])]


def manifest_hash(manifest: dict) -> str:
    """Short hash identifying the shard set a model was trained on."""
    blob = json.dumps(manifest.get("shards", []), sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def _move_months(paths: Paths, entries: list[ShardEntry], splits: dict[str, dict[str, str]]) -> int:
    """Move month directories whose split changed; returns how many moved."""
    moved = 0
    for source, month in sorted({(e.source, e.month) for e in entries}):
        current = {e.split for e in entries if e.source == source and e.month == month}
        target = splits.get(source, {}).get(month)
        if target is None:
            continue
        for split in current - {target}:
            src = paths.shard_dir(split, source, month)
            dst = paths.shard_dir(target, source, month)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                for item in src.iterdir():
                    os.replace(item, dst / item.name)
                src.rmdir()
            else:
                os.replace(src, dst)
            moved += 1
        for e in entries:
            if e.source == source and e.month == month:
                e.split = target
    return moved


def _prune(paths: Paths, entry: ShardEntry, keep_hashes: np.ndarray) -> int:
    """Rewrite a shard without the games not in ``keep_hashes``; returns games dropped."""
    path = entry.path(paths)
    shard = load_shard(path)
    keep = np.isin(shard.hashes, keep_hashes)
    dropped = int((~keep).sum())
    if not dropped:
        return 0
    if not keep.any():
        path.unlink()
        entry.positions = entry.games = 0
        return dropped
    pieces = [shard.records[shard.offsets[i] : shard.offsets[i + 1]] for i in np.flatnonzero(keep)]
    lengths = np.array([len(p) for p in pieces], dtype=np.int64)
    offsets = np.zeros(len(pieces) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    save_shard(path, np.concatenate(pieces), offsets, shard.hashes[keep])
    fresh = _entry_for(path, entry.split, entry.source, entry.month, entry.index)
    entry.positions, entry.games, entry.players = fresh.positions, fresh.games, fresh.players
    return dropped


def _write_manifest(
    paths: Paths,
    cfg: Config,
    players: list[Player],
    entries: list[ShardEntry],
    splits: dict[str, dict[str, str]],
) -> dict:
    names = {str(p.index): p.player_id for p in players}
    totals: dict[str, dict[str, int]] = {}
    sources: dict[str, dict[str, dict]] = defaultdict(dict)
    player_totals: Counter[str] = Counter()
    for e in entries:
        t = totals.setdefault(e.split, {"positions": 0, "games": 0, "shards": 0})
        t["positions"] += e.positions
        t["games"] += e.games
        t["shards"] += 1
        s = sources[e.source].setdefault(
            e.split, {"positions": 0, "games": 0, "shards": 0, "months": []}
        )
        s["positions"] += e.positions
        s["games"] += e.games
        s["shards"] += 1
        if e.month not in s["months"]:
            s["months"].append(e.month)
        for idx, n in e.players.items():
            player_totals[names.get(idx, f"index_{idx}")] += n
    for by_split in sources.values():
        for s in by_split.values():
            months = sorted(s.pop("months"))
            s["first_month"], s["last_month"], s["month_count"] = months[0], months[-1], len(months)
    months = sorted({e.month for e in entries})
    manifest = {
        "format": FORMAT_VERSION,
        "updated_at": utc_now(),
        "config_hash": config_hash(cfg, "data"),
        "date_range": [months[0], months[-1]] if months else None,
        "totals": totals,
        "sources": dict(sources),
        "players": dict(sorted(player_totals.items())),
        "splits": {
            source: {
                "test": sorted(m for m, s in by_month.items() if s == "test"),
                "val": sorted(m for m, s in by_month.items() if s == "val"),
            }
            for source, by_month in sorted(splits.items())
        },
        "shards": [asdict(e) for e in sorted(entries, key=lambda e: (e.split, e.rel))],
    }
    paths.shards.mkdir(parents=True, exist_ok=True)
    tmp = paths.shard_manifest.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    os.replace(tmp, paths.shard_manifest)
    return manifest


def _plan_tasks(
    db: _DbGames,
    new: np.ndarray,
    splits: dict[str, dict[str, str]],
    next_index: dict[tuple[str, str], int],
) -> list[PrepTask]:
    order = np.lexsort((db.path[new], db.month[new], db.source[new]))
    rows = np.flatnonzero(new)[order]
    tasks: list[PrepTask] = []
    if not len(rows):
        return tasks
    keys = np.stack([db.source[rows], db.month[rows]], axis=1)
    bounds = np.flatnonzero(np.any(np.diff(keys, axis=0) != 0, axis=1)) + 1
    for group in np.split(rows, bounds):
        source = db.sources[db.source[group[0]]]
        month = db.months[db.month[group[0]]]
        files = []
        path_codes = db.path[group]
        cuts = np.flatnonzero(np.diff(path_codes)) + 1
        for part in np.split(group, cuts):
            files.append((db.paths[db.path[part[0]]], db.hashes[part], db.elite[part]))
        tasks.append(
            PrepTask(
                split=splits[source][month],
                source=source,
                month=month,
                start_index=next_index.get((source, month), 0),
                files=files,
            )
        )
    return tasks


def _run_tasks(tasks: list[PrepTask], workers: int, init: tuple) -> Iterator[TaskResult]:
    """Run tasks in a spawn process pool, or in this process when ``workers`` is 1."""
    if workers == 1:
        _init_worker(*init)
        for task in tasks:
            yield run_task(task)
        return
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        workers, mp_context=ctx, initializer=_init_worker, initargs=init
    ) as pool:
        futures = [pool.submit(run_task, t) for t in tasks]
        for future in as_completed(futures):
            yield future.result()


def run_prep(
    cfg: Config,
    paths: Paths,
    players: list[Player],
    *,
    rebuild: bool = False,
    workers: int = 0,
) -> PrepSummary:
    """Bring the shards in line with the state DB and rewrite the manifest."""
    started = time.monotonic()
    summary = PrepSummary()
    if rebuild:
        for split in SPLITS:
            shutil.rmtree(paths.shards / split, ignore_errors=True)
        paths.shard_manifest.unlink(missing_ok=True)

    with StateDB(paths.state_db) as state:
        db = _read_db(state)
    log.info("state DB: %s games", f"{len(db.hashes):,}")
    months_by_source: dict[str, dict[str, int]] = defaultdict(dict)
    if len(db.hashes):
        pairs, counts = np.unique(
            np.stack([db.source, db.month], axis=1), axis=0, return_counts=True
        )
        for (s, m), n in zip(pairs.tolist(), counts.tolist(), strict=True):
            months_by_source[db.sources[s]][db.months[m]] = n
    splits = assign_splits(months_by_source, cfg.data.min_split_games)

    known = {e.rel: e for e in manifest_entries(load_manifest(paths))}
    entries: list[ShardEntry] = []
    for split, source, month, index in scan_shards(paths):
        rel = f"{source}/{month}/shard-{index:05d}.npz"
        entry = known.get(rel)
        if entry is None or entry.split != split:
            entry = _entry_for(
                paths.shard_path(split, source, month, index), split, source, month, index
            )
        entries.append(entry)
    summary.moved_months = _move_months(paths, entries, splits)

    sharded = [load_shard_hashes(e.path(paths)) for e in entries]
    if sharded:
        alive = np.isin(np.concatenate(sharded), db.hashes)
        cuts = np.cumsum([len(h) for h in sharded])[:-1]
        for i, ok in enumerate(np.split(alive, cuts)):
            if not ok.all():
                summary.pruned_games += _prune(paths, entries[i], db.hashes)
                sharded[i] = sharded[i][ok]
    entries = [e for e in entries if e.games]
    done = np.concatenate(sharded) if sharded else np.zeros(0, dtype=HASH_DTYPE)
    new = ~np.isin(db.hashes, done)

    next_index: dict[tuple[str, str], int] = {}
    for e in entries:
        key = (e.source, e.month)
        next_index[key] = max(next_index.get(key, 0), e.index + 1)
    tasks = _plan_tasks(db, new, splits, next_index)
    tasks.sort(key=lambda t: t.games, reverse=True)
    log.info("prep: %s new games in %s source/months", f"{int(new.sum()):,}", len(tasks))

    if tasks:
        workers = workers or max(1, min(len(tasks), (os.cpu_count() or 2) - 1))
        init = (str(paths.root), players, cfg.data.shard_size, cfg.seed)
        for done_tasks, result in enumerate(_run_tasks(tasks, workers, init), start=1):
            entries.extend(result.entries)
            summary.added_games += result.games
            summary.added_positions += sum(e.positions for e in result.entries)
            summary.new_shards += len(result.entries)
            summary.missing_games += result.missing
            summary.unattributed += result.unattributed
            summary.errors.update(result.errors)
            if done_tasks % 100 == 0 or done_tasks == len(tasks):
                log.info(
                    "prep: %d/%d tasks, %s positions so far",
                    done_tasks,
                    len(tasks),
                    f"{summary.added_positions:,}",
                )

    manifest = _write_manifest(paths, cfg, players, entries, splits)
    summary.totals = manifest["totals"]
    summary.seconds = time.monotonic() - started
    return summary
