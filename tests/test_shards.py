"""Shard building: grouping, time splits, incremental prep, pruning and split leakage."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pytest

from manticore.ingest.local_pgn import game_from_local_pgn
from manticore.ingest.pgn_store import PgnStore, format_pgn
from manticore.ingest.state import GameRow, StateDB, utc_now
from manticore.paths import SPLITS, Paths
from manticore.prep.encode import RECORD_DTYPE, record_to_board
from manticore.prep.moves import index_to_move
from manticore.prep.shards import (
    SOURCE_IDS,
    assign_splits,
    load_manifest,
    load_shard,
    manifest_entries,
    save_shard,
    scan_shards,
    shard_source,
)
from prep_helpers import GAMES, build_corpus, prep_corpus


def prep(paths: Paths):
    return prep_corpus(paths)


def hashes_by_split(paths: Paths) -> dict[str, set[bytes]]:
    found: dict[str, set[bytes]] = defaultdict(set)
    for split, source, month, index in scan_shards(paths):
        shard = load_shard(paths.shard_path(split, source, month, index))
        found[split].update(h.ljust(20, b"\0") for h in shard.hashes.tolist())
    return found


def test_shard_source_rules() -> None:
    assert shard_source("chesscom", "hikaru", "") == "elite"
    assert shard_source("lichess_elite", "carlsen", "carlsen") == "elite"
    assert shard_source("lichess_dump", "all", "") == "lichess_dump"
    assert shard_source("lichess_dump", "all", "carlsen") == "elite"
    assert shard_source("lichess_top", "someone", "") == "lichess_top"
    assert shard_source("local", "lumbras_online", "") == "local_online"
    assert shard_source("local", "lumbras_otb", "") == "local_otb"
    assert shard_source("local", "lumbras_otb", "nakamura") == "elite"
    with pytest.raises(ValueError):
        shard_source("twitter", "x", "")


def test_assign_splits_uses_newest_months_per_source() -> None:
    splits = assign_splits({"a": {"2026-01": 5, "2026-03": 9, "2025-12": 4}, "b": {"2020-05": 1}})
    assert splits["a"] == {"2025-12": "train", "2026-01": "val", "2026-03": "test"}
    assert splits["b"] == {"2020-05": "test"}


def test_small_trailing_months_join_the_split() -> None:
    counts = {"2026-01": 2, "2025-11": 300, "2025-10": 150, "2025-09": 120, "2025-08": 500}
    splits = assign_splits({"x": counts}, min_games=200)["x"]
    assert splits == {
        "2026-01": "test",
        "2025-11": "test",
        "2025-10": "val",
        "2025-09": "val",
        "2025-08": "train",
    }


def test_save_and_load_shard_round_trip(tmp_path) -> None:
    records = np.zeros(5, dtype=RECORD_DTYPE)
    records["move"] = [1, 2, 3, 4, 5]
    records["pieces"][:, 3] = 7
    offsets = np.array([0, 2, 5])
    hashes = np.array([b"\x01" * 20, b"\x02" * 19 + b"\x00"], dtype="S20")
    path = tmp_path / "s" / "shard-00000.npz"
    save_shard(path, records, offsets, hashes)
    shard = load_shard(path)
    assert np.array_equal(shard.records, records)
    assert shard.offsets.tolist() == [0, 2, 5]
    assert [h.ljust(20, b"\0") for h in shard.hashes.tolist()] == [
        b"\x01" * 20,
        b"\x02" * 19 + b"\0",
    ]
    with pytest.raises(ValueError):
        save_shard(path, records, np.array([0, 2]), hashes)


def test_prep_builds_split_shards_and_manifest(project: Paths) -> None:
    corpus = build_corpus(project)
    summary = prep(project)
    total_plies = sum(g.plies for g in corpus.games)
    assert summary.added_games == len(corpus.games)
    assert summary.added_positions == total_plies
    assert summary.errors == {} and summary.missing_games == 0

    manifest = load_manifest(project)
    assert sum(t["positions"] for t in manifest["totals"].values()) == total_plies
    assert manifest["splits"]["lichess_top"] == {"test": ["2026-10"], "val": ["2026-09"]}
    assert manifest["splits"]["local_online"] == {"test": ["2026-09"], "val": ["2026-08"]}
    assert manifest["splits"]["elite"] == {"test": ["2026-10"], "val": ["2025-03"]}
    assert manifest["splits"]["local_otb"] == {"test": ["2025-01"], "val": []}
    assert set(manifest["players"]) == {"carlsen", "praggnanandhaa"}

    dirs = {(e.split, e.source, e.month) for e in manifest_entries(manifest)}
    assert ("train", "lichess_top", "2026-07") in dirs
    assert ("train", "lichess_top", "2026-08") in dirs
    assert ("test", "elite", "2026-10") in dirs
    for entry in manifest_entries(manifest):
        shard = load_shard(entry.path(project))
        assert len(shard.records) == entry.positions and shard.games == entry.games
        assert (shard.records["source"] == SOURCE_IDS[entry.source]).all()
        for rec in shard.records[:: max(1, len(shard.records) // 25)]:
            board = record_to_board(rec)
            assert board.is_legal(index_to_move(board, int(rec["move"])))


def test_elite_moves_carry_the_player_index(project: Paths) -> None:
    build_corpus(project)
    prep(project)
    entries = {
        (e.split, e.month): e
        for e in manifest_entries(load_manifest(project))
        if e.source == "elite"
    }
    white_game = load_shard(entries[("train", "2025-02")].path(project)).records
    black_game = load_shard(entries[("val", "2025-03")].path(project)).records
    # Carlsen (index 1) had white in February and black in March.
    assert set(white_game["player"][white_game["stm_white"] == 1]) == {1}
    assert set(white_game["player"][white_game["stm_white"] == 0]) == {0}
    assert set(black_game["player"][black_game["stm_white"] == 0]) == {1}
    assert set(black_game["player"][black_game["stm_white"] == 1]) == {0}


def test_prep_is_incremental_and_rolls_months_forward(project: Paths) -> None:
    corpus = build_corpus(project)
    prep(project)
    before = hashes_by_split(project)
    assert prep(project).added_games == 0

    corpus.store(GAMES[-1], source="lichess_top", partition="someone", date="2026-11-02")
    summary = prep(project)
    assert summary.added_games == 1
    assert summary.moved_months == 2
    splits = load_manifest(project)["splits"]["lichess_top"]
    assert splits == {"test": ["2026-11"], "val": ["2026-10"]}
    dirs = {(s, src, m) for s, src, m, _ in scan_shards(project) if src == "lichess_top"}
    assert ("train", "lichess_top", "2026-09") in dirs
    assert ("val", "lichess_top", "2026-10") in dirs
    after = hashes_by_split(project)
    assert sum(map(len, after.values())) == sum(map(len, before.values())) + 1


def test_no_game_hash_appears_in_two_splits(project: Paths) -> None:
    corpus = build_corpus(project)
    prep(project)
    corpus.store(GAMES[-1], source="local", partition="big_online", date="2026-10-01")
    prep(project)
    found = hashes_by_split(project)
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1 :]:
            assert not found[a] & found[b], f"{a} and {b} share games"
    assert sum(map(len, found.values())) == len(corpus.games)


def test_prep_prunes_games_that_left_the_state_db(project: Paths) -> None:
    corpus = build_corpus(project)
    prep(project)
    gone = corpus.games[0]
    with StateDB(project.state_db) as state:
        state.delete_games([gone.hash])
    summary = prep(project)
    assert summary.pruned_games == 1
    remaining = set().union(*hashes_by_split(project).values())
    assert bytes.fromhex(gone.hash) not in remaining
    assert len(remaining) == len(corpus.games) - 1


def test_hash_ending_in_zero_bytes_is_still_found(project: Paths) -> None:
    game = game_from_local_pgn(GAMES[0])
    assert game is not None
    game.source, game.date = "lichess_top", "2026-05-05"
    fake_hash = "ab" * 18 + "0000"
    store = PgnStore(project)
    path = store.partition("lichess_top", "someone", "2026-05")
    store.append([(path, format_pgn(game, fake_hash))])
    row = GameRow(
        fake_hash,
        "lichess_top",
        "x",
        game.white,
        game.black,
        game.date,
        "",
        store.relative(path),
        game.plies or 0,
        utc_now(),
    )
    with StateDB(project.state_db) as state:
        state.insert_games([row])
    summary = prep(project)
    assert summary.added_games == 1 and summary.missing_games == 0
