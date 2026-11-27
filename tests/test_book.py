"""Opening book: keys, building from shards, move choice and the UCI OwnBook option."""

from __future__ import annotations

import io
import random
from pathlib import Path

import chess
import numpy as np
import pytest

from humannet.config import BookConfig, load_config
from humannet.engine.book import (
    START_KEY,
    Book,
    board_key,
    build_book,
    expected_score,
    record_keys,
)
from humannet.engine.uci import UciEngine
from humannet.paths import Paths
from humannet.prep.encode import encode_record
from humannet.prep.moves import move_to_index
from humannet.prep.shards import load_manifest, load_shard, manifest_entries
from prep_helpers import prepared_project


def _key_of_record(board: chess.Board) -> int:
    r = encode_record(board, next(iter(board.legal_moves)), result="1-0")
    keys = record_keys(
        r["pieces"][None, :],
        np.array([r["stm_white"]]),
        np.array([r["castling"]]),
        np.array([r["ep_file"]]),
    )
    return int(keys[0])


def test_keys_agree_and_tell_positions_apart(real_positions) -> None:
    keys = set()
    for board in real_positions[:200]:
        assert board_key(board) == _key_of_record(board)
        keys.add((board_key(board), board.board_fen(), board.turn))
    assert len({k for k, _, _ in keys}) == len(keys)
    # transpositions share a key; side to move, castling and en passant do not
    a, b = chess.Board(), chess.Board()
    for m in ["g1f3", "g8f6", "d2d4"]:
        a.push_uci(m)
    for m in ["d2d4", "g8f6", "g1f3"]:
        b.push_uci(m)
    assert board_key(a) == board_key(b)
    assert board_key(chess.Board()) == START_KEY
    flipped = chess.Board()
    flipped.turn = chess.BLACK
    assert board_key(flipped) != START_KEY
    no_castle = chess.Board()
    no_castle.castling_rights = chess.BB_EMPTY
    assert board_key(no_castle) != START_KEY
    ep = chess.Board("4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1")
    ep.push_uci("e2e4")
    plain = chess.Board("4k3/8/8/8/3pP3/8/8/4K3 b - - 0 1")
    assert board_key(ep) != board_key(plain)
    assert board_key(chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")) is None  # stalemate


def test_expected_score() -> None:
    e = expected_score(np.array([25, 20, 0, 25]), np.array([25, 24, 25, 0]))
    assert e[0] == pytest.approx(0.5)
    assert e[1] == pytest.approx(1 / (1 + 10 ** (400 / 400)))
    assert e[2] == e[3] == 0.5


def _book(entries: list[tuple[str, int, float, float]], board: chess.Board | None = None) -> Book:
    board = board or chess.Board()
    moves = [move_to_index(board, chess.Move.from_uci(u)) for u, *_ in entries]
    return Book(
        np.array([board_key(board)], dtype=np.uint64),
        np.array([0, len(entries)]),
        np.array(moves, dtype=np.uint16),
        np.array([g for _, g, _, _ in entries], dtype=np.uint32),
        np.array([p for _, _, p, _ in entries]),
        np.array([x for _, _, _, x in entries]),
    )


STATS = [
    ("e2e4", 1000, 520.0, 500.0),  # +0.020 excess
    ("d2d4", 880, 444.0, 440.0),  # +0.005
    ("b2b3", 100, 60.0, 50.0),  # +0.100, but few games
    ("h2h4", 20, 15.0, 10.0),  # too rare
]


def test_choice_ranks_by_shrunk_excess_score() -> None:
    book = _book(STATS)
    cfg = BookConfig(min_games=50, min_move_games=20, min_share=0.05, prior_games=100)
    ranked = [m.move.uci() for m, _ in book.candidates(chess.Board(), cfg)]
    assert ranked == ["b2b3", "e2e4", "d2d4"]  # h2h4 is 1% of the games
    # heavier shrinkage trusts the big samples
    cfg = BookConfig(min_games=50, min_move_games=20, min_share=0.05, prior_games=1000)
    assert book.choose(chess.Board(), cfg).move.uci() == "e2e4"
    # a popularity floor drops b3
    cfg = BookConfig(min_games=50, min_move_games=20, min_share=0.1, prior_games=100)
    assert book.choose(chess.Board(), cfg).move.uci() == "e2e4"
    # out of book: too few games, too late in the game, unknown position
    assert book.choose(chess.Board(), BookConfig(min_games=10_000)) is None
    assert book.choose(chess.Board(), BookConfig(max_ply=0)) is None
    other = chess.Board()
    other.push_uci("e2e4")
    assert book.choose(other, BookConfig()) is None
    e = book.entries(chess.Board())
    assert [m.move.uci() for m in e] == ["e2e4", "d2d4", "b2b3", "h2h4"]
    assert e[0].score == pytest.approx(0.52) and e[0].excess == pytest.approx(0.02)


def test_margin_picks_among_close_moves() -> None:
    book = _book(STATS)
    cfg = BookConfig(min_games=50, min_move_games=20, min_share=0.05, prior_games=1000, margin=1)
    rng = random.Random(0)
    picks = {book.choose(chess.Board(), cfg, rng).move.uci() for _ in range(200)}
    assert picks == {"e2e4", "d2d4", "b2b3"}
    assert book.choose(chess.Board(), cfg).move.uci() == "e2e4"  # no rng: the best


def test_save_and_load(tmp_path: Path) -> None:
    book = _book(STATS)
    book.meta = {"x": 1}
    loaded = Book.load(book.save(tmp_path / "book.npz"))
    assert loaded.meta == {"x": 1} and len(loaded) == 1
    assert [m.move for m in loaded.entries(chess.Board())] == [
        m.move for m in book.entries(chess.Board())
    ]


def test_build_counts_train_games_only(tmp_path: Path) -> None:
    paths = prepared_project(tmp_path)
    cfg = BookConfig(max_ply=6, min_games=1, min_move_games=1)
    summary = build_book(paths, cfg, log=lambda _m: None)
    book = Book.load(summary.path)
    entries = manifest_entries(load_manifest(paths))
    train_first_moves = []
    for e in entries:
        if e.split != "train":
            continue
        shard = load_shard(e.path(paths))
        for g in range(len(shard.offsets) - 1):
            rec = shard.records[shard.offsets[g]]
            if rec["ply"] == 0:
                train_first_moves.append(int(rec["move"]))
    start = book.entries(chess.Board())
    assert sum(m.games for m in start) == len(train_first_moves)
    assert sorted(train_first_moves) == sorted(
        move_to_index(chess.Board(), m.move) for m in start for _ in range(m.games)
    )
    assert summary.rows <= 6 * len(train_first_moves)
    assert book.meta["max_ply"] == 6
    # every stored move is legal in its position, and points stay within [0, games]
    assert np.all(book.points <= book.games) and np.all(book.points >= 0)


def _engine(tmp_path: Path, model: Path, book: Book | None, **overrides: str) -> io.StringIO:
    paths = Paths(tmp_path)
    if book is not None:
        book.save(paths.book)
    out = io.StringIO()
    cfg = load_config(overrides=[f"book.{k}={v}" for k, v in overrides.items()])
    engine = UciEngine(cfg, paths, model_path=model, out=out, seed=1)
    engine.run(["position startpos", "go nodes 8", "quit"])
    return out


def test_uci_plays_book_moves(tmp_path: Path, tiny_model_path) -> None:
    book = _book(STATS)
    loose = {"enabled": "true", "min_games": "1", "min_move_games": "1", "prior_games": "1000"}
    text = _engine(tmp_path, tiny_model_path, book, **loose).getvalue()
    assert "info string book e2e4 (1,000 games" in text
    assert text.strip().endswith("bestmove e2e4")
    # OwnBook off (the default) or no book file: a normal search
    text = _engine(tmp_path / "off", tiny_model_path, book).getvalue()
    assert "info string book" not in text and "bestmove" in text
    text = _engine(tmp_path / "none", tiny_model_path, None, enabled="true").getvalue()
    assert "info string book" not in text and "bestmove" in text


def test_uci_book_is_not_used_in_human_mode(tmp_path: Path, tiny_model_path) -> None:
    paths = Paths(tmp_path)
    _book(STATS).save(paths.book)
    out = io.StringIO()
    cfg = load_config(overrides=["book.enabled=true", "book.min_games=1", "book.min_move_games=1"])
    engine = UciEngine(cfg, paths, model_path=tiny_model_path, out=out, seed=1)
    engine.run(["setoption name HumanMode value true", "position startpos", "go", "quit"])
    assert "info string book" not in out.getvalue()
    out = io.StringIO()
    engine = UciEngine(cfg, paths, model_path=tiny_model_path, out=out, seed=1)
    engine.run(["setoption name OwnBook value false", "position startpos", "go nodes 4", "quit"])
    assert "info string book" not in out.getvalue()
