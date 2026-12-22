"""Shared pytest setup and fixtures.

Tests marked ``network`` hit live APIs and only run with --network.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
import struct
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import chess
import chess.pgn
import httpx
import pytest
import zstandard

from manticore.paths import Paths, get_paths

requires_benchmark = pytest.mark.skipif(
    shutil.which("node") is None
    or not get_paths().stockfish_js.is_file()
    or not get_paths().stockfish_wasm.is_file(),
    reason="optional Node.js benchmark unavailable (see README.md#benchmarks)",
)

TESTS = Path(__file__).parent
FIXTURES = TESTS / "fixtures"
# Pawns about to promote for both sides, so random play produces plenty of underpromotions.
PROMOTION_FEN = "8/PPPP4/7k/8/8/K7/4pppp/8 w - - 0 1"

PLAYERS_YAML = """
players:
  - player_id: carlsen
    index: 1
    name: Magnus Carlsen
    accounts:
      - {platform: otb, handle: "Carlsen, Magnus", verified: true}
      - {platform: fide, handle: "1503014", verified: true}
  - player_id: praggnanandhaa
    index: 4
    name: R Praggnanandhaa
    accounts:
      - {platform: chesscom, handle: rpragchess, verified: true}
  - player_id: firouzja
    index: 5
    name: Alireza Firouzja
    accounts:
      - {platform: lichess, handle: alireza2003, verified: true}
      - {platform: chesscom, handle: Firouzja2003, verified: false}
"""


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--network",
        action="store_true",
        default=False,
        help="also run tests marked 'network' (they talk to live external APIs)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--network"):
        return
    skip = pytest.mark.skip(reason="live network test; run with --network")
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def real_games() -> list[chess.pgn.Game]:
    """Real rated lichess games from tests/fixtures/lichess_games.pgn."""
    games = []
    with open(TESTS / "fixtures" / "lichess_games.pgn", encoding="utf-8") as fh:
        while (game := chess.pgn.read_game(fh)) is not None:
            games.append(game)
    return games


@pytest.fixture(scope="session")
def real_positions(real_games: list[chess.pgn.Game]) -> list[chess.Board]:
    """1,000 positions sampled from the real games, each with its move history."""
    boards = []
    for game in real_games:
        board = game.board()
        for move in game.mainline_moves():
            boards.append(board.copy())
            board.push(move)
    return random.Random(1234).sample(boards, 1000)


@pytest.fixture(scope="session")
def random_positions() -> list[chess.Board]:
    """Positions from seeded random play, starting at each perft position and PROMOTION_FEN."""
    perft = json.loads((TESTS / "data" / "perft.json").read_text(encoding="utf-8"))
    starts = [p["fen"] for p in perft["positions"]] + [PROMOTION_FEN]
    rng = random.Random(4321)
    boards = []
    for fen in starts:
        for _ in range(15):
            board = chess.Board(fen)
            for _ in range(60):
                moves = list(board.legal_moves)
                if not moves:
                    break
                board.push(rng.choice(moves))
                boards.append(board.copy())
    return boards


def fixture_text(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def split_games(pgn_text: str) -> list[str]:
    return [g.strip() + "\n" for g in re.split(r"\n\n(?=\[Event )", pgn_text.strip()) if g.strip()]


def make_dump(pgn_text: str, games_per_frame: int = 3) -> bytes:
    """Compress PGN the way the lichess dumps are laid out: independent zstd frames, each
    preceded by a skippable frame holding its size."""
    games = split_games(pgn_text)
    out = bytearray()
    for i in range(0, len(games), games_per_frame):
        text = "\n".join(games[i : i + games_per_frame]) + "\n"
        frame = zstandard.compress(text.encode("utf-8"))
        out += struct.pack("<III", 0x184D2A50, 4, len(frame)) + frame
    return bytes(out)


class _BrokenStream(httpx.SyncByteStream):
    """A response body that drops the connection after ``cut`` bytes."""

    def __init__(self, data: bytes, cut: int) -> None:
        self.data, self.cut = data, cut

    def __iter__(self) -> Iterator[bytes]:
        yield self.data[: self.cut]
        raise httpx.ReadError("connection dropped")


class FakeWeb:
    """Recorded lichess / chess.com / database responses behind an httpx.MockTransport."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.leaderboard = json.loads(fixture_text("lichess_top10_blitz.json"))
        self.lichess_profiles = json.loads(fixture_text("lichess_users.json"))
        self.lichess_games: dict[str, list[dict[str, Any]]] = {}
        self.chesscom_profiles: dict[str, dict[str, Any]] = {}
        self.chesscom_months: dict[tuple[str, str], dict[str, Any]] = {}
        self.dumps: dict[str, bytes] = {}
        self.break_dump_at: int | None = None
        self.transport = httpx.MockTransport(self.handle)

    def paths_requested(self, host: str) -> list[str]:
        return [r.url.path for r in self.requests if r.url.host == host]

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        host = request.url.host
        if host == "lichess.org":
            return self._lichess(request)
        if host == "api.chess.com":
            return self._chesscom(request)
        if host == "database.lichess.org":
            return self._dump(request)
        return httpx.Response(404)

    def _lichess(self, request: httpx.Request) -> httpx.Response:
        path, params = request.url.path, request.url.params
        if match := re.fullmatch(r"/api/player/top/(\d+)/(\w+)", path):
            users = self.leaderboard["users"][: int(match.group(1))]
            return httpx.Response(200, json={"users": users})
        if path == "/api/users" and request.method == "POST":
            wanted = {n.strip().lower() for n in request.content.decode().split(",")}
            return httpx.Response(200, json=[u for u in self.lichess_profiles if u["id"] in wanted])
        if match := re.fullmatch(r"/api/games/user/([\w-]+)", path):
            name = match.group(1).lower()
            if name not in self.lichess_games:
                return httpx.Response(404)
            games = list(self.lichess_games[name])
            if "since" in params:
                games = [g for g in games if g["createdAt"] >= int(params["since"])]
            games.sort(key=lambda g: g["createdAt"], reverse=params.get("sort") == "dateDesc")
            if "max" in params:
                games = games[: int(params["max"])]
            body = "".join(json.dumps(g) + "\n" for g in games)
            return httpx.Response(200, text=body, headers={"content-type": "application/x-ndjson"})
        return httpx.Response(404)

    def _chesscom(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if match := re.fullmatch(r"/pub/player/([\w-]+)", path):
            profile = self.chesscom_profiles.get(match.group(1))
            return httpx.Response(200, json=profile) if profile else httpx.Response(404)
        if match := re.fullmatch(r"/pub/player/([\w-]+)/games/archives", path):
            user = match.group(1)
            if user not in self.chesscom_profiles:
                return httpx.Response(404)
            months = sorted(m for u, m in self.chesscom_months if u == user)
            base = f"https://api.chess.com/pub/player/{user}/games"
            return httpx.Response(
                200, json={"archives": [f"{base}/{m.replace('-', '/')}" for m in months]}
            )
        if match := re.fullmatch(r"/pub/player/([\w-]+)/games/(\d{4})/(\d{2})", path):
            data = self.chesscom_months.get((match.group(1), f"{match.group(2)}-{match.group(3)}"))
            if data is None:
                return httpx.Response(404)
            body = json.dumps(data).encode()
            etag = '"' + hashlib.sha1(body).hexdigest() + '"'
            if request.headers.get("if-none-match") == etag:
                return httpx.Response(304, headers={"etag": etag})
            return httpx.Response(200, content=body, headers={"etag": etag})
        return httpx.Response(404)

    def _dump(self, request: httpx.Request) -> httpx.Response:
        match = re.search(r"rated_(\d{4}-\d{2})\.pgn\.zst$", request.url.path)
        data = self.dumps.get(match.group(1)) if match else None
        if data is None:
            return httpx.Response(404)
        start, status = 0, 200
        if rng := request.headers.get("range"):
            start, status = int(rng.removeprefix("bytes=").rstrip("-")), 206
        body = data[start:]
        headers = {"content-length": str(len(body))}
        if self.break_dump_at is not None and self.break_dump_at > start:
            cut = self.break_dump_at - start
            self.break_dump_at = None
            return httpx.Response(status, headers=headers, stream=_BrokenStream(body, cut))
        return httpx.Response(status, headers=headers, content=body)


@pytest.fixture
def fake_web() -> FakeWeb:
    return FakeWeb()


@pytest.fixture
def project(tmp_path: Path) -> Paths:
    """A throwaway project root: the real default.yaml plus a small players.yaml."""
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    shutil.copy(TESTS.parent / "config" / "default.yaml", config_dir / "default.yaml")
    (config_dir / "players.yaml").write_text(PLAYERS_YAML, encoding="utf-8")
    return Paths(tmp_path)


def save_tiny_model(path: Path, seed: int = 0, **shape: Any) -> Path:
    """A small random network saved the way the trainer saves ``best.pt``."""
    import dataclasses

    import torch

    from manticore.model.net import Manticore, NetShape

    torch.manual_seed(seed)
    net_shape = NetShape(**{"blocks": 1, "filters": 16, **shape})
    model = Manticore(net_shape)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "kind": "model",
            "shape": dataclasses.asdict(net_shape),
            "model": model.state_dict(),
            "step": 0,
        },
        path,
    )
    return path


@pytest.fixture(scope="session")
def tiny_model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return save_tiny_model(tmp_path_factory.mktemp("model") / "tiny.pt")
