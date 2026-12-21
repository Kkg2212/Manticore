"""Importing hand-downloaded (over-the-board) PGN files."""

from __future__ import annotations

from pathlib import Path

import pytest

from manticore.config import load_config
from manticore.ingest.local_pgn import fix_date, iter_pgn_texts
from manticore.ingest.runner import run_ingest
from manticore.ingest.session import name_key
from manticore.ingest.state import StateDB
from manticore.paths import Paths

MOVES_30 = (
    "1.e4 c5 2.Nf3 d6 3.d4 cxd4 4.Nxd4 Nf6 5.Nc3 a6 6.Be3 e5 7.Nb3 Be6 8.f3 Be7\n"
    "9.Qd2 O-O 10.O-O-O Nbd7 11.g4 b5 12.g5 b4 13.Ne2 Ne8 14.f4 a5 15.f5 a4"
)
OTB = f"""[Event "Troll Masters"]
[Site "Gausdal NOR"]
[Date "2001.01.??"]
[Round "1"]
[White "Edvardsen,R"]
[Black "Carlsen,Magnus"]
[Result "1/2-1/2"]
[WhiteElo "2055"]
[BlackElo ""]

{MOVES_30} 1/2-1/2

[Event "Short one"]
[Date "2002.03.04"]
[White "Carlsen,Magnus"]
[Black "Someone,A"]
[Result "1-0"]

1.e4 e5 2.Qh5 Nc6 3.Bc4 Nf6 4.Qxf7# 1-0

[Event "Unfinished"]
[Date "2002.03.05"]
[White "Carlsen,Magnus"]
[Black "Someone,B"]
[Result "*"]

{MOVES_30} *

[Event "No date"]
[Date "????.??.??"]
[White "Carlsen,Magnus"]
[Black "Someone,C"]
[Result "0-1"]

{MOVES_30} 0-1
"""


@pytest.mark.parametrize(
    "value, expected",
    [
        ("2001.01.05", "2001-01-05"),
        ("2001.01.??", "2001-01-01"),
        ("2001.??.??", "2001-01-01"),
        ("????.??.??", None),
        ("", None),
    ],
)
def test_fix_date(value: str, expected: str | None) -> None:
    assert fix_date(value) == expected


@pytest.mark.parametrize(
    "name, key",
    [
        ("Carlsen,Magnus", "carlsen m"),
        ("Carlsen, M.", "carlsen m"),
        ("Magnus Carlsen", "carlsen m"),
    ],
)
def test_otb_names_reduce_to_surname_and_initial(name: str, key: str) -> None:
    assert name_key("otb", name) == key
    assert name_key("lichess", "DrNykterstein") == "drnykterstein"


def test_games_are_split_out_of_the_file(tmp_path: Path) -> None:
    path = tmp_path / "carlsen.pgn"
    path.write_text(OTB)
    texts = list(iter_pgn_texts(path))
    assert len(texts) == 4 and all(t.startswith("[Event ") for t in texts)


def test_import_is_filtered_attributed_and_idempotent(project: Paths, tmp_path: Path) -> None:
    path = tmp_path / "carlsen.pgn"
    path.write_text(OTB)
    cfg = load_config()
    (summary,) = run_ingest(cfg, project, "local", files=[(path, "praggnanandhaa")])
    assert summary.added == 1
    assert summary.rejected == {"too_short": 1, "unfinished": 1, "no_date": 1}
    with StateDB(project.state_db) as state:
        rows = state.query("SELECT source, date, path FROM games")
    assert rows == [("local", "2001-01-01", "local/praggnanandhaa/2001-01.pgn")]
    stored = (project.raw / "local" / "praggnanandhaa" / "2001-01.pgn").read_text()
    assert '[ManticoreSource "local"]' in stored
    (again,) = run_ingest(cfg, project, "local", files=[(path, "praggnanandhaa")])
    assert again.added == 0 and again.duplicates == 1


def test_whole_import_folder_is_taken_by_file_name(project: Paths) -> None:
    project.imports.mkdir(parents=True)
    (project.imports / "firouzja.pgn").write_text(OTB)
    (project.imports / "giri.pgn").write_text(OTB.replace("Edvardsen,R", "Giri,Anish"))
    (summary,) = run_ingest(load_config(), project, "local")
    assert summary.added == 2
    with StateDB(project.state_db) as state:
        paths = sorted(p for (p,) in state.query("SELECT path FROM games"))
    # giri is not in players.yaml: imported as general data, still in its own folder.
    assert paths == ["local/firouzja/2001-01.pgn", "local/giri/2001-01.pgn"]


def test_empty_import_folder_is_fine(project: Paths) -> None:
    (summary,) = run_ingest(load_config(), project, "local")
    assert summary.added == 0 and not summary.errors


def lumbra(event: str, site: str, white: str, black: str, **tags: str) -> str:
    """One game in Lumbra's Gigabase style."""
    head = {
        "Event": event,
        "Site": site,
        "Date": "2024.05.06",
        "Round": "1",
        "White": white,
        "Black": black,
        "Result": "1-0",
        "WhiteElo": "2500",
        "BlackElo": "2450",
        **tags,
    }
    headers = "\n".join(f'[{k} "{v}"]' for k, v in head.items())
    return f"{headers}\n\n{MOVES_30} 1-0\n\n"


GIGABASE = "".join(
    [
        lumbra("Wijk aan Zee", "Wijk aan Zee NED", "Alpha, Anna", "Beta, Bob"),
        lumbra("ICCF WC", "ICCF", "Gamma, G", "Delta, D", Mode="Correspondence"),
        lumbra("LSS Open", "LSS", "Eps, E", "Zeta, Z"),
        lumbra(
            "Bullet Arena", "Lichess", "SomeBot", "Human1", TimeControl="180+0", WhiteTitle="BOT"
        ),
        lumbra("Titled Event", "chess.com INT", "Eta, E", "Theta, T"),
        lumbra("Hourly", "Lichess", "Iota, I", "Kappa, K", TimeControl="60+0"),
        lumbra("Blitz", "Lichess", "Lambda, L", "Mu, M", TimeControl="Blitz"),
        lumbra("Open", "Berlin GER", "Nu, N", "Xi, X", WhiteElo="2300"),
        lumbra(
            "Simul",
            "Oslo NOR",
            "Carlsen, Magnus",
            "Omicron, O",
            WhiteFideId="1503014",
            WhiteElo="2830",
            BlackElo="1900",
        ),
        lumbra("Man vs machine", "New York USA", "Deep Junior", "Pi, P", WhiteElo="2700"),
    ]
)
GIGABASE_REJECTED = {
    "correspondence": 2,
    "engine": 2,
    "unknown_speed": 1,
    "base_time": 1,
    "min_elo": 1,
}


@pytest.mark.parametrize("workers", [1, 2])
def test_gigabase_rules(project: Paths, tmp_path: Path, workers: int) -> None:
    path = tmp_path / "LumbrasGigabase_OTB_Complete.pgn"
    path.write_text(GIGABASE)
    cfg = load_config(overrides=[f"ingest.local.workers={workers}"])
    (summary,) = run_ingest(cfg, project, "local", files=[(path, "lumbras_otb")])
    assert summary.rejected == GIGABASE_REJECTED and not summary.errors
    assert summary.added == 3
    with StateDB(project.state_db) as state:
        rows = sorted(state.query("SELECT white, player_ids FROM games"))
    assert rows == [("Alpha, Anna", ""), ("Carlsen, Magnus", "carlsen"), ("Lambda, L", "")]


def test_online_file_needs_a_known_speed(project: Paths, tmp_path: Path) -> None:
    path = tmp_path / "LumbrasGigabase_Online_Complete.pgn"
    path.write_text(lumbra("Some event", "Unknown", "Alpha, Anna", "Beta, Bob"))
    (summary,) = run_ingest(load_config(), project, "local", files=[(path, "lumbras_online")])
    assert summary.rejected == {"unknown_speed": 1}


def test_same_game_spelled_differently_is_stored_once(project: Paths, tmp_path: Path) -> None:
    first, second = tmp_path / "a.pgn", tmp_path / "b.pgn"
    first.write_text(OTB)
    second.write_text(
        OTB.replace("Carlsen,Magnus", "Carlsen, Magnus").replace("Edvardsen,R", "Edvardsen, Robert")
    )
    cfg = load_config()
    run_ingest(cfg, project, "local", files=[(first, "carlsen")])
    (summary,) = run_ingest(cfg, project, "local", files=[(second, "carlsen")])
    assert summary.added == 0 and summary.duplicates == 1


def test_long_games_match_across_handles_and_names(
    project: Paths, tmp_path: Path, real_games: list
) -> None:
    game = next(g for g in real_games if len(list(g.mainline_moves())) >= 60)
    board = game.board()
    sans = []
    for move in game.mainline_moves():
        sans.append(board.san(move))
        board.push(move)
    movetext = " ".join(sans)

    def one(white: str, black: str) -> str:
        return (
            f'[Event "Blitz"]\n[Site "Lichess"]\n[Date "2024.05.06"]\n[White "{white}"]\n'
            f'[Black "{black}"]\n[Result "1-0"]\n[WhiteElo "2600"]\n[BlackElo "2600"]\n'
            f'[TimeControl "180+0"]\n\n{movetext} 1-0\n\n'
        )

    (tmp_path / "handles.pgn").write_text(one("SomeHandle", "OtherHandle"))
    (tmp_path / "names.pgn").write_text(one("Surname, Real", "Other, Real"))
    cfg = load_config()
    run_ingest(cfg, project, "local", files=[(tmp_path / "handles.pgn", "x")])
    (summary,) = run_ingest(cfg, project, "local", files=[(tmp_path / "names.pgn", "x")])
    assert summary.duplicates == 1 and summary.added == 0
