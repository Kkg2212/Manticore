"""Importing hand-downloaded (over-the-board) PGN files."""

from __future__ import annotations

from pathlib import Path

import pytest

from humannet.config import load_config
from humannet.ingest.local_pgn import fix_date, iter_pgn_texts
from humannet.ingest.runner import run_ingest
from humannet.ingest.session import name_key
from humannet.ingest.state import StateDB
from humannet.paths import Paths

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
    assert '[HumanNetSource "local"]' in stored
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
