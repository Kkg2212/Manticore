"""Elite account verification against recorded profiles."""

from __future__ import annotations

import json

import pytest

from conftest import FakeWeb, fixture_text
from manticore.config import Account, Player
from manticore.ingest.http import HttpClient
from manticore.ingest.verify import check_chesscom, check_lichess, judge, name_matches


@pytest.mark.parametrize(
    "expected, actual, ok",
    [
        ("Magnus Carlsen", "Magnus Carlsen", True),
        ("R Praggnanandhaa", "Praggnanandhaa Rameshbabu", True),
        ("Alireza Firouzja", "alireza firouzja", True),
        ("Hikaru Nakamura", "Hikaru", False),
        ("Magnus Carlsen", "Onaibaf Anaurac", False),
        ("Magnus Carlsen", "", False),
        ("Magnus Carlsen", None, False),
    ],
)
def test_name_matching(expected: str, actual: str | None, ok: bool) -> None:
    assert name_matches(expected, actual) is ok


def test_judgement() -> None:
    name = "Anna Bell"
    assert judge(name, title="GM", closed=None, real_name="Anna Bell")[0] == "verified"
    assert judge(name, title="GM", closed=None, real_name=None)[0] == "name_unconfirmed"
    assert judge(name, title="GM", closed=None, real_name="Bo Li")[0] == "rejected"
    assert judge(name, title="IM", closed=None, real_name="Anna Bell")[0] == "rejected"
    assert judge(name, title="GM", closed="account closed", real_name="Anna Bell")[0] == "rejected"


def players() -> list[Player]:
    return [
        Player(
            "carlsen",
            1,
            "Magnus Carlsen",
            [Account("lichess", "DrNykterstein"), Account("lichess", "NoSuchUser1")],
        ),
        Player("nakamura", 2, "Hikaru Nakamura", [Account("lichess", "Hikaru")]),
        Player(
            "praggnanandhaa",
            4,
            "R Praggnanandhaa",
            [Account("lichess", "rpragchess"), Account("chesscom", "rpragchess")],
        ),
        Player("firouzja", 5, "Alireza Firouzja", [Account("lichess", "alireza2003")]),
    ]


def test_lichess_checks(fake_web: FakeWeb) -> None:
    with HttpClient("t", transport=fake_web.transport) as client:
        checks = {c.handle: c for c in check_lichess(client, players())}
    assert checks["DrNykterstein"].status == "name_unconfirmed"
    assert checks["alireza2003"].status == "verified"
    assert checks["Hikaru"].status == "rejected" and "closed" in checks["Hikaru"].reason
    assert checks["rpragchess"].status == "rejected" and "not GM" in checks["rpragchess"].reason
    assert (
        checks["NoSuchUser1"].status == "rejected" and checks["NoSuchUser1"].reason == "not found"
    )
    assert len(fake_web.requests) == 1  # one batch request for every lichess account


def test_chesscom_checks(fake_web: FakeWeb) -> None:
    fake_web.chesscom_profiles["rpragchess"] = json.loads(
        fixture_text("chesscom_profile_rpragchess.json")
    )
    with HttpClient("t", transport=fake_web.transport) as client:
        (check,) = check_chesscom(client, players())
    assert (check.status, check.title) == ("verified", "GM")
    assert "Praggnanandhaa" in (check.real_name or "")
