"""Check that configured elite accounts exist, are open, hold the GM title and plausibly
belong to the named player.

Results are reported, not written back: ``config/players.yaml`` stays hand-curated, and
only accounts marked ``verified: true`` there are ever ingested.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from datetime import UTC, datetime

from manticore.config import Player
from manticore.ingest import chesscom, lichess_api
from manticore.ingest.http import HttpClient


@dataclass
class AccountCheck:
    player_id: str
    platform: str
    handle: str
    status: str  # verified, name_unconfirmed or rejected
    reason: str
    title: str | None = None
    real_name: str | None = None
    last_seen: str | None = None


def _fold(text: str) -> str:
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return plain.lower().replace("-", " ")


def name_matches(expected: str, actual: str | None) -> bool:
    """Every part of the expected name longer than two letters appears in ``actual``."""
    if not actual or not actual.strip():
        return False
    have = set(_fold(actual).split())
    need = [part for part in _fold(expected).split() if len(part) > 2]
    return bool(need) and all(part in have for part in need)


def judge(
    expected_name: str, *, title: str | None, closed: str | None, real_name: str | None
) -> tuple[str, str]:
    """Status and reason for one account."""
    if closed:
        return "rejected", closed
    if title != "GM":
        return "rejected", f"title is {title or 'none'}, not GM"
    if not real_name or not real_name.strip():
        return "name_unconfirmed", "GM, but the profile shows no real name"
    if name_matches(expected_name, real_name):
        return "verified", "GM and the profile's real name matches"
    return "rejected", f"profile name {real_name!r} does not match {expected_name!r}"


def _date(seconds: float | None) -> str | None:
    return datetime.fromtimestamp(seconds, UTC).strftime("%Y-%m-%d") if seconds else None


def check_lichess(client: HttpClient, players: list[Player]) -> list[AccountCheck]:
    accounts = [(p, a) for p in players for a in p.accounts if a.platform == "lichess"]
    if not accounts:
        return []
    users = {u["id"]: u for u in lichess_api.fetch_users(client, [a.handle for _, a in accounts])}
    checks = []
    for player, account in accounts:
        user = users.get(account.handle.lower())
        if user is None:
            checks.append(
                AccountCheck(player.player_id, "lichess", account.handle, "rejected", "not found")
            )
            continue
        closed = "account closed" if user.get("disabled") else None
        if user.get("tosViolation"):
            closed = "terms of service violation"
        real_name = (user.get("profile") or {}).get("realName")
        status, reason = judge(
            player.name, title=user.get("title"), closed=closed, real_name=real_name
        )
        seen = user.get("seenAt")
        checks.append(
            AccountCheck(
                player.player_id,
                "lichess",
                account.handle,
                status,
                reason,
                user.get("title"),
                real_name,
                _date(seen / 1000 if seen else None),
            )
        )
    return checks


def check_chesscom(client: HttpClient, players: list[Player]) -> list[AccountCheck]:
    checks = []
    for player in players:
        for account in player.accounts:
            if account.platform != "chesscom":
                continue
            profile = chesscom.fetch_profile(client, account.handle)
            if profile is None:
                checks.append(
                    AccountCheck(
                        player.player_id, "chesscom", account.handle, "rejected", "not found"
                    )
                )
                continue
            status_text = str(profile.get("status", ""))
            closed = f"account {status_text}" if status_text.startswith("closed") else None
            status, reason = judge(
                player.name,
                title=profile.get("title"),
                closed=closed,
                real_name=profile.get("name"),
            )
            checks.append(
                AccountCheck(
                    player.player_id,
                    "chesscom",
                    account.handle,
                    status,
                    reason,
                    profile.get("title"),
                    profile.get("name"),
                    _date(profile.get("last_online")),
                )
            )
    return checks
