"""Shared pytest setup. Tests marked ``network`` hit live APIs and only run with --network."""

import pytest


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
