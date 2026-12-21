"""Names of chess engines, used only to keep engine games out of the training data.

It lives outside the training packages on purpose: those may not even mention an engine
(see tests/test_import_guard.py), and this list exists solely to exclude engine games.
"""

from __future__ import annotations

import re

# A player whose whole name is an engine (optionally with a version), e.g. "Deep Blue" or
# "Stockfish 16". "Rybka, Simon" or "Fritz2" never match.
ENGINE_NAME = re.compile(
    r"^(?:computer\s*[,:]?\s*)?(?:stockfish|komodo|houdini|rybka|deep\s*blue|deep\s*junior|"
    r"deep\s*fritz|deep\s*thought|deep\s*shredder|x3d\s*fritz|fritz|hydra|shredder|"
    r"alpha\s*zero|leela(?:\s*chess(?:\s*zero)?)?|lc0|lczero|hiarcs|chessmaster|crafty|"
    r"critter|ethereal|zappa|naum|junior)(?:[\s._-]+[\w.]+)*$",
    re.IGNORECASE,
)


def looks_like_engine(name: str) -> bool:
    return bool(ENGINE_NAME.match(name.strip()))
