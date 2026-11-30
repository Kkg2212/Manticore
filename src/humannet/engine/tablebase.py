"""Syzygy endgame tablebases: exact results for positions with few pieces.

The search uses them in two places:

* inside the tree, a new leaf the tables cover is scored exactly (win, draw or loss for the
  side to move, from the WDL tables) instead of by the network, and is not expanded further;
* at the root, a covered position picks its move from the tables: the quickest safe win by
  DTZ if there is one, otherwise the search runs over the drawing moves only (or over all
  moves when every move loses).

Wins that the fifty-move rule would turn into draws ("cursed" wins) count as draws. Files
come from https://tablebase.lichess.ovh/tables/standard/ (``.rtbw`` for WDL, ``.rtbz`` for
DTZ); the 3-4-5 piece set is about 1 GB.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import chess
import chess.syzygy

WIN, DRAW, LOSS = 1, 0, -1


@dataclass
class RootChoice:
    """What the tables say at the root: a move to play at once, or the moves worth
    searching (the drawing ones), or neither when every move loses."""

    move: chess.Move | None = None
    allowed: list[chess.Move] | None = None
    result: int = DRAW


class Tablebase:
    def __init__(self, tables: chess.syzygy.Tablebase, max_pieces: int) -> None:
        self.tables = tables
        self.max_pieces = max_pieces
        self.hits = 0

    @classmethod
    def open(cls, directory: Path | str | None) -> Tablebase | None:
        """The tables in ``directory``, or None if it is unset, missing or has none."""
        if not directory:
            return None
        path = Path(directory).expanduser()
        if not path.is_dir() or not any(path.glob("*.rtbw")):
            return None
        tables = chess.syzygy.open_tablebase(str(path))
        largest = getattr(tables, "largest_wdl", 0) or 0
        max_pieces = int(largest) if largest else 5
        if max_pieces < 3:
            tables.close()
            return None
        return cls(tables, max_pieces)

    def close(self) -> None:
        self.tables.close()

    def covers(self, board: chess.Board) -> bool:
        return not board.castling_rights and chess.popcount(board.occupied) <= self.max_pieces

    def wdl(self, board: chess.Board) -> int | None:
        """WIN/DRAW/LOSS for the side to move (cursed wins and blessed losses are draws),
        or None if no table has the position."""
        try:
            raw = self.tables.probe_wdl(board)
        except (KeyError, chess.syzygy.MissingTableError):
            return None
        self.hits += 1
        return WIN if raw == 2 else LOSS if raw == -2 else DRAW

    def root(self, board: chess.Board) -> RootChoice | None:
        """The tables' verdict on every legal move, or None if a table is missing."""
        wins: list[tuple[int, int, chess.Move]] = []
        draws: list[chess.Move] = []
        for move in board.legal_moves:
            board.push(move)
            try:
                if board.is_checkmate():
                    return RootChoice(move=move, result=WIN)
                if board.is_stalemate() or board.is_insufficient_material():
                    draws.append(move)
                    continue
                try:
                    wdl = self.tables.probe_wdl(board)
                    dtz = self.tables.probe_dtz(board) if wdl == -2 else 0
                except (KeyError, chess.syzygy.MissingTableError):
                    return None
            finally:
                board.pop()
            if wdl == -2 and _clock_after(board, move) + abs(dtz) <= 100:
                # Fewest plies to the next zeroing move wins; a zeroing move breaks ties.
                zeroing = 0 if board.is_zeroing(move) else 1
                wins.append((abs(dtz), zeroing, move))
            elif wdl != 2:
                draws.append(move)
        self.hits += 1
        if wins:
            return RootChoice(move=min(wins, key=lambda w: (w[0], w[1]))[2], result=WIN)
        if draws:
            return RootChoice(allowed=draws, result=DRAW)
        return RootChoice(result=LOSS)


def _clock_after(board: chess.Board, move: chess.Move) -> int:
    """The halfmove clock after ``move`` is played from ``board``."""
    return 0 if board.is_zeroing(move) else board.halfmove_clock + 1
