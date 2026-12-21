"""Check the WebAssembly network against PyTorch (GenericNet, float32) on positions from
games: W/D/L, move priors and the top move.

usage: uv run python wasm/check_parity.py [PGN] [--positions 200]
       (browser / GPU: --write-commands FILE, run them in a page, then --output LOG)
"""

from __future__ import annotations

import argparse
import random
import subprocess
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import torch

from manticore.engine.evaluator import GenericNet
from manticore.model.checkpoint import load_model
from manticore.prep.encode import encode_board
from manticore.prep.moves import move_indices

ROOT = Path(__file__).resolve().parent.parent


def positions(pgn: Path, count: int) -> list[chess.Board]:
    boards = []
    with open(pgn) as fh:
        while (game := chess.pgn.read_game(fh)) is not None:
            b = game.board()
            for move in game.mainline_moves():
                b.push(move)
                if not b.is_game_over():
                    boards.append(chess.Board(b.fen()))
    random.Random(1).shuffle(boards)
    return boards[:count]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "pgn", type=Path, nargs="?", default=ROOT / "runs/elo-20261212-full/w0/pgn/elo-2800.pgn"
    )
    ap.add_argument("--positions", type=int, default=200)
    ap.add_argument(
        "--write-commands", type=Path, help="only write the nneval commands to this file"
    )
    ap.add_argument(
        "--output", type=Path, help="engine output to check (e.g. from a browser) instead of node"
    )
    args = ap.parse_args()
    boards = positions(args.pgn, args.positions)
    script = "".join(f"nneval fen {b.fen()}\n" for b in boards) + "quit\n"
    if args.write_commands:
        args.write_commands.write_text(script.replace("quit\n", ""))
        return
    if args.output:
        out = args.output.read_text()
    else:
        out = subprocess.run(
            ["node", str(ROOT / "wasm/dist/manticore.js")],
            input=script,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    rows = [line for line in out.splitlines() if line.startswith("nneval")]
    assert len(rows) == len(boards), (len(rows), len(boards))
    model, _ = load_model(ROOT / "models/best/model.pt", torch.device("cpu"), safe=False)
    net = GenericNet(model).eval()
    planes = torch.from_numpy(np.stack([encode_board(b) for b in boards]))
    with torch.no_grad():
        logits, wdl = net(planes)
    wdl_err, prior_err, same_top, logit_err = [], [], 0, []
    for i, (b, row) in enumerate(zip(boards, rows, strict=True)):
        parts = row.split()
        w = np.array([float(x) for x in parts[2:5]])
        moves = {}
        for tok in parts[6:]:
            uci, val = tok.split(":")
            moves[uci] = float(val)
        legal = list(b.legal_moves)
        assert sorted(moves) == sorted(m.uci() for m in legal)
        idx = move_indices(legal, b.turn)
        ref = logits[i].numpy()[idx]
        got = np.array([moves[m.uci()] for m in legal])
        logit_err.append(np.abs(ref - got).max())
        p_ref = np.exp(ref - ref.max())
        p_ref /= p_ref.sum()
        p_got = np.exp(got - got.max())
        p_got /= p_got.sum()
        prior_err.append(np.abs(p_ref - p_got).max())
        same_top += int(ref.argmax() == got.argmax())
        wdl_err.append(np.abs(wdl[i].numpy() - w).max())
    print(f"{len(boards)} positions from {args.pgn.name}")
    print(f"W/D/L max abs diff: mean {np.mean(wdl_err):.5f}, worst {np.max(wdl_err):.5f}")
    print(
        f"policy logit max abs diff: mean {np.mean(logit_err):.5f}, worst {np.max(logit_err):.5f}"
    )
    print(f"move prior max abs diff: mean {np.mean(prior_err):.5f}, worst {np.max(prior_err):.5f}")
    print(f"same top move: {same_top}/{len(boards)}")


if __name__ == "__main__":
    main()
