# HumanNet

A chess policy/value network trained only on human games, with MCTS search and a UCI
front-end. Stockfish (in `bench/`) is used purely as a benchmark opponent, never for labels.

Work in progress: phases 1 (setup) and 2 (encoding) are done. Full documentation comes in
phase 7.

## Setup

```sh
uv python install 3.12
uv sync
cp .env.example .env    # optional: set HUMANNET_USER_AGENT / LICHESS_TOKEN
```

## Everyday commands

```sh
uv run pytest -q                 # tests; live-network tests need --network
uv run ruff check
uv run humannet config           # print the effective config
uv run humannet config --set train.batch_size=256 --config my.yaml
```

All tunables live in `config/default.yaml`. Every command takes `--config PATH` (extra YAML
merged on top) and `--set section.key=value`. Elite players and their accounts are in
`config/players.yaml`.

Paths are derived from the project root (see `src/humannet/paths.py`); set `HUMANNET_ROOT`
if the package is installed somewhere other than this checkout.
