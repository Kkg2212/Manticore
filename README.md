# HumanNet

A chess policy/value network trained only on human games, with MCTS search and a UCI
front-end. Stockfish (in `bench/`) is used purely as a benchmark opponent, never for labels.

Work in progress: phases 1-5 (setup, encoding, ingest, training, search + UCI + evaluation)
are done. Full documentation comes in phase 7.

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
uv run humannet verify-players   # check the elite accounts in config/players.yaml
uv run humannet ingest           # chess.com + lichess elite + lichess top players
uv run humannet ingest --source lichess_dump --months 2026-10 --max-gb 1.5
uv run humannet ingest --source local   # every PGN dropped into data/import/
uv run humannet stats            # games and positions per source, player and month
uv run humannet maintain         # re-check stored games, drop duplicates/orphans
uv run humannet prep             # stored games -> training shards
uv run humannet train pretrain --steps 20000
uv run humannet eval move-match  # top-1/top-3 vs real human moves (+ value calibration)
uv run humannet eval calibration
uv run humannet eval match --elo 2000 --games 20   # vs the benchmark engine
uv run humannet eval ladder      # benchmark at UCI_Elo 1500/2000/2500 -> rough rating
```

Evaluation output (reports, PGNs of every game) goes to `runs/<kind>-<timestamp>/`.

PGNs you download yourself (e.g. over-the-board collections) go in `data/import/`, one file
per player named after its `player_id` (`carlsen.pgn`). Players listed in
`config/players.yaml` (by FIDE id, or an `otb` name such as `"Carlsen, Magnus"`) get a style
embedding; anyone else still trains the general model. Big databases are screened to
games where both players are rated 2400+ (`ingest.local.min_elo`); games with an elite
player are kept regardless.

Human-only rules apply to every source: games against lichess BOT accounts, engine-named
"players" in over-the-board files, and correspondence/daily games (engines are allowed or
can't be ruled out there) are never stored. The same game arriving from two sources under
different name spellings is stored once, keeping the copy with the best metadata.

Ingest is incremental and idempotent: per-source cursors live in `data/state.sqlite`, and a
game seen from two sources is stored once. The monthly lichess dump only runs when asked
for (or when its months are listed under `ingest.dump.months`), since each month is ~30 GB.

All tunables live in `config/default.yaml`. Every command takes `--config PATH` (extra YAML
merged on top) and `--set section.key=value`. Elite players and their accounts are in
`config/players.yaml`.

Paths are derived from the project root (see `src/humannet/paths.py`); set `HUMANNET_ROOT`
if the package is installed somewhere other than this checkout.

## Playing against it

`bin/humannet-uci` starts the UCI engine; point a GUI at it. In En Croissant: Engines, Add
new, Local, pick `bin/humannet-uci`. In Cute Chess: Tools, Settings, Engines, +, command
`bin/humannet-uci`. Useful options:

- `HumanMode` on with `Temperature` 1: one network call per move, sampled from the policy,
  the closest it gets to playing like a person (`Temperature` 0 always plays the top move).
- `Player`: play in the style of one of the elite players (or `generic`).
- `Nodes`: search size per move when `HumanMode` is off (default 400); more is stronger.

Without arguments it plays with `models/best/model.pt`, or until a model has been promoted,
the newest `best.pt` under `models/checkpoints/`. `ModelPath` (or `--model PATH`) picks
another one.
