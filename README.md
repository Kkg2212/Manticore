# HumanNet

A chess policy/value network trained only on human games, with MCTS search and a UCI
front-end. Stockfish (in `bench/`) is used purely as a benchmark opponent, never for labels.

Work in progress: phases 1-6 (setup, encoding, ingest, training, search + UCI + evaluation,
continuous learning) are done. Full documentation comes in phase 7.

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
uv run humannet train finetune --steps 5000      # from models/best/model.pt
uv run humannet promote --model models/checkpoints/pretrain-full/best.pt   # first best model
uv run humannet gate --candidate PATH [--promote]   # candidate vs models/best
uv run humannet cycle            # ingest -> prep -> fine-tune -> gate -> promote
uv run humannet export --model PATH   # ONNX file next to it, checked against PyTorch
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

## Continuous learning

`humannet cycle` runs one round of the learning loop:

1. takes `data/cycle.lock` (a second cycle started meanwhile just logs and exits);
2. ingests new games from `cycle.sources` (chess.com, lichess elite accounts, lichess
   leaderboard players; the lichess dump only for months listed in `ingest.dump.months`);
3. preps them into shards. Splits are by month, so games from the current month land in
   `test` and last month's in `val`; they become training data once a newer month starts;
4. counts training positions the best model has never learned from. Below
   `cycle.min_new_positions` (200k) it stops and waits for more;
5. fine-tunes the best model: 30% of every batch from the new data (`cycle.new_fraction`),
   the rest replayed from older shards of every source, for at most `cycle.steps` steps;
6. gates the candidate: finite weights and a legality smoke test; no source's test
   move-match drops more than 0.3 pp and top-1 improves overall or on the elite set; then
   an SPRT match against the current best (elo0 0, elo1 10, up to 600 games at 200 ms a
   move) that has to accept H1. The report is `runs/cycle-<time>/gate.md`;
7. promotes a passing candidate: `models/versions/vNNNN/` (weights, an ONNX export checked
   against PyTorch, the list of shards it learned from), a copy in `models/best/` and an
   entry in `models/registry.json`. Old cycle checkpoints are pruned (the last
   `cycle.keep_checkpoints` are kept); promoted models are never deleted.

Every cycle appends its one-paragraph summary to `runs/cycles.jsonl`; `humannet stats`
shows the promoted models and the last cycle. `--skip-ingest` uses the games already
stored, `--force` fine-tunes and gates even without enough new data.

Before the first cycle, promote a starting model by hand:
`uv run humannet promote --model models/checkpoints/pretrain-full/best.pt`.

### Running it nightly (launchd)

`ops/run_cycle.sh` runs one cycle with `caffeinate -i` and writes
`runs/logs/cycle-<time>.log`. `ops/com.humannet.cycle.plist.template` runs that script at
03:00 every night. It is not installed automatically. To install it:

```sh
sed -e "s|__ROOT__|$PWD|g" -e "s|__HOME__|$HOME|g" ops/com.humannet.cycle.plist.template \
    > ~/Library/LaunchAgents/com.humannet.cycle.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.humannet.cycle.plist
launchctl kickstart gui/$(id -u)/com.humannet.cycle      # optional: run once now
```

To remove it: `launchctl bootout gui/$(id -u)/com.humannet.cycle` and delete the plist.
If the Mac is asleep at 03:00, launchd runs the job when it wakes. A fine-tune plus gate
can keep the laptop busy for several hours (mostly the SPRT match); a night without
enough new data finishes in a few minutes.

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
