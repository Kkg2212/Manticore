# Build Manticore: a neural-network chess engine trained only on human games

You are working in `~/Desktop/Engine` (call it the project root). Build a complete, working, tested
project that trains a chess neural network **exclusively on human games**, keeps ingesting new human
games and retraining, and plays through UCI. Work in phases (below), finish each phase with passing
tests, and give me a short report at the end of each phase before moving on.

---

## 0. Ground rules

- **Human-only training data.** Every training label (move target, game result) must come from a game
  played by humans. Never use Stockfish or any other engine to label positions, generate moves,
  annotate evals, or produce self-play training data. Stockfish is used **only** as a benchmark
  opponent in `eval/`. Add a test that fails if any training code imports the benchmark module.
- **Scope.** This engine is for analysis, playing in UCI GUIs, research, and a lichess **BOT** account
  (via lichess-bot). Do not build any integration that plays moves for a human in games against
  people (browser extensions, auto-move, screen readers, etc.).
- **Machine.** Apple M5 MacBook, 16 GB RAM, macOS. Train with PyTorch on the `mps` device, falling
  back to `cpu`. Keep memory under ~10 GB: stream data, never load a whole dataset into RAM.
- **Tooling already installed:** `uv` and `brew` (Homebrew), `git`, Node v26. The system Python is
  3.9.6, which is too old. Use `uv python install 3.12` and a uv-managed project
  (`pyproject.toml`, `uv.lock`). Run everything with `uv run ...`.
- **Ask me before:** any download over 2 GB, installing a launchd/cron job, deleting anything I made,
  or creating accounts/tokens. Otherwise just proceed.
- **Privacy.** Never put my name or email in HTTP headers, URLs, or committed files. Read the HTTP
  User-Agent from an env var (`MANTICORE_USER_AGENT`, default `manticore/0.1`) and the lichess token
  from `LICHESS_TOKEN` (optional). Keep secrets in `.env` (gitignored) and add `.env.example`.
- Write clear docstrings and type hints. Prefer small, testable functions. No notebooks.

---

## 1. What's already in the folder (clean this up first)

```
Engine/
  Core /                      <- note: trailing space in the folder name
    engine.test copy.js       <- Node UCI smoke test from my old project (paths are broken here)
    rules.test copy.js        <- JS perft tests; contains standard perft positions + counts
  Testing Stockfish/
    stockfish copy.js         <- Stockfish 18 WASM build loader (runs in Node)
    stockfish.wasm copy       <- 99 MB engine binary
```

Do this:
1. Move and rename the Stockfish files to `bench/stockfish.js` and `bench/stockfish.wasm`. The loader
   finds the `.wasm` by its normal name next to the `.js`, so the ` copy` suffix must go.
2. Check it works: `node bench/stockfish.js`, send `uci` and wait for `uciok`, then `isready`, then
   `position startpos`, then `go depth 10`, and expect a `bestmove`. Then confirm it also works
   through `chess.engine.SimpleEngine.popen_uci(["node", "bench/stockfish.js"])` from python-chess.
   Record the engine's `id name` and whether it supports `UCI_LimitStrength`/`UCI_Elo`.
3. Read `rules.test copy.js`. Pull every perft position (FEN + expected node counts per depth) into
   `tests/data/perft.json`. Port the Node smoke test to Python as `tests/test_bench_engine.py`.
4. Move the two original JS files into `legacy/` (keep them; don't delete). Remove the now-empty
   `Core ` and `Testing Stockfish` folders (they're empty at that point; that's fine).
5. `git init`, add a `.gitignore` (`data/`, `models/`, `runs/`, `.env`, `.venv/`, `__pycache__/`,
   `.DS_Store`, `*.npz`, `*.pt`, `*.onnx`). Commit `bench/stockfish.wasm` as a plain file (it's under
   GitHub's 100 MB limit; don't use LFS).

---

## 2. Target layout

```
Engine/
  pyproject.toml  uv.lock  README.md  .env.example  .gitignore
  config/
    default.yaml          # every tunable lives here; CLI flags override
    players.yaml          # elite players and their verified account handles
  src/manticore/
    __init__.py
    config.py             # load/merge YAML + CLI overrides into typed dataclasses
    paths.py              # all data/model paths derived from the root, nothing hardcoded elsewhere
    ingest/
      state.py            # SQLite: sources, cursors, game hashes (dedup)
      lichess_api.py      # top players + per-user game export (streaming NDJSON/PGN)
      lichess_dump.py     # monthly database.lichess.org .pgn.zst, streamed + filtered
      chesscom.py         # public archive API per player per month
      twic.py             # (optional, phase 6) The Week in Chess OTB PGNs, filtered by player
      filters.py          # shared game-quality filters
      pgn_store.py        # writes raw PGN partitioned by source/player/YYYY-MM
    prep/
      encode.py           # board -> compact record; record -> input planes
      moves.py            # move <-> policy index (4672), with flips for side to move
      shards.py           # PGN -> shard files; train/val/test split by month
      dataset.py          # torch IterableDataset over shards, worker-safe shuffling buffer
    model/
      net.py              # ResNet policy/value network with optional player embedding
      export.py           # ONNX export + parity check
    train/
      train.py            # pretrain / fine-tune entry point, resumable
      replay.py           # mixing new vs old data for continuous learning
      metrics.py
    engine/
      mcts.py             # PUCT search
      evaluator.py        # batched NN inference with a small LRU cache
      uci.py              # UCI protocol front-end (python -m manticore.engine.uci)
    eval/
      move_match.py       # top-1/top-3 accuracy vs real human moves, per player & rating band
      calibration.py      # value head calibration (Brier, ECE) vs real results
      match.py            # engine-vs-engine matches through python-chess
      sprt.py             # SPRT (Elo-based log-likelihood ratio)
      openings.py         # balanced start positions from held-out human games
      gate.py             # promote/reject a candidate
    cycle.py              # one full continuous-learning cycle (ingest -> prep -> train -> gate)
    registry.py           # models/registry.json: versions, parents, metrics, data windows
    cli.py                # `manticore <command>` (Typer or argparse)
  bench/  stockfish.js  stockfish.wasm
  ops/    com.manticore.cycle.plist.template   run_cycle.sh
  tests/  data/perft.json  test_*.py
  legacy/ (original JS files)
  data/   raw/  shards/  state.sqlite          (gitignored)
  models/ checkpoints/  best/  registry.json   (gitignored)
  runs/   logs + metrics CSV/JSONL             (gitignored)
```

Dependencies: `torch`, `numpy`, `python-chess`, `zstandard`, `httpx` (or `requests`), `pyyaml`,
`tqdm`, `onnx`, `onnxruntime`, `pytest`, `ruff`. Nothing heavier unless you justify it.

---

## 3. Data sources (all human)

### 3a. Elite players (`config/players.yaml`)
Players: **Magnus Carlsen, Hikaru Nakamura, Fabiano Caruana, R Praggnanandhaa, Alireza Firouzja.**
Give each a stable `player_id` (e.g. `carlsen`) and a list of accounts per platform. Candidate handles
to **verify before use** (check the profile via API: it exists, is titled GM, and plausibly belongs
to the right person; if not, drop it and tell me):
- Chess.com: `MagnusCarlsen`, `Hikaru`, `FabianoCaruana`, `rpragchess`, `Firouzja2003`
- Lichess: `DrNykterstein`, `DrDrunkenstein` (Carlsen), `alireza2003` (Firouzja); search for others
- Handles can be closed/banned/renamed. Handle 404/closed accounts gracefully and log them.

### 3b. Lichess "Top Rated"
The spectate/"Top Rated" page has no bulk download, so use the API equivalent:
- `GET https://lichess.org/api/player/top/{nb}/{perfType}` for `blitz`, `rapid`, `classical`
  (nb up to 200) → the current leaderboard. Store a dated snapshot of who was on it.
- For each player: `GET https://lichess.org/api/games/user/{username}` with
  `rated=true`, `perfType=blitz,rapid,classical`, `since=<cursor ms>`, `moves=true`, `clocks=true`,
  `opening=false`, `evals=false`, `Accept: application/x-ndjson` (or PGN). Stream it; don't buffer.
- **Rate limits:** one request at a time across the whole app; on HTTP 429 wait at least 60 s, then
  back off exponentially. Use the token if present. Make the limiter a shared object with tests.
- Discard `evals`/`%eval` comments if they show up. They're engine output and must never reach
  training. Strip all comments except `%clk`.

### 3c. Lichess database dumps (pretraining corpus)
Five players give at most a few hundred thousand games. That's too few to train from scratch. So:
- Stream `https://database.lichess.org/standard/lichess_db_standard_rated_YYYY-MM.pgn.zst`
  (decompress on the fly with `zstandard`, parse headers first and skip move text of rejected games
  for speed). Keep only games where **both** `WhiteElo` and `BlackElo` ≥ `min_elo` (default 2400;
  configurable), base time ≥ 180 s, `Termination` normal or time forfeit, ≥ 20 plies.
- Never write the full dump to disk; write only the filtered games. Make the month list
  configurable; default to the **one** most recent complete month for a first test run, and ask me
  before pulling more (each month is ~30 GB compressed).
- Resumable: record the byte offset/game count reached so an interrupted run continues.

### 3d. Chess.com
- `GET https://api.chess.com/pub/player/{user}/games/archives`, then each monthly archive URL.
- Sequential requests only (parallel requests get 429). Cache archive responses by URL + ETag /
  Last-Modified; re-fetch only the current month on later runs.
- Keep `rated` games with `rules == "chess"` and `time_class` in `blitz`, `rapid`, `daily` excluded,
  `bullet` excluded by default (configurable).

### 3e. Shared filters (`filters.py`)
Standard chess only (no variants/960 unless a flag says so), rated, not aborted, ≥ 20 plies, base
time ≥ 180 s by default, no "Rated by forfeit"/"Abandoned", both players known. Every filter is a
named, unit-tested function, and each rejection is counted by reason in the ingest log.

### 3f. Dedup + state (`state.py`)
SQLite tables: `sources(source, key, cursor, updated_at)`, `games(hash PRIMARY KEY, source, game_id,
white, black, date, player_ids, path)`. The game hash is SHA-1 of the normalized UCI move list plus
date plus both player names, so the same game from two sources only counts once. Ingest must be
**idempotent**: running it twice in a row adds 0 games the second time (write a test).

---

## 4. Encoding (`prep/encode.py`, `prep/moves.py`)

- **Always encode from the side to move's perspective.** If black is to move, mirror the board
  vertically and swap colours, and mirror the moves the same way. Test that a position and its
  colour-mirrored twin encode identically.
- **Compact on-disk record** per position (keep shards small): 64 bytes of piece codes (0–12),
  side-to-move, castling bits, en-passant file, halfmove clock, repetition count, the played move's
  policy index (uint16), game result from the mover's view (0 = loss, 1 = draw, 2 = win), player_id
  of the mover (uint16; 0 = generic/unknown), mover's rating bucket, ply number, source id.
  Expand to planes only inside the Dataset.
- **Input planes** (v1, 8×8 each): 12 piece planes, 1 side-to-move-is-white (so the net knows which
  colour it is despite the flip), 4 castling, 1 en-passant square, 1 repetition≥1, 1 halfmove/100,
  1 all-ones. Make the history length a config option (`history_plies`, default 0; support up to 7
  previous positions for v2).
- **Policy space:** AlphaZero-style 8×8×73 = 4672 (56 queen-like directions×distances, 8 knight
  moves, 9 underpromotions; queen promotions use the queen-like planes). Provide
  `move_to_index(board, move)` and `index_to_move(board, idx)` plus `legal_mask(board)`.
  Tests: for every perft position, and for 1,000 random positions from real games, every legal
  move maps to a unique index and round-trips exactly, and the legal mask count equals
  `board.legal_moves.count()`. Also check perft counts with python-chess against
  `tests/data/perft.json`, so the test data itself is checked.

## 5. Shards + splits (`prep/shards.py`, `prep/dataset.py`)

- Output `data/shards/{split}/{source}/{YYYY-MM}/shard-00042.npz` with ~250k positions each, plus a
  JSON manifest (counts, sources, players, date range, config hash).
- **Split by time, not at random:** the newest month of each source is `test`, the month before is
  `val`, everything older is `train`. Leaking positions from one game across splits is a bug. Write
  a test that no game hash appears in two splits.
- Skip the first N plies of each game (default 0) and optionally downweight positions after the game
  is decided. Keep both options configurable and off by default.
- `IterableDataset` with per-worker shard assignment, a shuffle buffer (default 200k), and weighted
  sampling across sources (e.g. `dump: 0.6, elite: 0.3, lichess_top: 0.1`, from config).

## 6. Model (`model/net.py`)

- ResNet trunk: input conv → `blocks` residual blocks (default 10) × `filters` (default 128), each
  with BatchNorm + ReLU, optional squeeze-excitation (default on, ratio 4).
- **Policy head:** conv → 73 planes → flatten to 4672 logits. Mask illegal moves with -inf before
  softmax/CE.
- **Value head:** conv → FC 128 → 3 logits (W/D/L from the mover's perspective).
- **Player/style embedding:** `nn.Embedding(num_players, 32)`, broadcast-added to the trunk input
  (or FiLM on each block; pick one and justify). id 0 = generic human. When fine-tuning on elite
  data, randomly replace the player id with 0 10% of the time so the generic mode stays good.
- Optional rating-band conditioning the same way (config flag).
- Print the parameter count. Target roughly 5–10 M parameters for v1.

## 7. Training (`train/train.py`)

- Loss = CE(policy, played move) + `value_weight` (default 0.5) × CE(value, result). Policy label
  smoothing 0.05 (config). AdamW, lr 1e-3, weight decay 1e-4, cosine schedule with warmup, grad
  clip 1.0. Batch size from config (start 512; auto-reduce on MPS OOM).
- Two modes: `pretrain` (from scratch on the dump plus lichess top) and `finetune` (from a checkpoint,
  lower lr 2e-4, mixes elite and replayed data).
- Checkpoint every N steps and at the end: model, optimizer, scheduler, step, config, data manifest
  hash, RNG states. `--resume` continues exactly. Write metrics to `runs/<run_id>/metrics.jsonl`
  (loss, policy top-1 acc, value loss, lr, positions/sec).
- Validate on `val` every N steps. Keep the best-val checkpoint.
- A `--smoke` flag trains for 200 steps on a tiny synthetic + real sample in < 2 minutes. That's the
  test that proves the pipeline end to end.

## 8. Search + UCI (`engine/`)

- PUCT MCTS: `c_puct` (default 2.0, config), FPU reduction, Dirichlet noise **off** in play, virtual
  loss + batched leaf evaluation (batch 16–64) for speed, tree reuse between moves, a transposition
  cache keyed by FEN without move counters.
- Terminal handling: checkmate, stalemate, insufficient material, 50-move rule, threefold
  repetition (use python-chess).
- UCI options: `Nodes` (default 400), `Player` (combo of player ids incl. `generic`),
  `Temperature` (default 0), `HumanMode` (bool: with Nodes=1, sample from the policy with
  `Temperature`; this is the "plays like a human" mode), `MultiPV`, `Threads` (ignored or used for
  batching), `ModelPath`. Support `go nodes`, `go movetime`, `go wtime/btime/winc/binc`
  (simple time manager: ~1/30 of remaining + 0.8× increment), `stop`, `ponderhit` (no-op OK),
  `ucinewgame`, `isready`. Output `info depth/nodes/nps/score cp/wdl/pv`. Convert the W/D/L expectation
  to centipawns with a documented formula.
- Launchable as `uv run python -m manticore.engine.uci` and via a small `bin/manticore-uci` shell
  script so GUIs (Cute Chess, Arena, En Croissant) can run it.
- Test: a UCI conversation test that drives the process over stdin/stdout and checks every
  `bestmove` is legal over 30 random positions. Also a mate-in-1 test with enough nodes.

## 9. Evaluation (`eval/`)

- **Move-match accuracy** (the main metric for a human-trained net): top-1 and top-3 on the `test`
  split, broken down by source, player_id, rating band, and game phase (opening ≤ 15 plies,
  middlegame, endgame by material). Report both policy-only (nodes=1) and with search.
- **Value calibration:** Brier score and expected calibration error against real results.
- **Matches:** `match.py` plays engine vs engine via `python-chess` `chess.engine`, paired openings
  (each opening played with both colours) drawn from `openings.py` (first 8–12 plies of held-out
  human games, filtered to roughly balanced material). Adjudicate draws/resigns conservatively.
  Save every game as PGN in `runs/<id>/matches/`.
- **SPRT** (`sprt.py`): GSPRT on the Elo difference with elo0=0, elo1=10, α=β=0.05, max 600 games.
  Unit-test it against known LLR values.
- **Stockfish ladder** (benchmark only): candidate vs `node bench/stockfish.js` with
  `UCI_LimitStrength=true` at several `UCI_Elo` levels (e.g. 1500/2000/2500), fixed movetime, to
  estimate a rough rating. If the build lacks those options, fall back to `Skill Level` + fixed depth
  and say so.

## 10. Continuous learning (`cycle.py`, `registry.py`, `ops/`)

One command, `uv run manticore cycle`, does:
1. Take a lock file (skip if another cycle is running).
2. **Ingest** incremental games from every enabled source since each stored cursor.
3. **Prep** only the new games into new shards; refresh the manifest; roll the val/test months
   forward when a new month completes.
4. If fewer than `min_new_positions` (default 200k) new positions arrived, stop here and log it.
5. **Fine-tune** from `models/best/` on a replay mix: `new_fraction` (default 0.3) newest data,
   the rest sampled from older shards across all sources (prevents forgetting).
6. **Gate:** the candidate must (a) not lose more than 0.3 pp top-1 move-match on any source's test
   set and improve overall or on the elite set, (b) pass SPRT vs current best, and (c) have no NaNs and
   pass the legality smoke test. Write a gate report (Markdown + JSON) in `runs/<id>/`.
7. **Promote** only if the gate passes: copy to `models/best/`, export ONNX, check parity
   (max abs diff of logits < 1e-3 vs PyTorch on 256 positions), append to `models/registry.json`
   (version, parent, timestamp, data window, metrics, gate result). Keep the last 5 checkpoints;
   never delete a promoted one.
8. Release the lock and log a one-paragraph summary.

Provide `ops/com.manticore.cycle.plist.template` (nightly at 03:00) and `ops/run_cycle.sh`, with
install instructions in the README, but **do not install the launchd job yourself**. Ask me first.

## 11. CLI (`cli.py`)

```
manticore ingest [--source lichess_top|lichess_dump|chesscom|twic|all] [--months 2026-10]
manticore prep
manticore train pretrain|finetune [--resume] [--smoke]
manticore eval move-match|calibration|match|ladder [--model PATH]
manticore gate --candidate PATH
manticore cycle
manticore export --model PATH
manticore stats            # games/positions per source, player, month; latest metrics
```

## 12. Testing + quality

- `uv run pytest -q` must pass at the end of every phase; `uv run ruff check` clean.
- Network calls are mocked in unit tests (store small recorded fixtures under `tests/fixtures/`:
  a few real PGNs/NDJSON lines and one chess.com archive JSON). Mark live-network tests
  `@pytest.mark.network` and skip them by default.
- Required tests (minimum): perft via python-chess; move index round-trip + legal mask; colour-flip
  symmetry; filters (each rule); ingest idempotency; dedup across sources; split leakage; dataset
  shapes/dtypes; net forward shapes + masked softmax sums to 1; one training step lowers loss on a
  fixed batch; checkpoint resume reproduces the next loss; MCTS returns legal moves and finds
  mate-in-1; UCI conversation; SPRT math; ONNX parity; "no engine-labelled data" import guard;
  `%eval` comments are stripped.

## 13. Phases (stop and report after each)

1. **Setup:** cleanup from section 1, uv project, config system, paths, git, bench engine check,
   perft data. *Done when:* tests pass, Stockfish answers via python-chess.
2. **Encoding:** moves.py, encode.py with full tests. *Done when:* round-trip and symmetry tests pass.
3. **Ingest:** state/dedup, filters, lichess API, chess.com, dump streamer; verify player handles
   and report which are valid. Do a small live run (e.g. last 2 months for each elite account, top 20
   lichess blitz players' last 500 games, a capped sample of 50k games from one dump month).
   *Done when:* `manticore stats` shows real counts and a second ingest adds 0.
4. **Prep + model + training:** shards, dataset, net, train loop, `--smoke`, then a real short
   pretraining run (~1 hour) on what's ingested. Report positions/sec on MPS, val top-1.
5. **Search + UCI + eval:** MCTS, UCI, move-match, calibration, match runner, SPRT, Stockfish ladder.
   *Done when:* the engine plays a full 20-game match vs the bench engine with no illegal moves.
6. **Continuous loop:** finetune mode, replay, gate, registry, export, `cycle`, ops templates, optional
   TWIC. Run one full cycle end to end and show the gate report.
7. **README:** setup, data sources and their terms/rate limits, how each command works, how to point
   a GUI or lichess-bot at the engine, expected metrics, and known limitations (with nodes=1 it plays
   like a strong human, roughly comparable to the Maia line of work; search adds strength).

## 14. Defaults to put in `config/default.yaml`

```yaml
seed: 1234
device: auto            # mps -> cpu
data:
  min_elo_dump: 2400
  min_base_seconds: 180
  include_bullet: false
  min_plies: 20
  history_plies: 0
  shard_size: 250000
  shuffle_buffer: 200000
  source_weights: {lichess_dump: 0.6, elite: 0.3, lichess_top: 0.1}
model: {blocks: 10, filters: 128, se: true, player_embed_dim: 32, rating_conditioning: false}
train:
  batch_size: 512
  lr: 1.0e-3
  finetune_lr: 2.0e-4
  weight_decay: 1.0e-4
  warmup_steps: 1000
  value_weight: 0.5
  label_smoothing: 0.05
  grad_clip: 1.0
  checkpoint_every: 2000
  val_every: 2000
search: {nodes: 400, c_puct: 2.0, fpu_reduction: 0.25, batch: 32}
cycle: {min_new_positions: 200000, new_fraction: 0.3, keep_checkpoints: 5}
gate: {max_regression_pp: 0.3, sprt: {elo0: 0, elo1: 10, alpha: 0.05, beta: 0.05, max_games: 600}, movetime_ms: 200}
```

When anything here conflicts with what you find (an API changed, a handle is wrong, MPS lacks an op),
pick the sensible fix, note it in the phase report, and keep going.
Final note: keep comments to be limited, do not add overly fluff comments they should be human-like comments and not too extreme like with dashes and equal signs for detailing.
