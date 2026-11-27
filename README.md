<div align="center">

# ♞ HumanNet

**A chess engine that learned only from people.**

A neural network trained on 3.7 million human games: grandmasters, titled online players
and over-the-board history from 1848 onwards. It never sees an engine's opinion. It plays
through UCI, keeps learning from new games, and only replaces itself when a challenger
proves it's better.

![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-MPS%20%7C%20CUDA%20%7C%20CPU-EE4C2C?logo=pytorch&logoColor=white)
![UCI](https://img.shields.io/badge/protocol-UCI-2b2b2b)
![Tests](https://img.shields.io/badge/tests-442%20passing-2ea44f)
![Training data](https://img.shields.io/badge/training%20data-100%25%20human-8A2BE2)

[Quick start](#-quick-start) •
[How it works](#-how-it-works) •
[How strong is it?](#-how-strong-is-it) •
[Play against it](#-play-against-it) •
[Commands](#-command-reference) •
[Continuous learning](#-continuous-learning) •
[Limitations](#-known-limitations)

</div>

---

## 🤔 Why?

Most engines are trained to find the *best* move. HumanNet is trained to find the move a
*strong human* would play, and to play it the way they would.

That changes what you get:

- **It predicts real moves.** Given a position from a game it has never seen, its first
  choice matches the grandmaster's actual move **56%** of the time, and the real move is in
  its top three **84%** of the time.
- **It plays like a person.** Turn on `HumanMode` and it answers with pure intuition: one
  glance at the board, no calculation. That's strong club-to-master chess, mistakes and all.
- **It can think, too.** Switch search on and the same network plays around **2630** on
  Stockfish's rating scale.
- **It can imitate someone.** Ask it to play as Carlsen, Nakamura, Caruana,
  Praggnanandhaa or Firouzja. (The style signal is still weak; see
  [limitations](#-known-limitations).)

> [!IMPORTANT]
> **Human-only is a hard rule, and the tests enforce it.** Every training label (the move
> played, the game result) comes from a game between humans. No engine labels positions,
> generates moves or plays self-play games for training. Stockfish lives in `bench/` as a
> benchmark opponent only, and a test fails if any training code so much as imports it.

---

## ⚡ Quick start

You need macOS (or Linux), [uv](https://docs.astral.sh/uv/) and Node.js. Node is only for
the benchmark engine.

```sh
git clone <repo-url> Engine && cd Engine
uv python install 3.12
uv sync
cp .env.example .env          # optional: a lichess token and your own User-Agent
uv run pytest -q              # 442 tests, about a minute
```

Got a trained model? Point a chess GUI at `bin/humannet-uci` and play
([details](#-play-against-it)). Starting from zero, the whole pipeline is six commands:

```sh
uv run humannet ingest                    # fetch human games (chess.com, lichess)
uv run humannet prep                      # turn them into training shards
uv run humannet train pretrain            # train the network
uv run humannet eval move-match           # how often does it play the human move?
uv run humannet promote --model models/checkpoints/<run>/best.pt
uv run humannet cycle                     # from now on: learn from new games
```

---

## 🧠 How it works

```mermaid
flowchart LR
    A["Human games<br/>chess.com · lichess · PGN files"] --> B["ingest<br/>filter · dedup"]
    B --> C["prep<br/>shards, split by month"]
    C --> D["train<br/>ResNet policy + value"]
    D --> E["gate<br/>sanity · move-match · SPRT"]
    E -->|passes| F["models/best"]
    F --> G["UCI engine<br/>MCTS or HumanMode"]
    F -. nightly cycle .-> B
```

<details>
<summary><b>1. Ingest: collect human games, and only human games</b></summary>

<br/>

Games come from five places:

| Source | What it is |
|---|---|
| **chess.com** | Full public archives of the five elite players |
| **lichess (elite)** | Verified lichess accounts of the same players |
| **lichess (top)** | The current blitz, rapid and classical leaderboards, top 20 each |
| **lichess database** | Monthly dumps, filtered to games where both players are 2400+ |
| **Your PGN files** | Anything you drop into `data/import/`, e.g. Lumbra's Gigabase |

Every game passes the same named, unit-tested filters: standard chess, rated, at least
20 plies, at least 3 minutes base time, finished normally or on time, both players known.
Games against BOT accounts, engine-named "players" in old PGNs, and correspondence games
(where engines are allowed or can't be ruled out) are never stored. Engine evaluations
(`%eval`) are stripped from every game.

The same game arriving from two sources under different spellings ("Carlsen,M" vs
"Magnus Carlsen") is stored once. Ingest is idempotent: run it twice and the second run
adds nothing.

</details>

<details>
<summary><b>2. Prep: positions on disk, split by time</b></summary>

<br/>

Each position becomes a compact 78-byte record: the board, castling, en passant,
repetitions, the move that was played, the result, and who played it. It is always stored
from the side to move's point of view, so a position and its colour-mirrored twin look
identical to the network.

Splits are **by month, never at random**. Each source's newest month is `test`, the month
before is `val`, everything older is `train`. A game lives in exactly one month, so no game
can leak from training into evaluation, and a test enforces that.

</details>

<details>
<summary><b>3. Train: one network, two heads</b></summary>

<br/>

A 10-block, 128-filter ResNet with squeeze-excitation (3.5M parameters):

- **Policy head:** 4,672 logits, one per possible move (AlphaZero's 8×8×73 layout).
  Illegal moves are masked out.
- **Value head:** win / draw / loss for the side to move.
- **Player embedding:** a learned 32-number fingerprint per elite player, added to the
  trunk. Id 0 means "a generic strong human".

The loss is cross-entropy on the human's move plus half the cross-entropy on the game's
result. AdamW, cosine schedule, bf16 on Apple's MPS. Training streams from disk and never
needs more than a few GB of RAM. Runs are fully resumable: a resumed run replays exactly
the batches the original would have seen.

The current model saw 317 million positions in 29.5 hours on an M5 MacBook, at about
3,000 positions per second.

</details>

<details>
<summary><b>4. Search: thinking with the network</b></summary>

<br/>

PUCT Monte Carlo tree search, the AlphaZero recipe. The policy suggests moves, the value
head judges positions, and visits pile up on the moves that hold up. Leaves are evaluated
in batches of 32 on the GPU, with a transposition cache and tree reuse between moves.

In **HumanMode** the search is skipped: the engine plays straight from the policy,
optionally sampling with a temperature. That's the "plays like a human" setting.

</details>

<details>
<summary><b>5. Gate: a new model has to earn its place</b></summary>

<br/>

A candidate replaces the current best only if it passes, in order:

1. **Sanity:** finite weights, finite outputs, and a legal move in 30 random positions
   through the real UCI engine.
2. **Move-match:** on every source's test set, top-1 accuracy may not drop by more than
   0.3 points, and it must improve overall or on the elite players' games.
3. **SPRT:** a match against the current best (up to 600 games, 200 ms per move, paired
   openings from held-out games) that must conclude the candidate is stronger.

Passing models are versioned forever in `models/versions/`, exported to ONNX (checked
against PyTorch to within 1e-3) and logged in `models/registry.json`.

</details>

---

## 📊 How strong is it?

All numbers are for the current best model (`v0001`) on held-out games it never trained on.

### Does it play the human move?

| | Top-1 | Top-3 |
|---|:---:|:---:|
| **All 4.8M test positions** | **55.9%** | **84.4%** |
| Opening (first 15 plies) | 60.4% | 88.9% |
| Middlegame | 54.1% | 82.4% |
| Endgame | 56.1% | 84.7% |
| With 400 nodes of search (2,000 positions) | 60.4% | 86.6% |

For context, the [Maia](https://maiachess.com) project, the best-known human-move
predictor, reports around 50–53% for club players. Grandmaster moves are harder to predict:
there are more good options and more preparation behind them.

### How well does it play?

Games against Stockfish 19 limited with `UCI_Elo`, 200 ms per move, 20 games per level in
colour-swapped pairs:

| Mode | vs 1500 | vs 2000 | vs 2500 | Estimated rating |
|---|:---:|:---:|:---:|:---:|
| **Search** | 20 / 0 / 0 | 17 / 3 / 0 | 13 / 4 / 3 | **≈ 2630** (2476–2783) |
| **HumanMode** (no search) | 13 / 5 / 2 | 3 / 5 / 12 | 2 / 6 / 12 | **≈ 1904** (1776–2031) |

In a separate 20-game match against Stockfish at 2800 it drew 12 and lost 8. There were
zero illegal moves and zero crashes across all 140 games.

> [!NOTE]
> These ratings are on Stockfish's `UCI_Elo` scale, which is anchored to computer rating
> lists, at a fast time control. They are a rough guide, **not** FIDE or lichess ratings.

### Is its evaluation honest?

When the value head says a position scores 70%, players in that position score about 69%.
Its expected calibration error is 0.013 (0 is perfect), and its Brier score is 0.543,
against 0.609 for always guessing the average result.

---

## 🎮 Play against it

`bin/humannet-uci` speaks UCI, so any chess GUI can run it. With no arguments it plays with
`models/best/model.pt`.

| GUI | How |
|---|---|
| **En Croissant** | Engines → Add new → Local → pick `bin/humannet-uci` |
| **Cute Chess** | Tools → Settings → Engines → **+** → command `bin/humannet-uci` |

### Engine options

| Option | Default | What it does |
|---|---|---|
| `HumanMode` | off | One network call per move, no search. Plays like a person |
| `Temperature` | 0 | With HumanMode: 0 always plays the top move, 1 samples like a human would |
| `Player` | generic | Play in the style of `carlsen`, `nakamura`, `caruana`, `praggnanandhaa` or `firouzja` |
| `Nodes` | 400 | Search size per move. More is stronger and slower |
| `MultiPV` | 1 | Show several candidate lines |
| `UCI_ShowWDL` | on | Report win/draw/loss chances alongside the score |
| `MoveOverhead` | 30 | Milliseconds held back per move for GUI or network lag |
| `ModelPath` | best model | Play with a different checkpoint |

> [!TIP]
> **The most human setting:** `HumanMode` on, `Temperature` 1. Every move is sampled from
> what strong humans actually play in that position, so it varies its openings, sets
> practical problems, and sometimes blunders.

<details>
<summary><b>Recipes: time controls, scores and a lichess BOT</b></summary>

<br/>

**Time controls.** `go wtime/btime/winc/binc` uses about 1/30 of the remaining time plus
80% of the increment. `go movetime` and `go nodes` are exact. `go infinite` runs until
`stop`.

**Scores.** The engine reports centipawns converted from its win/loss expectation `q`:
`cp = 90 × tan(1.5637541897 × q)`. That gives 89 cp at q = 0.5 and 546 cp at q = 0.9.

**A lichess BOT account.** Run it with
[lichess-bot](https://github.com/lichess-bot-devs/lichess-bot):

1. Create a **new** lichess account (upgrading to BOT is permanent and needs an account
   with no games played) and a token with the `bot:play` scope.
2. In lichess-bot's `config.yml`, set the engine `dir` to this repo's `bin/`, `name` to
   `humannet-uci` and `protocol` to `uci`. Engine options go under `uci_options`, e.g.
   `HumanMode: true`.
3. Start lichess-bot. Your engine now accepts challenges as a BOT.

</details>

> [!CAUTION]
> HumanNet is for analysis, research, GUIs and BOT accounts. Using it to play for you in
> games against people is cheating, and this project deliberately ships nothing that
> would help with that.

---

## 🛠 Command reference

Every command takes `--config FILE` (extra YAML layered on top of the defaults) and
`--set section.key=value` (one override). Both can be repeated.

### Data

| Command | What it does |
|---|---|
| `humannet ingest` | Fetch new games from chess.com, lichess elite accounts and the lichess leaderboards |
| `humannet ingest --source lichess_dump --months 2026-10 --max-gb 1.5` | Stream one month of the lichess database (keeps only the 2400+ games) |
| `humannet ingest --source local` | Import every PGN in `data/import/` |
| `humannet verify-players` | Re-check the elite accounts in `config/players.yaml` |
| `humannet maintain` | Re-apply the human-only rules to stored games and remove duplicates |
| `humannet prep [--rebuild]` | Turn stored games into training shards (incremental by default) |
| `humannet stats` | Games and positions by source, player and month; promoted models; the last cycle |

### Training and evaluation

| Command | What it does |
|---|---|
| `humannet train pretrain --steps 20000` | Train from scratch |
| `humannet train finetune --steps 5000` | Continue from `models/best/model.pt` with a lower learning rate |
| `humannet train pretrain --smoke` | A 200-step end-to-end check in under two minutes |
| `humannet train ... --resume [RUN]` | Continue a run exactly where it stopped |
| `humannet eval move-match` | Top-1/top-3 against real human moves, by source, player, rating and phase |
| `humannet eval calibration` | How honest the value head is |
| `humannet eval match --elo 2000` | A match against the benchmark engine (PGNs in `runs/`) |
| `humannet eval ladder` | Matches at UCI_Elo 1500/2000/2500 giving a rough rating |

### Models

| Command | What it does |
|---|---|
| `humannet promote --model PATH` | Make a checkpoint the best model by hand (the first one) |
| `humannet gate --candidate PATH [--promote]` | Run the full gate against the current best |
| `humannet cycle [--skip-ingest] [--force]` | One round of continuous learning ([below](#-continuous-learning)) |
| `humannet export --model PATH` | Write an ONNX file and check it against PyTorch |

Reports, PGNs and metrics land in `runs/<name>/`. Each training run writes
`metrics.jsonl` and keeps its checkpoints in `models/checkpoints/<run>/`.

---

## 🔁 Continuous learning

One command, `humannet cycle`, keeps the engine up to date:

```
 lock ─► ingest new games ─► prep ─► enough new data? ─► fine-tune ─► gate ─► promote
                                          │ no                          │ fail
                                          └──► wait for tomorrow        └──► keep the current best
```

- **Fine-tuning replays the past.** 30% of each batch comes from data the best model has
  never seen; the rest is replayed from older games of every source, so it doesn't forget.
- **It waits for real news.** Below 200,000 new training positions it stops early. Games
  from the current month sit in the test split until the month is over, so they never leak
  into training.
- **Nothing is lost.** Every promoted model stays in `models/versions/vNNNN/`, and every
  cycle (even the ones that just waited) adds a summary line to `runs/cycles.jsonl`.

**First run:** promote a starting model by hand, then cycle.

```sh
uv run humannet promote --model models/checkpoints/pretrain-full/best.pt
uv run humannet cycle
```

<details>
<summary><b>Run it every night with launchd (macOS)</b></summary>

<br/>

`ops/run_cycle.sh` runs one cycle under `caffeinate` and logs to
`runs/logs/cycle-<time>.log`. The template in `ops/` schedules it for 03:00. Nothing is
installed for you. To install:

```sh
sed -e "s|__ROOT__|$PWD|g" -e "s|__HOME__|$HOME|g" ops/com.humannet.cycle.plist.template \
    > ~/Library/LaunchAgents/com.humannet.cycle.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.humannet.cycle.plist
launchctl kickstart gui/$(id -u)/com.humannet.cycle      # optional: run one now
```

To remove it: `launchctl bootout gui/$(id -u)/com.humannet.cycle`, then delete the plist.

If the Mac is asleep at 03:00, the job runs when it wakes. A night without enough new data
takes a few minutes. A full fine-tune plus gate keeps the GPU busy for about 30–40 minutes,
and the SPRT match can add a few hours of lighter load.

</details>

---

## 🌐 Data sources and their rules

| Source | Access | Rate limits we respect | Terms |
|---|---|---|---|
| [lichess API](https://lichess.org/api) | Public, token optional | One request at a time across the whole app; on HTTP 429 wait 60 s, then back off | [API terms](https://lichess.org/api) |
| [lichess database](https://database.lichess.org) | Monthly `.pgn.zst`, ~30 GB each | Streamed and filtered on the fly; never stored whole; resumable | CC0 (public domain) |
| [chess.com PubAPI](https://www.chess.com/news/view/published-data-api) | Public, read-only | Sequential requests only; responses cached by ETag; only the current month refetched | Public data, read-only |
| Your PGN files | Local | – | Whatever licence came with them, e.g. Lumbra's Gigabase |

Every HTTP request carries the User-Agent from `HUMANNET_USER_AGENT` (default
`humannet/0.1`). Keep personal details out of it. Secrets live in `.env`, which git
ignores.

---

## ⚙️ Configuration

Every tunable lives in [`config/default.yaml`](config/default.yaml), with a comment on
each. Some you might change:

| Setting | Default | Meaning |
|---|---|---|
| `data.min_elo_dump` | 2400 | Both players must be at least this strong (lichess dump) |
| `data.source_weights` | see file | How often each source is sampled during training |
| `model.blocks` / `model.filters` | 10 / 128 | Network size |
| `train.batch_size` | 512 | Halved automatically if the GPU runs out of memory |
| `search.nodes` | 400 | Default search size |
| `cycle.min_new_positions` | 200,000 | New training data needed before a fine-tune |
| `cycle.new_fraction` | 0.3 | Share of new data in each fine-tune batch |
| `gate.sprt.max_games` | 600 | Longest gate match |

The elite players and their verified accounts are in
[`config/players.yaml`](config/players.yaml). See the effective config at any time with
`uv run humannet config`.

---

## 📁 Project layout

```
Engine/
├── bin/humannet-uci        UCI launcher for chess GUIs
├── bench/                  Stockfish 19 (WASM): benchmark opponent only
├── config/                 default.yaml (every setting), players.yaml (elite accounts)
├── ops/                    nightly launchd template + run_cycle.sh
├── src/humannet/
│   ├── ingest/             chess.com, lichess API + database, local PGNs, filters, dedup
│   ├── prep/               position encoding, move index, shards, streaming dataset
│   ├── model/              the network, checkpoints, ONNX export
│   ├── train/              training loop, metrics, replay mixing
│   ├── engine/             MCTS, batched evaluator, UCI front-end
│   ├── eval/               move-match, calibration, matches, SPRT, ladder, gate
│   ├── cycle.py            one continuous-learning round
│   ├── registry.py         promoted model versions
│   └── cli.py              the `humannet` command
├── tests/                  442 tests (pytest)
├── data/                   games, shards, state DB         (gitignored)
├── models/                 checkpoints, versions, best     (gitignored)
└── runs/                   logs, metrics, reports, PGNs    (gitignored)
```

---

## 🧪 Development

```sh
uv run pytest -q              # the suite; network calls are mocked with recorded fixtures
uv run pytest --network       # also hit the live APIs
uv run ruff check             # lint
uv run ruff format            # format
```

The tests cover what matters most:
- perft and move-index round trips;
- colour-flip symmetry;
- every filter rule;
- ingest idempotency and cross-source dedup;
- no game leaking across splits;
- a training step lowering the loss, and exact resume;
- legal moves and mate-in-1 from the search;
- a full UCI conversation;
- SPRT maths against known values;
- ONNX parity;
- the import guard that keeps engines out of training code.

---

## ⚠️ Known limitations

- **Player styles are faint.** Telling the network "you are Carlsen" changes its move
  predictions by less than a point. The elite data is a small slice of the whole.
- **The value head has selection bias.** It rates 1.b3 above 1.e4, because the strong
  players who choose 1.b3 tend to win. In search mode it may open 1.b3 as White.
- **It doesn't know the time control.** It overpredicts draws in online games (20% vs 14%)
  and underpredicts them over the board (27% vs 49%).
- **The network is small.** At 3.5M parameters, accuracy had flattened by the end of
  pretraining; a bigger network is the next lever, not more training.
- **The first fine-tune didn't beat its parent.** The first live cycle came out 0.12
  points worse on every source and the gate rightly rejected it. A lower fine-tune learning
  rate is the likely fix.
- **Ratings are approximate.** They come from 20-game matches on Stockfish's scale, not
  from rated play against humans.
- **Built for one laptop.** It is tuned for an Apple-silicon Mac with 16 GB of RAM. CUDA
  and CPU work, but they have seen far less testing.

---

## 🙏 Acknowledgements

- [AlphaZero](https://www.science.org/doi/10.1126/science.aar6404) and
  [Leela Chess Zero](https://lczero.org) for the network and search recipe.
- [Maia Chess](https://maiachess.com) for showing that human-move prediction is its own
  worthwhile goal.
- [lichess.org](https://lichess.org) for an open API and a public-domain game database.
- [chess.com](https://www.chess.com) for its published-data API.
- [python-chess](https://python-chess.readthedocs.io) for move generation, PGN and UCI.
- [Stockfish](https://stockfishchess.org) as the benchmark opponent, and only that.
- The players. Every move this engine knows, a human played first.

<div align="center">
<br/>
<sub>No license file yet: all rights reserved by default.</sub>
</div>
