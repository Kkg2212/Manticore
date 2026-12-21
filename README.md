# Manticore

A UCI chess engine that learns from human games. Manticore can predict a player's
next move directly or use Monte Carlo tree search to explore how the game might unfold.

[Installation](#installation) · [Play](#play) · [Training](#training) · [Benchmarks](#benchmarks) · [Development](#development)

| Mode | How it chooses a move | Useful for |
| --- | --- | --- |
| **Search** (default) | Explores candidate lines using the network's move probabilities and position evaluations. | Playing games and analysing variations |
| **HumanMode** | Selects a move from a single network prediction. | Studying human choices and comparing player styles |

Both modes use the same checkpoint. The Python package, command-line tool and UCI
launcher retain the original `humannet` name. Chess GUIs display the engine as HumanNet.

## Installation

On macOS or Linux, install [uv](https://docs.astral.sh/uv/) and run the following commands.

```sh
git clone https://github.com/Kkg2212/Manticore.git
cd Manticore
uv python install 3.12
uv sync --locked
uv run humannet --help
```

> [!IMPORTANT]
> The repository includes the engine and training code. **Trained weights are required
> for play** and must be supplied separately. Use a compatible
> checkpoint or [train a model](#training).

## Play

In a UCI chess GUI such as Cute Chess or En Croissant, add
[`bin/humannet-uci`](bin/humannet-uci) as a local engine. The launcher loads
`models/best/model.pt` by default. To use a different checkpoint, set the
`ModelPath` option to its absolute path or pass `--model /path/to/model.pt` at launch.

### Engine options

| Option | Default | Effect |
| --- | --- | --- |
| `HumanMode` | Off | Bypasses search and uses the network's move probabilities directly. |
| `Temperature` | `0` | Selects the top move at zero. Set to `1` in HumanMode to sample from the predicted distribution. |
| `Player` | `generic` | Conditions predictions on a player identifier from [players.yaml](config/players.yaml). |
| `Nodes` | `400` | Sets the default search budget per move. |
| `MultiPV` | `1` | Controls how many candidate lines the engine reports. |
| `UCI_ShowWDL` | On | Reports estimated win, draw and loss probabilities. |
| `MoveOverhead` | `30` | Reserves milliseconds for communication delays. |

For a repeatable comparison, load the same position twice with `Temperature` set
to `0`. Try HumanMode first, then turn it off to see whether search changes the
network's first choice.

Use the engine for offline play, analysis or permitted bot games. Keep engine
assistance out of live human competition.

## Training

Manticore collects games from Chess.com and Lichess, filters duplicates and
splits games by month. A residual network learns two tasks from each position.
The **policy head** predicts the move played, and the **value head** estimates
the game outcome. Search uses the policy to prioritise moves and the value to
evaluate the positions it reaches.

Review [data and training settings](config/default.yaml) and the
[player list](config/players.yaml) before starting. The default collection can
fetch full account histories. For optional Lichess authentication, copy
[`.env.example`](.env.example) to `.env` and keep credentials local.

### Train and evaluate a first model

```sh
uv run humannet ingest
uv run humannet stats
uv run humannet prep
uv run humannet train pretrain --run-id baseline
uv run humannet eval move-match --model models/checkpoints/baseline/best.pt
uv run humannet eval calibration --model models/checkpoints/baseline/best.pt
```

Move matching measures how often the network predicts the recorded move.
Calibration checks whether predicted outcomes agree with observed results.
After reviewing both reports, set the first model as the default for play.

```sh
uv run humannet promote --model models/checkpoints/baseline/best.pt
```

### Update an existing model

Run `uv run humannet cycle` to collect new games and prepare training data.
When enough new positions are available, the cycle fine-tunes a challenger and
tests it against the current model. Only a passing challenger becomes the new
default. Previous versions remain in `models/versions/`.

To evaluate a separately trained challenger and promote it if it passes, run

```sh
uv run humannet gate --candidate /path/to/challenger.pt --promote
```

## Benchmarks

An earlier training run reported the following move prediction results on
4.8 million held-out positions. Top-3 counts a match when the recorded move
appears among the network's three highest-ranked choices.

| Game phase | Top-1 | Top-3 |
| --- | ---: | ---: |
| Opening (first 15 plies) | 60.4% | 88.9% |
| Middlegame | 54.1% | 82.4% |
| Endgame | 56.1% | 84.7% |
| **Overall** | **55.9%** | **84.4%** |

These figures describe one checkpoint's agreement with human moves. Playing
strength is measured separately. To benchmark the active model against the
[bundled Stockfish.js opponent](bench/README.md), install Node.js and run
`uv run humannet eval ladder`. Compare results under the same time control,
hardware and search settings.

## Development

```sh
uv run pytest -q
uv run ruff check src tests
```

The [Python source](src/humannet) contains the training pipeline, evaluation
tools and [UCI implementation](src/humannet/engine/uci.py). See the
[test suite](tests) for examples and [ops](ops) for scheduled training scripts.

Manticore uses [PyTorch](https://pytorch.org/) for training and
[python-chess](https://github.com/niklasf/python-chess) for chess rules and game
formats. The benchmark uses [Stockfish.js](https://github.com/nmrugg/stockfish.js).
