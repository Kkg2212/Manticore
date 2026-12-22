# Manticore

Manticore is a UCI chess engine trained on human games. A neural network
ranks candidate moves and evaluates positions. Monte Carlo tree search explores
the most promising lines within the time available on the clock.

[Installation](#installation) · [Play](#play) · [WebAssembly](#webassembly) · [Training](#training) · [Benchmarks](#benchmarks) · [Contributing](#contributing) · [Development](#development) · [License](#license)

Run the native engine in a chess GUI, or use the ready-made
[WebAssembly engine](wasm) in Node.js or a browser. The browser build supports
WebGPU acceleration and falls back to the CPU if the GPU becomes unavailable.

## Installation

On macOS or Linux, install [uv](https://docs.astral.sh/uv/) and run the following commands.

```sh
git clone https://github.com/Kkg2212/Manticore.git
cd Manticore
uv python install 3.12
uv sync --locked
uv run manticore --help
```

> [!IMPORTANT]
> The native engine needs **trained weights**, which are not in the repository. Use a
> compatible checkpoint or [train a model](#training). The [WebAssembly engine](#webassembly)
> already contains a trained network and runs without any setup.

## Play

In a UCI chess GUI such as Cute Chess or En Croissant, add
[`bin/manticore-uci`](bin/manticore-uci) as a local engine. The launcher loads
`models/best/model.pt` by default. To use a different checkpoint, set the
`ModelPath` option to its absolute path or pass `--model /path/to/model.pt` at launch.

### Engine options

| Option | Default | Effect |
| --- | --- | --- |
| `Threads` | `1` | Accepted for GUI compatibility. Native search batches positions on one device and ignores this setting. |
| `SyzygyPath` | `data/syzygy` | Points to optional endgame tablebases. |
| `MultiPV` | `1` | Controls how many candidate lines the engine reports. |
| `UCI_ShowWDL` | On | Reports estimated win, draw and loss probabilities. |
| `MoveOverhead` | `30` | Reserves milliseconds for communication delays. |

Set `MultiPV` to `3` to compare the engine's three leading lines during analysis.
The [WebAssembly guide](wasm/README.md) covers browser-specific settings,
including GPU selection and batch size.

Use the engine for offline play, analysis or permitted bot games. Keep engine
assistance out of live human competition.

## WebAssembly

The [`wasm`](wasm) folder contains a prebuilt engine in two files,
[`manticore.js`](wasm/manticore.js) and [`manticore.wasm`](wasm/manticore.wasm). The
network weights are inside the `.wasm`, so Python, PyTorch and a model download are not
needed. Keep the two files together in the same folder.

```sh
node wasm/manticore.js     # speaks UCI on stdin/stdout, like `node stockfish.js`
```

In a browser, load `manticore.js` as a Web Worker and send it UCI commands. The
[WebAssembly guide](wasm/README.md) covers browser use, GPU settings and how to rebuild
the files from your own model.

## Training

Manticore collects games from Chess.com and Lichess, filters duplicates and
splits games by month. A residual network learns two tasks from each position.
The **policy head** predicts the move played, and the **value head** estimates
the game outcome. Search uses the policy to prioritise moves and the value to
evaluate the positions it reaches. Optional fine-tuning uses Stockfish evaluations
and move choices from training positions. The engine runs independently of
Stockfish during play.

Review [data and training settings](config/default.yaml) and the
[player list](config/players.yaml) before starting. The default collection can
fetch full account histories. For optional Lichess authentication, copy
[`.env.example`](.env.example) to `.env` and keep credentials local.

### Train and evaluate a first model

```sh
uv run manticore ingest
uv run manticore stats
uv run manticore prep
uv run manticore train pretrain --run-id baseline
uv run manticore eval move-match --model models/checkpoints/baseline/best.pt
uv run manticore eval calibration --model models/checkpoints/baseline/best.pt
```

Move matching measures how often the network predicts the recorded move.
Calibration checks whether predicted outcomes agree with observed results.
After reviewing both reports, set the first model as the default for play.

```sh
uv run manticore promote --model models/checkpoints/baseline/best.pt
```

### Update an existing model

Run `uv run manticore cycle` to collect new games and prepare training data.
When enough new positions are available, the cycle fine-tunes a challenger and
tests it against the current model. Only a passing challenger becomes the new
default. Previous versions remain in `models/versions/`.

To evaluate a separately trained challenger and promote it if it passes, run

```sh
uv run manticore gate --candidate /path/to/challenger.pt --promote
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
strength is measured separately. To run the strength ladder, install Node.js
and npm, then set up the optional [Stockfish.js 19](https://github.com/nmrugg/stockfish.js)
opponent (GPLv3) once from the repository root.

```sh
mkdir -p bench
npm install --prefix bench --ignore-scripts --no-save --no-package-lock stockfish@19.0.2
cp bench/node_modules/stockfish/bin/stockfish-19.js bench/stockfish.js
cp bench/node_modules/stockfish/bin/stockfish-19.wasm bench/stockfish.wasm
```

Run `uv run manticore eval ladder` with an active model. Compare results
under the same time control, hardware and search settings.

## Contributing

Anyone can help make Manticore stronger. A missed tactic, a reproducible
time loss or a faster way to evaluate positions is a good place to start.

1. [Report an issue](https://github.com/Kkg2212/Manticore/issues/new) with a
   position and steps to reproduce it, or [fork the repository](https://github.com/Kkg2212/Manticore/fork)
   and make a change on a new branch.
2. Run the [development checks](#development). For strength or speed claims,
   include a comparison against the current engine under the same conditions.
3. Open a pull request against `main`. **@Kkg2212 reviews and approves
   contributions before merge.**

The [contribution guide](CONTRIBUTING.md) covers setup, regression tests,
paired matches and submitting a pull request. The default tests run without
a trained checkpoint.

## Development

```sh
uv run pytest -q
uv run ruff check src tests
```

The [Python source](src/manticore) contains the training pipeline, evaluation
tools and [UCI implementation](src/manticore/engine/uci.py). See the
[test suite](tests) for examples.

Manticore uses [PyTorch](https://pytorch.org/) for training and
[python-chess](https://github.com/niklasf/python-chess) for chess rules and game
formats. The benchmark uses [Stockfish.js](https://github.com/nmrugg/stockfish.js).

## License

Manticore is released under the [MIT License](LICENSE).
