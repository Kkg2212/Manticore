# HumanNet in WebAssembly

`dist/humannet.js` + `dist/humannet.wasm`: the best model as a standalone UCI engine, packaged
the way Stockfish.js is. No Python, PyTorch or ONNX Runtime needed: the network weights
(float16, 22 MB) are inside the `.wasm`. Keep the two files together and named as they are;
the loader looks for the `.wasm` next to itself.

## Build

```sh
brew install emscripten        # once
wasm/build.sh                  # models/best/model.pt; or wasm/build.sh path/to/model.pt
uv run python wasm/check_parity.py   # network output against PyTorch on 200 positions
```

## Use

**Node** (UCI on stdin/stdout, like `node stockfish.js`):

```sh
node wasm/dist/humannet.js
```

A GUI or python-chess can run `node /full/path/to/humannet.js` as the engine command.

**Browser** (a Web Worker, like Stockfish.js):

```js
const engine = new Worker("humannet.js");
engine.onmessage = (e) => console.log(e.data);  // one UCI line per message
engine.postMessage("uci");
engine.postMessage("position startpos moves e2e4");
engine.postMessage("go movetime 1000");
```

Threads need `SharedArrayBuffer`, so the page must be served with
`Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`
(the same requirement as Stockfish.js's multithreaded build).

**Node as a library**: `const engine = require("./humannet.js")`, then
`engine.addMessageListener(line => ...)` and `engine.postMessage("uci")`.

## What is inside

| part | source |
|---|---|
| tree search, move generator, game ends, input planes, cache | `src/humannet/engine/hnsearch.c`, compiled unchanged (move priors kept as float: WebAssembly has no float16) |
| network | `wasm/nn.c`: GenericNet (batch norm and the generic player folded in) on the CPU, WASM SIMD, Winograd F(4x4,3x3) convolutions (SIMD transforms), a pthread pool |
| UCI, clock plan, stopping rules, output | `wasm/engine.c`: ports of `engine/uci.py`, `engine/timeman.py` and `NativeMCTS.search` |
| I/O glue | `wasm/post.js` |

Search settings are those of `config/default.yaml` (c_puct 0.8 instead of 1.2, tuned for WASM node counts; policy temperature 1.6,
contempt 0.15, twofold draws, time scale 2.5).

Options: `MultiPV`, `Threads` (default: all logical cores), `MoveOverhead`, `UCI_ShowWDL`
and `Batch` (leaves per network run, default 4). Extra commands: `bench` (network speed)
and `nneval fen <fen>` (raw network output, used by `check_parity.py`).

Not included: Syzygy tablebases (about 1 GB of files) and Chess960.

## Speed and strength

The native engine runs the network on the Apple Neural Engine; WebAssembly can only use the
CPU, and this network (15 blocks x 192 filters, about 0.66 billion multiply-adds per
position) is far heavier than Stockfish's NNUE. On an M5 with 10 threads it evaluates about
270-380 positions per second (batch 4-16), against about 7,000 nodes per second natively:
at 200 ms per move that is a median of 57 nodes per move instead of about 1,370, which costs
a lot of strength.

Measured on 2026-12-12 (M5, 10 threads, 200 ms per move, 90 games against Stockfish 19 with
`UCI_Elo`, colour-swapped pairs): 27/1/2 against 2000, 20/3/7 against 2300, 7/11/12 against
2600, about **2490** (95% range 2390-2585) on Stockfish's scale, against about 2910 for the
native engine under the same conditions. No illegal moves, crashes or time losses.

Update 2026-12-13, after Winograd F(4x4,3x3), vectorised transforms, a finer-grained thread
pool and c_puct 0.8 (tuned by self-play: +26 Elo over 160 games against 1.2): about 465
positions per second at batch 4 and 620 at batch 16 (was 266 and 364), a median of 103 nodes
per move (was 54). Same 90-game test: 25/3/2 against 2000, 23/2/5 against 2300, 12/10/8
against 2600, about **2570** (95% range 2480-2670; runs/elo-20261213-wasm2), +78 on the
previous build. Parity with PyTorch unchanged (200/200 top moves). Self-play also found no gain
from policy temperature 1.2 or 1.0, Batch 8, or c_puct 0.6 or 2.0.
