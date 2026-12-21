# Manticore in WebAssembly

`dist/manticore.js` + `dist/manticore.wasm`: the best model as a standalone UCI engine, packaged
the way Stockfish.js is. No Python, PyTorch or ONNX Runtime needed: the network weights
(float16, 22 MB) are inside the `.wasm`. Keep the two files together and named as they are;
the loader looks for the `.wasm` next to itself.

## Build

```sh
brew install emscripten        # once
wasm/build.sh                  # models/best/model.pt; or wasm/build.sh path/to/model.pt
uv run python wasm/check_parity.py   # network output against PyTorch on 200 positions
RELAXED=1 wasm/build.sh        # opt-in: relaxed-SIMD build (see below)
```

The default build uses plain WASM SIMD and loads everywhere. `RELAXED=1` adds relaxed-SIMD
fused multiply-add: about 1.4x faster on the CPU (bench at batch 16: ~915 positions/s against
~620), but browsers without relaxed SIMD cannot load that `.wasm` at all. Chrome, Edge and Node
load it; Safari 27 does not. It changes nothing when the network runs on the GPU.

## Use

**Node** (UCI on stdin/stdout, like `node stockfish.js`):

```sh
node wasm/dist/manticore.js
```

A GUI or python-chess can run `node /full/path/to/manticore.js` as the engine command.

**Browser** (a Web Worker, like Stockfish.js):

```js
const engine = new Worker("manticore.js");
engine.onmessage = (e) => console.log(e.data);  // one UCI line per message
engine.postMessage("uci");
engine.postMessage("position startpos moves e2e4");
engine.postMessage("go movetime 1000");
```

Threads need `SharedArrayBuffer`, so the page must be served with
`Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`
(the same requirement as Stockfish.js's multithreaded build).

**Node as a library**: `const engine = require("./manticore.js")`, then
`engine.addMessageListener(line => ...)` and `engine.postMessage("uci")`.

**GPU**: in a browser with WebGPU the network runs on the GPU automatically (the `.js` and
`.wasm` are the same files; the WebGPU code is inside `manticore.js`). On start the engine prints
`info string network on the GPU (<adapter>)`, or `info string GPU not used: <reason>` and uses
the CPU. If the GPU errors, the device is lost, or a batch takes over 5 s during a game, it
switches to the CPU and says so. Node has no WebGPU and always uses the CPU. `setoption name GPU value false` forces the CPU.

## What is inside

| part | source |
|---|---|
| tree search, move generator, game ends, input planes, cache | `src/manticore/engine/search.c`, compiled unchanged (move priors kept as float: WebAssembly has no float16) |
| network | `wasm/nn.c`: GenericNet (batch norm and the generic player folded in) on the CPU, WASM SIMD, Winograd F(4x4,3x3) convolutions (SIMD transforms), a pthread pool |
| UCI, clock plan, stopping rules, output | `wasm/engine.c`: ports of `engine/uci.py`, `engine/timeman.py` and `NativeMCTS.search` |
| network on the GPU | `wasm/gpu.js` (appended to `manticore.js`): WebGPU/WGSL kernels for the input convolution, Winograd transforms, a tiled batched GEMM, squeeze-excitation and the value head, using the same prepared weights as `nn.c` (the Winograd weights and intermediate tiles stored as float16, unpacked to float32 for the arithmetic; no optional WebGPU feature needed); the search keeps one batch in flight on the GPU while it gathers the next |
| I/O glue | `wasm/post.js` |

Search settings are those of `config/default.yaml` (except c_puct, tuned by self-play for the node counts here: 0.8 on the
CPU, 1.2 on the GPU; policy temperature 1.6,
contempt 0.15, twofold draws, time scale 2.5).

Options: `MultiPV`, `Threads` (default: all logical cores), `MoveOverhead`, `UCI_ShowWDL`,
`Batch` (leaves per network run; default 0 = auto: 4 on the CPU, 16 on the GPU), `GPU`
(default true: use WebGPU when the browser has it) and, for tuning, `CPuct` (default 0 = by
backend), `FPU` and `PolicyTemp` (each x100). Extra commands: `bench` (network speed)
and `nneval fen <fen>` (raw network output, used by `check_parity.py`).

Not included: Syzygy tablebases (about 1 GB of files) and Chess960.

## Speed and strength

The native engine runs the network on the Apple Neural Engine; WebAssembly alone can only use
the CPU (WebGPU, below, lifts that in browsers), and this network (15 blocks x 192 filters, about 0.66 billion multiply-adds per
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

Update 2026-12-13, WebGPU: in headless Brave on the M5's GPU the network runs at about
3,500-3,900 positions per second (CPU in the same browser: about 500), with parity unchanged
(200/200 top moves on the GPU). 200 ms per move, Batch auto (16), 90 games against Stockfish 19
`UCI_Elo`: 28/1/1 against 2300, 18/3/9 against 2600, 6/12/12 against 2900, about **2775**
(95% range 2685-2865; runs/elo-20261213-gpu), +205 on the CPU build, with a median of 657
nodes per move (CPU: 103). No illegal moves or crashes; one game was lost on time when the
browser stopped answering for about 110 s mid-game (the engine's own moves never took over
0.2 s), probably the headless-browser test bridge; without it the estimate is 2779.

Update 2026-12-13 (evening), faster GPU kernels and search settings for the GPU: Winograd input
transform one thread per row (2.3x faster), float16 storage of Winograd weights and tiles, split
squeeze-excitation and value layer kernels: a batch of 16 takes 4.1-4.2 ms instead of 5.0-5.3
(about 3,800 positions per second), 10-30% more nodes per second in search; c_puct 1.2 on the GPU
(self-play at 200 ms: +26 Elo over 0.8 in 80 games; 1.6 was -4). Parity unchanged (200/200 top
moves, CPU and GPU). Two 90-game runs as above (runs/elo-20261213-gpu2, -gpu3; 180 games):
51/6/3 against 2300, 45/10/5 against 2600, 11/38/11 against 2900, about **2865** (95% range
2800-2930), +90 on the previous GPU build, with a median of 789 nodes per move. One game in the
first run was again lost to a 2-minute silence on the browser bridge, none in the second (the
bridge now retries lost output and reports a reconnecting command stream; the engine has a 5 s
GPU watchdog); neither safeguard fired.
