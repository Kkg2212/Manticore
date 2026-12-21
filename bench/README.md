# Benchmark engine

`stockfish.js` and `stockfish.wasm` are the Stockfish.js 19 build
(<https://github.com/nmrugg/stockfish.js>, GPLv3), a WebAssembly port of Stockfish that runs
under Node. The loader looks for the `.wasm` next to itself under the same base name, so keep
the two files together and named as they are.

This engine is a benchmark opponent only (the strength ladder in `manticore.eval`). It never
labels positions, suggests moves or produces training data, and the training packages are not
allowed to import it (`tests/test_import_guard.py`).

Checked on 2026-11-23 with Node v26.12:

- `id name Stockfish 19 WASM Multithreaded`
- supports `UCI_LimitStrength` (check) and `UCI_Elo` (spin, 1320 to 3190), plus `Skill Level` (0 to 20)
- `Threads` 1 to 32, `Hash` default 16 MB
- answers `uciok` about 0.4 s after start and exits cleanly on `quit`

Run it by hand with `node bench/stockfish.js` and type UCI commands. From Python use
`manticore.eval.bench.open_bench_engine()`.

| file             | bytes      | sha256                                                             |
|------------------|------------|--------------------------------------------------------------------|
| `stockfish.js`   | 33,326     | `623ee70a10d6dc202375127b49e2e1822635f9ab07693ae7be28e50a787f6218` |
| `stockfish.wasm` | 99,076,105 | `a599d78d72e0722d8895be84aca8b492d12e8bba3cdfcbcbc4a64017888c6667` |
