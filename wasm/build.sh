#!/bin/sh
# Build dist/manticore.js + dist/manticore.wasm from the best model (or $1).
# Needs emscripten (brew install emscripten) and the project's venv (uv sync).
set -e
cd "$(dirname "$0")"
root=..
model="${1:-models/best/model.pt}"
mkdir -p build dist
(cd "$root" && .venv/bin/python wasm/export_weights.py --model "$model" --out wasm/build/weights.bin)
# RELAXED=1: relaxed-SIMD FMA, ~1.4x faster on the CPU, but Safari (27) cannot load that .wasm.
[ "$RELAXED" = 1 ] && extra=-mrelaxed-simd || extra=
emcc -O3 -msimd128 $extra -pthread -std=gnu2x -Wno-c23-extensions \
  engine.c nn.c \
  -o dist/manticore.js \
  --post-js post.js --post-js gpu.js \
  -sENVIRONMENT=web,worker,node \
  -sPTHREAD_POOL_SIZE='Math.min(32,(typeof navigator!=="undefined"&&navigator.hardwareConcurrency)||4)+2' \
  -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=256MB -sMAXIMUM_MEMORY=4GB \
  -sSTACK_SIZE=1MB -sDEFAULT_PTHREAD_STACK_SIZE=1MB \
  -sEXPORTED_FUNCTIONS=_main,_hn_command,_free \
  -sEXPORTED_RUNTIME_METHODS=ccall,UTF8ToString \
  -sEXIT_RUNTIME=0
ls -l dist/manticore.js dist/manticore.wasm
