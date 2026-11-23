// Smoke test for the bundled engine — run with:  node tests/engine.test.js
// Starts engine/stockfish.js in Node, speaks UCI to it and checks that it
// answers with a legal best move. Proves the 99 MB .wasm file is intact.
'use strict';

const { spawn } = require('child_process');
const path = require('path');
const R = require(path.join(__dirname, '..', 'content', 'rules.js'));

const ENGINE = path.join(__dirname, '..', 'engine', 'stockfish.js');
const FEN = 'r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3';

const child = spawn(process.execPath, [ENGINE], { cwd: path.dirname(ENGINE) });
let out = '';
let name = '';
const timer = setTimeout(() => finish(false, 'timed out after 60 s'), 60000);

function finish(ok, message) {
  clearTimeout(timer);
  console.log(`${ok ? '✓' : '✗'} ${message}`);
  try { child.stdin.write('quit\n'); } catch (e) { /* ignore */ }
  setTimeout(() => { child.kill(); process.exit(ok ? 0 : 1); }, 200);
}

child.stdout.on('data', (chunk) => {
  out += chunk;
  let i;
  while ((i = out.indexOf('\n')) >= 0) {
    const line = out.slice(0, i).trim();
    out = out.slice(i + 1);
    if (line.startsWith('id name ')) name = line.slice(8);
    if (line === 'uciok') {
      child.stdin.write('setoption name Threads value 2\nisready\n');
    } else if (line === 'readyok') {
      child.stdin.write(`position fen ${FEN}\ngo depth 12\n`);
    } else if (line.startsWith('bestmove')) {
      const best = line.split(/\s+/)[1];
      const san = R.uciToSan(FEN, best);
      if (san) finish(true, `${name} answered ${best} (${san}) at depth 12`);
      else finish(false, `engine returned an illegal move: ${best}`);
    }
  }
});
child.stderr.on('data', (d) => process.stderr.write(d));
child.on('error', (e) => finish(false, e.message));
child.stdin.write('uci\n');
