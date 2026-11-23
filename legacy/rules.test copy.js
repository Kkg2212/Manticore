// Unit tests for content/rules.js — run with:  node tests/rules.test.js
// No dependencies needed. Perft counts are the standard published values
// (https://www.chessprogramming.org/Perft_Results), which makes them a
// strong check that move generation (castling, en passant, promotion,
// pins and checks) is exactly right.
'use strict';

const assert = require('assert');
const path = require('path');
const R = require(path.join(__dirname, '..', 'content', 'rules.js'));

let passed = 0;
let failed = 0;
function test(name, fn) {
  const t0 = Date.now();
  try {
    fn();
    passed++;
    console.log(`  ✓ ${name} (${Date.now() - t0} ms)`);
  } catch (e) {
    failed++;
    console.log(`  ✗ ${name}\n    ${e.message}`);
  }
}

console.log('perft');
const PERFT = [
  ['start position', R.START_FEN, [20, 400, 8902, 197281]],
  ['kiwipete', 'r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1', [48, 2039, 97862]],
  ['position 3 (en passant, pins)', '8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1', [14, 191, 2812, 43238]],
  ['position 4 (promotions)', 'r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1', [6, 264, 9467]],
  ['position 5', 'rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8', [44, 1486, 62379]],
  ['position 6', 'r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10', [46, 2079, 89890]],
];
for (const [name, fen, counts] of PERFT) {
  test(name, () => {
    const pos = R.parseFen(fen);
    counts.forEach((expected, i) => {
      const got = R.perft(pos, i + 1);
      assert.strictEqual(got, expected, `depth ${i + 1}: expected ${expected}, got ${got}`);
    });
  });
}

console.log('FEN');
test('round-trips the start position', () => {
  assert.strictEqual(R.toFen(R.parseFen(R.START_FEN)), R.START_FEN);
});
test('recognises FEN strings', () => {
  assert.ok(R.looksLikeFen(R.START_FEN));
  assert.ok(R.looksLikeFen('8/8/8/8/8/8/8/K6k b - - 0 1'));
  assert.ok(!R.looksLikeFen('hello world'));
  assert.ok(!R.looksLikeFen('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP w KQkq - 0 1'));
});
test('rejects malformed FEN', () => {
  assert.throws(() => R.parseFen('rnbqkbnr/ppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'));
  assert.throws(() => R.parseFen('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR x KQkq - 0 1'));
});

console.log('SAN');
const sanCases = [
  [R.START_FEN, 'g1f3', 'Nf3'],
  [R.START_FEN, 'e2e4', 'e4'],
  ['r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1', 'e1g1', 'O-O'],
  ['r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1', 'e1c1', 'O-O-O'],
  ['r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1', 'e1h1', 'O-O'], // king-takes-rook notation
  ['r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1', 'e8c8', 'O-O-O'],
  ['7k/P7/8/8/8/8/8/K7 w - - 0 1', 'a7a8q', 'a8=Q+'],
  ['7k/P7/8/8/8/8/8/K7 w - - 0 1', 'a7a8n', 'a8=N'],
  ['6k1/5ppp/8/8/8/8/8/K3R3 w - - 0 1', 'e1e8', 'Re8#'],
  ['k7/8/8/8/8/8/8/1N1K1N2 w - - 0 1', 'b1d2', 'Nbd2'],
  ['k7/8/8/8/8/8/3K4/R6R w - - 0 1', 'a1c1', 'Rac1'],
  ['7k/8/8/8/R7/8/8/R2K4 w - - 0 1', 'a1a2', 'R1a2'],
  ['7k/8/8/8/Q1Q5/8/Q7/3K4 w - - 0 1', 'a4b3', 'Qa4b3'],
  ['rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3', 'e5f6', 'exf6'],
];
for (const [fen, uci, expected] of sanCases) {
  test(`${uci} -> ${expected}`, () => assert.strictEqual(R.uciToSan(fen, uci), expected));
}
test('illegal moves give null', () => {
  assert.strictEqual(R.uciToSan(R.START_FEN, 'e2e5'), null);
  assert.strictEqual(R.uciToSan(R.START_FEN, 'e1g1'), null);
});
test('converts a principal variation', () => {
  const pv = R.pvToSan(R.START_FEN, ['e2e4', 'e7e5', 'g1f3', 'b8c6', 'f1b5']);
  assert.deepStrictEqual(pv.map((m) => m.san), ['e4', 'e5', 'Nf3', 'Nc6', 'Bb5']);
  assert.deepStrictEqual(pv.map((m) => m.moveNumber), [1, 1, 2, 2, 3]);
});
test('pv conversion stops at an illegal move', () => {
  const pv = R.pvToSan(R.START_FEN, ['e2e4', 'e2e4', 'g1f3']);
  assert.strictEqual(pv.length, 1);
});

console.log('validation & status');
test('accepts normal positions', () => {
  assert.strictEqual(R.validate(R.parseFen(R.START_FEN)), null);
});
test('rejects missing kings', () => {
  assert.ok(R.validate(R.parseFen('8/8/8/8/8/8/8/K7 w - - 0 1')));
});
test('rejects pawns on the back rank', () => {
  assert.ok(R.validate(R.parseFen('P6k/8/8/8/8/8/8/K7 w - - 0 1')));
});
test('rejects the side not to move being in check', () => {
  assert.ok(R.validate(R.parseFen('k6R/8/8/8/8/8/8/K7 w - - 0 1')));
});
test('sanitize removes impossible castling rights and en passant', () => {
  const pos = R.sanitize(R.parseFen('4k3/8/8/8/8/8/8/4K2R w KQkq e3 0 1'));
  assert.strictEqual(pos.castling, 'K');
  assert.strictEqual(pos.ep, -1);
});
test('detects checkmate and stalemate', () => {
  assert.strictEqual(R.status(R.parseFen('rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3')), 'checkmate');
  assert.strictEqual(R.status(R.parseFen('7k/5Q2/6K1/8/8/8/8/8 b - - 0 1')), 'stalemate');
  assert.strictEqual(R.status(R.parseFen(R.START_FEN)), 'normal');
});

console.log(`\n${passed} passed, ${failed} failed`);
process.exit(failed ? 1 : 0);
