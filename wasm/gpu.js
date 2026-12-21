// Manticore's network on the GPU with WebGPU (appended to manticore.js; browsers only).
//
// The search threads call nn_eval (nn.c); while the GPU is ready that hands the batch to this
// code on the main runtime thread (the page's Worker), which runs the whole network on the GPU
// and copies the policy planes and the value head's hidden layer back into wasm memory, then
// wakes the waiting thread. The weights are the ones nn.c prepared for the CPU (batch norm
// folded, 3x3 convolutions as Winograd F(4x4,3x3) matrices), so both backends compute the
// same thing. Without WebGPU (Node, older browsers) nothing here runs and the CPU is used.
(function () {
  if (typeof ENVIRONMENT_IS_PTHREAD !== "undefined" && ENVIRONMENT_IS_PTHREAD) return;

  function gemmCode(half, halfAC) { return `
struct GemmP { M: u32, K4: u32, N4: u32, relu: u32, bias: u32, sa: u32, sb: u32, sc: u32 }
@group(0) @binding(0) var<uniform> p: GemmP;
@group(0) @binding(1) var<storage, read> A: array<${halfAC ? "vec2u" : "vec4f"}>;
@group(0) @binding(2) var<storage, read> B: array<${half ? "vec2u" : "vec4f"}>;
@group(0) @binding(3) var<storage, read> bias: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> C: array<${halfAC ? "vec2u" : "vec4f"}>;
fn ldA(i: u32) -> vec4f { ${halfAC ? "let h = A[i]; return vec4f(unpack2x16float(h.x), unpack2x16float(h.y));" : "return A[i];"} }
fn stC(i: u32, v: vec4f) { ${halfAC ? "C[i] = vec2u(pack2x16float(v.xy), pack2x16float(v.zw));" : "C[i] = v;"} }
fn ldB(i: u32) -> vec4f { ${half ? "let h = B[i]; return vec4f(unpack2x16float(h.x), unpack2x16float(h.y));" : "return B[i];"} }
var<workgroup> As: array<f32, 1024>; // [k][row]
var<workgroup> Bs: array<array<vec4f, 16>, 16>; // [k][column group of 4]
// C[z] (M x N) = A[z] (M x K) * B[z] (K x N) (+ bias, ReLU); a 64 x 64 tile per workgroup,
// 4 rows x 4 columns per thread. sa / sb / sc: per-z strides in vec4s.
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) l: vec3u) {
  let tid = l.y * 16u + l.x;
  let m0 = wg.y * 64u;
  let n0 = wg.x * 16u;
  let a0 = wg.z * p.sa;
  let b0 = wg.z * p.sb;
  var acc0 = vec4f(0.0); var acc1 = vec4f(0.0); var acc2 = vec4f(0.0); var acc3 = vec4f(0.0);
  let arow = tid / 4u;
  let aq = tid % 4u;
  let bk = tid / 16u;
  let bn = tid % 16u;
  for (var k4 = 0u; k4 < p.K4; k4 += 4u) {
    var av = vec4f(0.0);
    if (m0 + arow < p.M) { av = ldA(a0 + (m0 + arow) * p.K4 + k4 + aq); }
    let kk = aq * 4u;
    As[kk * 64u + arow] = av.x;
    As[(kk + 1u) * 64u + arow] = av.y;
    As[(kk + 2u) * 64u + arow] = av.z;
    As[(kk + 3u) * 64u + arow] = av.w;
    var bv = vec4f(0.0);
    if (n0 + bn < p.N4) { bv = ldB(b0 + (k4 * 4u + bk) * p.N4 + n0 + bn); }
    Bs[bk][bn] = bv;
    workgroupBarrier();
    for (var k = 0u; k < 16u; k++) {
      let ai = k * 64u + l.y * 4u;
      let a = vec4f(As[ai], As[ai + 1u], As[ai + 2u], As[ai + 3u]);
      let b = Bs[k][l.x];
      acc0 += a.x * b; acc1 += a.y * b; acc2 += a.z * b; acc3 += a.w * b;
    }
    workgroupBarrier();
  }
  let n = n0 + l.x;
  if (n >= p.N4) { return; }
  var bb = vec4f(0.0);
  if (p.bias != 0u) { bb = bias[n]; }
  let r = m0 + l.y * 4u;
  let c0 = wg.z * p.sc;
  var o = array<vec4f, 4>(acc0 + bb, acc1 + bb, acc2 + bb, acc3 + bb);
  for (var i = 0u; i < 4u; i++) {
    if (r + i < p.M) {
      var v = o[i];
      if (p.relu != 0u) { v = max(v, vec4f(0.0)); }
      stC(c0 + (r + i) * p.N4 + n, v);
    }
  }
}`; }


  var CONV_IN = `
struct P { rows: u32, cin: u32, np4: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> planes: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<vec4f>;
@group(0) @binding(3) var<storage, read> b: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> o: array<vec4f>;
// The 3x3 input convolution (+ ReLU) straight from the search's [pos][plane][square] layout.
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if (i >= p.rows * p.np4) { return; }
  let row = i / p.np4; let o4 = i % p.np4;
  let pos = row / 64u; let sq = row % 64u;
  let y = i32(sq / 8u); let x = i32(sq % 8u);
  var acc = b[o4];
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let yy = y + dy; let xx = x + dx;
      if (yy < 0 || yy > 7 || xx < 0 || xx > 7) { continue; }
      let tap = u32((dy + 1) * 3 + dx + 1);
      let s = u32(yy * 8 + xx);
      for (var c = 0u; c < p.cin; c++) {
        acc += planes[(pos * p.cin + c) * 64u + s] * w[(tap * p.cin + c) * p.np4 + o4];
      }
    }
  }
  o[i] = max(acc, vec4f(0.0));
}`;

  var WINO_IN = `
struct P { tiles: u32, c4: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> v: array<vec2u>; // float16 x 4
const BT = array<array<f32, 6>, 6>(
  array<f32, 6>(4.0, 0.0, -5.0, 0.0, 1.0, 0.0), array<f32, 6>(0.0, -4.0, -4.0, 1.0, 1.0, 0.0),
  array<f32, 6>(0.0, 4.0, -4.0, -1.0, 1.0, 0.0), array<f32, 6>(0.0, -2.0, -1.0, 2.0, 1.0, 0.0),
  array<f32, 6>(0.0, 2.0, -1.0, -2.0, 1.0, 0.0), array<f32, 6>(0.0, 4.0, 0.0, -5.0, 0.0, 1.0));
fn bt(r: u32, x0: vec4f, x1: vec4f, x2: vec4f, x3: vec4f, x4: vec4f, x5: vec4f) -> vec4f {
  let c = BT[r];
  return c[0] * x0 + c[1] * x1 + c[2] * x2 + c[3] * x3 + c[4] * x4 + c[5] * x5;
}
fn ld(pos: u32, yy: i32, xx: i32, c: u32) -> vec4f {
  if (yy < 0 || yy > 7 || xx < 0 || xx > 7) { return vec4f(0.0); }
  return x[(pos * 64u + u32(yy * 8 + xx)) * p.c4 + c];
}
// V = B^T d B for one 6x6 patch (4 channels) of a 4x4 output tile; one thread per row r of V
// (few registers, 6x the threads; the repeated loads hit the cache).
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let stride = p.tiles * p.c4;
  let i = g.x;
  if (i >= 6u * stride) { return; }
  let r = i / stride; let rem = i % stride;
  let t = rem / p.c4; let c = rem % p.c4;
  let pos = t / 4u; let y0 = 4 * i32((t / 2u) % 2u) - 1; let x0 = 4 * i32(t % 2u) - 1;
  var e: array<vec4f, 6>;
  for (var k = 0; k < 6; k++) {
    e[k] = bt(r, ld(pos, y0, x0 + k, c), ld(pos, y0 + 1, x0 + k, c), ld(pos, y0 + 2, x0 + k, c),
              ld(pos, y0 + 3, x0 + k, c), ld(pos, y0 + 4, x0 + k, c), ld(pos, y0 + 5, x0 + k, c));
  }
  let o = r * 6u * stride + rem;
  for (var j = 0u; j < 6u; j++) {
    let w = bt(j, e[0], e[1], e[2], e[3], e[4], e[5]);
    v[o + j * stride] = vec2u(pack2x16float(w.xy), pack2x16float(w.zw));
  }
}`;

  var WINO_OUT = `
struct P { tiles: u32, c4: u32, relu: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> mh: array<vec2u>; // float16 x 4
@group(0) @binding(2) var<storage, read> b: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> o: array<vec4f>;
fn ldm(i: u32) -> vec4f { let h = mh[i]; return vec4f(unpack2x16float(h.x), unpack2x16float(h.y)); }
// Y = A^T M A + bias (+ ReLU) for one 4x4 output tile, 4 channels.
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if (i >= p.tiles * p.c4) { return; }
  let t = i / p.c4; let c = i % p.c4;
  let pos = t / 4u; let ty = (t / 2u) % 2u; let tx = t % 2u;
  let stride = p.tiles * p.c4;
  let base = t * p.c4 + c;
  var s: array<vec4f, 24>;
  for (var k = 0u; k < 6u; k++) {
    let m0 = ldm(k * stride + base); let m1 = ldm((6u + k) * stride + base); let m2 = ldm((12u + k) * stride + base);
    let m3 = ldm((18u + k) * stride + base); let m4 = ldm((24u + k) * stride + base); let m5 = ldm((30u + k) * stride + base);
    let p12 = m1 + m2; let n12 = m1 - m2; let p34 = m3 + m4; let n34 = m3 - m4;
    s[k] = m0 + p12 + p34;
    s[6u + k] = n12 + 2.0 * n34;
    s[12u + k] = p12 + 4.0 * p34;
    s[18u + k] = n12 + 8.0 * n34 + m5;
  }
  let bb = b[c];
  for (var r = 0u; r < 4u; r++) {
    let x0 = s[r * 6u]; let x1 = s[r * 6u + 1u]; let x2 = s[r * 6u + 2u]; let x3 = s[r * 6u + 3u]; let x4 = s[r * 6u + 4u]; let x5 = s[r * 6u + 5u];
    let p12 = x1 + x2; let n12 = x1 - x2; let p34 = x3 + x4; let n34 = x3 - x4;
    var y = array<vec4f, 4>(x0 + p12 + p34 + bb, n12 + 2.0 * n34 + bb, p12 + 4.0 * p34 + bb, n12 + 8.0 * n34 + x5 + bb);
    let row = pos * 64u + (4u * ty + r) * 8u + 4u * tx;
    for (var k = 0u; k < 4u; k++) {
      var v = y[k];
      if (p.relu != 0u) { v = max(v, vec4f(0.0)); }
      o[(row + k) * p.c4 + c] = v;
    }
  }
}`;

  var SE = `
struct P { F: u32, H: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> u: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> gate: array<f32>;
@group(0) @binding(3) var<storage, read> w1: array<f32>;
@group(0) @binding(4) var<storage, read> b1: array<f32>;
@group(0) @binding(5) var<storage, read> w2: array<f32>;
@group(0) @binding(6) var<storage, read> b2: array<f32>;
var<workgroup> part: array<vec4f, 256>;
var<workgroup> s: array<f32, 256>;
var<workgroup> h: array<f32, 256>;
// Squeeze-excitation gate for one position: sigmoid(fc2(relu(fc1(mean over squares of u)))).
// The mean is taken by 4 threads per 4 channels (16 squares each), then summed.
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) l: vec3u) {
  let t = l.x;
  let F4 = p.F / 4u;
  let base = wg.x * 64u * F4;
  if (t < 4u * F4) {
    let c4 = t % F4; let sg = t / F4;
    var a = vec4f(0.0);
    for (var q = 0u; q < 16u; q++) { a += u[base + (sg * 16u + q) * F4 + c4]; }
    part[t] = a;
  }
  workgroupBarrier();
  if (t < F4) {
    let a = (part[t] + part[t + F4] + part[t + 2u * F4] + part[t + 3u * F4]) * (1.0 / 64.0);
    s[4u * t] = a.x; s[4u * t + 1u] = a.y; s[4u * t + 2u] = a.z; s[4u * t + 3u] = a.w;
  }
  workgroupBarrier();
  if (t < p.H) {
    var a = b1[t];
    for (var c = 0u; c < p.F; c++) { a += w1[t * p.F + c] * s[c]; }
    h[t] = max(a, 0.0);
  }
  workgroupBarrier();
  if (t < p.F) {
    var a = b2[t];
    for (var i = 0u; i < p.H; i++) { a += w2[t * p.H + i] * h[i]; }
    gate[wg.x * p.F + t] = 1.0 / (1.0 + exp(-a));
  }
}`;

  var SE_APPLY = `
struct P { n4: u32, F4: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> u: array<vec4f>;
@group(0) @binding(2) var<storage, read> gate: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> x: array<vec4f>;
// The residual: x = relu(u * gate + x), one thread per 4 channels of a square.
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if (i >= p.n4) { return; }
  let pos = i / (64u * p.F4); let c4 = i % p.F4;
  x[i] = max(u[i] * gate[pos * p.F4 + c4] + x[i], vec4f(0.0));
}`;

  var VFC = `
struct P { n: u32, vhid: u32, vch: u32, vnp: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> v: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> o: array<f32>;
var<workgroup> red: array<f32, 256>;
// The value head's hidden layer, relu(W flat + b), flat = channel-major [vch][64] as torch.
// A workgroup takes 32 outputs of one position; each sum is split over 8 threads (vch / 8
// channels each) and added up in shared memory.
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) l: vec3u) {
  let jl = l.x % 32u; let sp = l.x / 32u;
  let j = wg.x * 32u + jl; let pos = wg.y;
  let cpb = p.vch / 8u;
  var a = 0.0;
  if (j < p.vhid) {
    let wr = j * p.vch * 64u;
    for (var c = sp * cpb; c < (sp + 1u) * cpb; c++) {
      for (var q = 0u; q < 64u; q++) { a += w[wr + c * 64u + q] * v[(pos * 64u + q) * p.vnp + c]; }
    }
  }
  red[l.x] = a;
  workgroupBarrier();
  if (sp == 0u && j < p.vhid) {
    var t = b[j];
    for (var k = 0u; k < 8u; k++) { t += red[k * 32u + jl]; }
    o[pos * p.vhid + j] = max(t, 0.0);
  }
}`;

  var G = null; // the GPU state once ready

  // float32 -> float16 bits, round to nearest even (weights are small and finite).
  var f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
  function toHalf(x) {
    f32[0] = x;
    var b = u32[0], sign = (b >>> 16) & 0x8000, e = ((b >>> 23) & 0xff) - 127 + 15, m = b & 0x7fffff;
    if (e >= 31) return sign | 0x7c00;
    if (e <= 0) {
      if (e < -10) return sign;
      m |= 0x800000;
      var sh = 14 - e, hm = m >>> sh, rest = m & ((1 << sh) - 1), half = 1 << (sh - 1);
      if (rest > half || (rest === half && (hm & 1))) hm++;
      return sign | hm;
    }
    var hm2 = m >>> 13, r = m & 0x1fff;
    var out = sign | (e << 10) | hm2;
    if (r > 0x1000 || (r === 0x1000 && (hm2 & 1))) out++;
    return out;
  }

  function heap() { return wasmMemory.buffer; }

  async function init(table, statePtr) {
    var state = new Int32Array(heap(), statePtr, 1);
    function fail(why) {
      Atomics.store(state, 0, -1);
      if (why) Module["hnOut"]("info string GPU not used: " + why);
    }
    try {
      if (typeof navigator === "undefined" || !navigator.gpu) return fail("");
      var adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      if (!adapter) return fail("no WebGPU adapter");
      var h = new Int32Array(heap(), table, 12).slice();
      var cin = h[0], F = h[1], nb = h[2], H = h[3], pp = h[4], vch = h[5], vhid = h[6], cap = h[7];
      var kin = h[8], npIn = h[9], npPol = h[10], npVal = h[11];
      if (F % 4 || F > 256 || H > 256 || npIn !== F || vch % 8) return fail("unsupported network shape");
      var wordsNeeded = 36 * cap * 4 * F; // Winograd tiles: the largest buffer
      var lim = adapter.limits;
      if (wordsNeeded * 4 > lim.maxStorageBufferBindingSize || 36 * F * F * 4 > lim.maxStorageBufferBindingSize)
        return fail("buffers too large for this GPU");
      var device = await adapter.requestDevice({
        requiredLimits: {
          maxStorageBufferBindingSize: Math.min(lim.maxStorageBufferBindingSize, 1 << 30),
          maxBufferSize: Math.min(lim.maxBufferSize, 1 << 30),
          maxStorageBuffersPerShaderStage: Math.min(lim.maxStorageBuffersPerShaderStage, 8),
        },
      });
      device.addEventListener("uncapturederror", function (e) {
        Module["hnOut"]("info string GPU error: " + e.error.message);
      });
      device.lost.then(function (info) {
        if (G) G.lost = true;
        Module["hnOut"]("info string GPU lost (" + info.message + "), using the CPU");
      });
      var ptrs = new Uint32Array(heap(), table + 48, 2 + nb * 8 + 8).slice();
      var pi = 0;
      var S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
      function upload(nfloats) {
        var src = new Float32Array(heap(), ptrs[pi++], nfloats).slice();
        var buf = device.createBuffer({ size: Math.max(16, nfloats * 4), usage: S | CD });
        device.queue.writeBuffer(buf, 0, src);
        return buf;
      }
      // Winograd weights as float16 pairs packed in u32 (unpack2x16float: no optional feature),
      // which halves the weight traffic that dominates small batches.
      function upload16(nfloats) {
        var src = new Float32Array(heap(), ptrs[pi++], nfloats);
        var h = new Uint16Array(nfloats + (nfloats & 1));
        for (var j = 0; j < nfloats; j++) h[j] = toHalf(src[j]);
        var buf = device.createBuffer({ size: Math.max(16, h.length * 2), usage: S | CD });
        device.queue.writeBuffer(buf, 0, h);
        return buf;
      }
      function work(nfloats, extra) {
        return device.createBuffer({ size: Math.max(16, nfloats * 4), usage: S | (extra || 0) });
      }
      var W = { convIn: [upload(kin * npIn), upload(npIn)], blocks: [] };
      for (var i = 0; i < nb; i++) {
        W.blocks.push({
          c1: [upload16(36 * F * F), upload(F)], c2: [upload16(36 * F * F), upload(F)],
          w1: upload(H * F), b1: upload(H), w2: upload(F * H), b2: upload(F),
        });
      }
      W.pconv = [upload16(36 * F * F), upload(F)];
      W.pout = [upload(F * npPol), upload(npPol)];
      W.vconv = [upload(F * npVal), upload(npVal)];
      W.vfcw = upload(vhid * vch * 64);
      W.vfcb = upload(vhid);
      var rows = cap * 64;
      var B = {
        planes: work(cap * cin * 64, CD), x: work(rows * F), t: work(rows * F), u: work(rows * F),
        v: work(wordsNeeded), m: work(wordsNeeded), pol: work(rows * npPol, CS), val: work(rows * npVal),
        hid: work(cap * vhid, CS), gate: work(cap * F),
      };
      var readBytes = (rows * npPol + cap * vhid) * 4;
      var reads = [0, 1, 2, 3].map(function () { // one per slot (3: warm-up)
        return device.createBuffer({ size: readBytes, usage: GPUBufferUsage.MAP_READ | CD });
      });
      function pipe(code) {
        return device.createComputePipeline({
          layout: "auto", compute: { module: device.createShaderModule({ code: code }), entryPoint: "main" },
        });
      }
      var P = { gemm: pipe(gemmCode(false, false)), gemm16: pipe(gemmCode(true, true)), convIn: pipe(CONV_IN), wIn: pipe(WINO_IN), wOut: pipe(WINO_OUT), se: pipe(SE), seApply: pipe(SE_APPLY), vfc: pipe(VFC) };
      G = {
        device: device, W: W, B: B, P: P, reads: reads, plans: {}, lost: false,
        cin: cin, F: F, nb: nb, H: H, vch: vch, vhid: vhid, cap: cap, npIn: npIn, npPol: npPol, npVal: npVal,
        name: (adapter.info && (adapter.info.description || adapter.info.vendor)) || "WebGPU",
      };
      // A first run compiles everything; the network is ready after it.
      await run(1, 0, 0, 0, 3, true);
      Atomics.store(state, 0, 1);
      Module["hnOut"]("info string network on the GPU (" + G.name + ")");
    } catch (e) {
      G = null;
      fail(String(e && e.message || e));
    }
  }

  function uniform(words) {
    var buf = G.device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    var a = new Uint32Array(8);
    a.set(words);
    G.device.queue.writeBuffer(buf, 0, a);
    return buf;
  }

  function group(pipeline, bufs) {
    return G.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: bufs.map(function (b, i) { return { binding: i, resource: { buffer: b } }; }),
    });
  }

  // Every dispatch of a network run for n positions, built once per n.
  function plan(n) {
    if (G.plans[n]) return G.plans[n];
    var F = G.F, F4 = F / 4, B = G.B, W = G.W, P = G.P, rows = n * 64, tiles = n * 4;
    var steps = [];
    function add(pipe, bufs, x, y, z) { steps.push([pipe, group(pipe, bufs), x, y || 1, z || 1]); }
    function gemm(A, Bw, bias, C, M, K, N, z, relu, pipe) {
      var N4 = N / 4, K4 = K / 4;
      add(pipe || P.gemm, [uniform([M, K4, N4, relu, bias ? 1 : 0, M * K4, K * N4, M * N4]), A, Bw, bias || Bw, C],
        Math.ceil(N4 / 16), Math.ceil(M / 64), z);
    }
    var linIn = Math.ceil(6 * tiles * F4 / 64);
    var uIn = uniform([tiles, F4]);
    function wino(src, w, dst, relu) {
      add(P.wIn, [uIn, src, B.v], linIn);
      gemm(B.v, w[0], null, B.m, tiles, F, F, 36, 0, P.gemm16);
      add(P.wOut, [uniform([tiles, F4, relu]), B.m, w[1], dst], Math.ceil(tiles * F4 / 64));
    }
    add(P.convIn, [uniform([rows, G.cin, G.npIn / 4]), B.planes, W.convIn[0], W.convIn[1], B.x], Math.ceil(rows * G.npIn / 4 / 64));
    var uSe = uniform([F, G.H]), uSeA = uniform([rows * F4, F4]);
    for (var i = 0; i < G.nb; i++) {
      var b = W.blocks[i];
      wino(B.x, b.c1, B.t, 1);
      wino(B.t, b.c2, B.u, 0);
      add(P.se, [uSe, B.u, B.gate, b.w1, b.b1, b.w2, b.b2], n);
      add(P.seApply, [uSeA, B.u, B.gate, B.x], Math.ceil(rows * F4 / 64));
    }
    wino(B.x, W.pconv, B.t, 1);
    gemm(B.t, W.pout[0], W.pout[1], B.pol, rows, F, G.npPol, 1, 0);
    gemm(B.x, W.vconv[0], W.vconv[1], B.val, rows, F, G.npVal, 1, 1);
    add(P.vfc, [uniform([n, G.vhid, G.vch, G.npVal]), B.val, W.vfcw, W.vfcb, B.hid], Math.ceil(G.vhid / 32), n);
    return (G.plans[n] = steps);
  }

  async function run(n, planes, polPtr, hidPtr, slot, warm) {
    var dev = G.device, B = G.B, read = G.reads[slot];
    if (!warm) dev.queue.writeBuffer(B.planes, 0, new Float32Array(heap(), planes, n * G.cin * 64).slice());
    var enc = dev.createCommandEncoder();
    var pass = enc.beginComputePass();
    plan(n).forEach(function (s) {
      pass.setPipeline(s[0]);
      pass.setBindGroup(0, s[1]);
      pass.dispatchWorkgroups(s[2], s[3], s[4]);
    });
    pass.end();
    var polBytes = n * 64 * G.npPol * 4, hidBytes = n * G.vhid * 4;
    enc.copyBufferToBuffer(B.pol, 0, read, 0, polBytes);
    enc.copyBufferToBuffer(B.hid, 0, read, polBytes, hidBytes);
    dev.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ, 0, polBytes + hidBytes);
    if (!warm) {
      var out = read.getMappedRange(0, polBytes + hidBytes);
      new Float32Array(heap(), polPtr, polBytes / 4).set(new Float32Array(out, 0, polBytes / 4));
      new Float32Array(heap(), hidPtr, hidBytes / 4).set(new Float32Array(out, polBytes, hidBytes / 4));
    }
    read.unmap();
  }

  // Batches run in the order they arrive (one queue); each slot has its own readback buffer,
  // so a second batch can be submitted while the first is still being read.
  function evaluate(n, planes, pol, hid, flagPtr, slot) {
    var flag = new Int32Array(heap(), flagPtr, 1);
    var p;
    try {
      p = G && !G.lost ? run(n, planes, pol, hid, slot, false) : Promise.reject(new Error("GPU lost"));
    } catch (e) {
      p = Promise.reject(e);
    }
    p.then(function () { Atomics.store(flag, 0, 1); }, function (e) {
      Module["hnOut"]("info string GPU error (" + (e && e.message || e) + "), using the CPU");
      Atomics.store(flag, 0, -1);
    }).then(function () { Atomics.notify(flag, 0); });
  }

  Module["hnGpuInit"] = function (table, statePtr) { init(table, statePtr); };
  Module["hnGpuEval"] = evaluate;
})();
