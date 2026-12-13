// HumanNet's network on the GPU with WebGPU (appended to humannet.js; browsers only).
//
// The search threads call nn_eval (nn.c); while the GPU is ready that hands the batch to this
// code on the main runtime thread (the page's Worker), which runs the whole network on the GPU
// and copies the policy planes and the value head's hidden layer back into wasm memory, then
// wakes the waiting thread. The weights are the ones nn.c prepared for the CPU (batch norm
// folded, 3x3 convolutions as Winograd F(4x4,3x3) matrices), so both backends compute the
// same thing. Without WebGPU (Node, older browsers) nothing here runs and the CPU is used.
(function () {
  if (typeof ENVIRONMENT_IS_PTHREAD !== "undefined" && ENVIRONMENT_IS_PTHREAD) return;

  var WG = `
struct GemmP { M: u32, K4: u32, N4: u32, relu: u32, bias: u32, sa: u32, sb: u32, sc: u32 }
@group(0) @binding(0) var<uniform> p: GemmP;
@group(0) @binding(1) var<storage, read> A: array<vec4f>;
@group(0) @binding(2) var<storage, read> B: array<vec4f>;
@group(0) @binding(3) var<storage, read> bias: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> C: array<vec4f>;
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
    if (m0 + arow < p.M) { av = A[a0 + (m0 + arow) * p.K4 + k4 + aq]; }
    let kk = aq * 4u;
    As[kk * 64u + arow] = av.x;
    As[(kk + 1u) * 64u + arow] = av.y;
    As[(kk + 2u) * 64u + arow] = av.z;
    As[(kk + 3u) * 64u + arow] = av.w;
    var bv = vec4f(0.0);
    if (n0 + bn < p.N4) { bv = B[b0 + (k4 * 4u + bk) * p.N4 + n0 + bn]; }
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
      C[c0 + (r + i) * p.N4 + n] = v;
    }
  }
}`;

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
@group(0) @binding(2) var<storage, read_write> v: array<vec4f>;
// V = B^T d B for one 6x6 patch (4 channels) of a 4x4 output tile.
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if (i >= p.tiles * p.c4) { return; }
  let t = i / p.c4; let c = i % p.c4;
  let pos = t / 4u; let ty = i32((t / 2u) % 2u); let tx = i32(t % 2u);
  var d: array<vec4f, 36>;
  for (var r = 0; r < 6; r++) {
    for (var k = 0; k < 6; k++) {
      let yy = 4 * ty - 1 + r; let xx = 4 * tx - 1 + k;
      var val = vec4f(0.0);
      if (yy >= 0 && yy <= 7 && xx >= 0 && xx <= 7) { val = x[(pos * 64u + u32(yy * 8 + xx)) * p.c4 + c]; }
      d[r * 6 + k] = val;
    }
  }
  var q: array<vec4f, 36>;
  for (var k = 0; k < 6; k++) {
    let x0 = d[k]; let x1 = d[6 + k]; let x2 = d[12 + k]; let x3 = d[18 + k]; let x4 = d[24 + k]; let x5 = d[30 + k];
    q[k] = 4.0 * x0 - 5.0 * x2 + x4;
    q[6 + k] = x3 + x4 - 4.0 * (x1 + x2);
    q[12 + k] = 4.0 * (x1 - x2) - x3 + x4;
    q[18 + k] = 2.0 * (x3 - x1) - x2 + x4;
    q[24 + k] = 2.0 * (x1 - x3) - x2 + x4;
    q[30 + k] = 4.0 * x1 - 5.0 * x3 + x5;
  }
  let stride = p.tiles * p.c4;
  let base = t * p.c4 + c;
  for (var r = 0; r < 6; r++) {
    let x0 = q[r * 6]; let x1 = q[r * 6 + 1]; let x2 = q[r * 6 + 2]; let x3 = q[r * 6 + 3]; let x4 = q[r * 6 + 4]; let x5 = q[r * 6 + 5];
    let o = u32(r * 6) * stride + base;
    v[o] = 4.0 * x0 - 5.0 * x2 + x4;
    v[o + stride] = x3 + x4 - 4.0 * (x1 + x2);
    v[o + 2u * stride] = 4.0 * (x1 - x2) - x3 + x4;
    v[o + 3u * stride] = 2.0 * (x3 - x1) - x2 + x4;
    v[o + 4u * stride] = 2.0 * (x1 - x3) - x2 + x4;
    v[o + 5u * stride] = 4.0 * x1 - 5.0 * x3 + x5;
  }
}`;

  var WINO_OUT = `
struct P { tiles: u32, c4: u32, relu: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> m: array<vec4f>;
@group(0) @binding(2) var<storage, read> b: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> o: array<vec4f>;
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
    let m0 = m[k * stride + base]; let m1 = m[(6u + k) * stride + base]; let m2 = m[(12u + k) * stride + base];
    let m3 = m[(18u + k) * stride + base]; let m4 = m[(24u + k) * stride + base]; let m5 = m[(30u + k) * stride + base];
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
@group(0) @binding(1) var<storage, read> u: array<f32>;
@group(0) @binding(2) var<storage, read_write> x: array<f32>;
@group(0) @binding(3) var<storage, read> w1: array<f32>;
@group(0) @binding(4) var<storage, read> b1: array<f32>;
@group(0) @binding(5) var<storage, read> w2: array<f32>;
@group(0) @binding(6) var<storage, read> b2: array<f32>;
var<workgroup> s: array<f32, 256>;
var<workgroup> h: array<f32, 256>;
// Squeeze-excitation and the residual for one position: x = relu(u * se(u) + x).
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) l: vec3u) {
  let t = l.x;
  let base = wg.x * 64u * p.F;
  if (t < p.F) {
    var a = 0.0;
    for (var q = 0u; q < 64u; q++) { a += u[base + q * p.F + t]; }
    s[t] = a * (1.0 / 64.0);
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
    let sc = 1.0 / (1.0 + exp(-a));
    for (var q = 0u; q < 64u; q++) {
      let j = base + q * p.F + t;
      x[j] = max(u[j] * sc + x[j], 0.0);
    }
  }
}`;

  var VFC = `
struct P { n: u32, vhid: u32, vch: u32, vnp: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> v: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> o: array<f32>;
// The value head's hidden layer, relu(W flat + b), flat = channel-major [vch][64] as torch.
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if (i >= p.n * p.vhid) { return; }
  let pos = i / p.vhid; let j = i % p.vhid;
  var a = b[j];
  let wr = j * p.vch * 64u;
  for (var q = 0u; q < 64u; q++) {
    let vr = (pos * 64u + q) * p.vnp;
    for (var c = 0u; c < p.vch; c++) { a += w[wr + c * 64u + q] * v[vr + c]; }
  }
  o[i] = max(a, 0.0);
}`;

  var G = null; // the GPU state once ready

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
      if (F % 4 || F > 256 || H > 256 || npIn !== F) return fail("unsupported network shape");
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
      function work(nfloats, extra) {
        return device.createBuffer({ size: Math.max(16, nfloats * 4), usage: S | (extra || 0) });
      }
      var W = { convIn: [upload(kin * npIn), upload(npIn)], blocks: [] };
      for (var i = 0; i < nb; i++) {
        W.blocks.push({
          c1: [upload(36 * F * F), upload(F)], c2: [upload(36 * F * F), upload(F)],
          w1: upload(H * F), b1: upload(H), w2: upload(F * H), b2: upload(F),
        });
      }
      W.pconv = [upload(36 * F * F), upload(F)];
      W.pout = [upload(F * npPol), upload(npPol)];
      W.vconv = [upload(F * npVal), upload(npVal)];
      W.vfcw = upload(vhid * vch * 64);
      W.vfcb = upload(vhid);
      var rows = cap * 64;
      var B = {
        planes: work(cap * cin * 64, CD), x: work(rows * F), t: work(rows * F), u: work(rows * F),
        v: work(wordsNeeded), m: work(wordsNeeded), pol: work(rows * npPol, CS), val: work(rows * npVal),
        hid: work(cap * vhid, CS),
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
      var P = { gemm: pipe(WG), convIn: pipe(CONV_IN), wIn: pipe(WINO_IN), wOut: pipe(WINO_OUT), se: pipe(SE), vfc: pipe(VFC) };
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
    function gemm(A, Bw, bias, C, M, K, N, z, relu) {
      var N4 = N / 4, K4 = K / 4;
      add(P.gemm, [uniform([M, K4, N4, relu, bias ? 1 : 0, M * K4, K * N4, M * N4]), A, Bw, bias || Bw, C],
        Math.ceil(N4 / 16), Math.ceil(M / 64), z);
    }
    var lin = Math.ceil(tiles * F4 / 64);
    var uIn = uniform([tiles, F4]);
    function wino(src, w, dst, relu) {
      add(P.wIn, [uIn, src, B.v], lin);
      gemm(B.v, w[0], null, B.m, tiles, F, F, 36, 0);
      add(P.wOut, [uniform([tiles, F4, relu]), B.m, w[1], dst], lin);
    }
    add(P.convIn, [uniform([rows, G.cin, G.npIn / 4]), B.planes, W.convIn[0], W.convIn[1], B.x], Math.ceil(rows * G.npIn / 4 / 64));
    var uSe = uniform([F, G.H]);
    for (var i = 0; i < G.nb; i++) {
      var b = W.blocks[i];
      wino(B.x, b.c1, B.t, 1);
      wino(B.t, b.c2, B.u, 0);
      add(P.se, [uSe, B.u, B.x, b.w1, b.b1, b.w2, b.b2], n);
    }
    wino(B.x, W.pconv, B.t, 1);
    gemm(B.t, W.pout[0], W.pout[1], B.pol, rows, F, G.npPol, 1, 0);
    gemm(B.x, W.vconv[0], W.vconv[1], B.val, rows, F, G.npVal, 1, 1);
    add(P.vfc, [uniform([n, G.vhid, G.vch, G.npVal]), B.val, W.vfcw, W.vfcb, B.hid], Math.ceil(n * G.vhid / 64));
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
