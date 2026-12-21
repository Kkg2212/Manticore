/* Manticore's play network (GenericNet) on the CPU, for the WebAssembly engine.
 *
 * Same computation as manticore.engine.evaluator.GenericNet: a 3x3 input convolution, residual
 * blocks with squeeze-excitation, a policy head (3x3 conv + 1x1 conv to 73 planes) and a W/D/L
 * value head (1x1 conv to 32, fc to 128, fc to 3, softmax). Batch norm and the generic player
 * are already folded into the biases by wasm/export_weights.py; weights are stored as float16
 * and expanded to float32 at load, and all arithmetic is float32.
 *
 * Activations are kept position-major: row m = position * 64 + square, columns = channels.
 * A 3x3 convolution is im2col followed by a GEMM; the GEMM uses 128-bit SIMD when built
 * with -msimd128 and is split across a small pthread pool by rows.
 */

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#include <emscripten/threading.h>
#endif
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#ifdef __wasm_relaxed_simd__
#define MADD(a, b, c) wasm_f32x4_relaxed_madd(a, b, c) /* fused where the CPU has FMA */
#else
#define MADD(a, b, c) wasm_f32x4_add(c, wasm_f32x4_mul(a, b))
#endif
#endif

#define NN_POLICY 4672
#define MAX_THREADS 32

typedef struct {
    int k, n, npad; /* rows of the weight matrix (inputs * taps), outputs, outputs padded to 16 */
    float *w;       /* [k][npad] */
    float *b;       /* [npad] */
} Gemm;

/* A 3x3 convolution for Winograd F(4x4, 3x3): the filters transformed, U = G g G^T, as 36
 * matrices [cin][npad], one per point of the 6x6 transformed tile. */
typedef struct {
    int cin, cout, npad;
    float *u, *b;
} Wino;

typedef struct {
    Wino conv1, conv2;
    float *fc1w, *fc1b, *fc2w, *fc2b; /* [H][F], [H], [F][H], [F] */
} Block;

static struct {
    int cin, f, nblocks, hidden, pplanes, vch, vhid, cap;
    Gemm conv_in, pout, vconv;
    Wino pconv;
    Block *blocks;
    float *vfcw, *vfcb, *voutw, *voutb; /* [vhid][vch*64], [vhid], [3][vhid], [3] */
    float *x, *t, *u, *col, *pol, *val; /* work buffers */
    float *wv, *wm, *zero;              /* Winograd tiles before and after the GEMMs */
    float *hid;                         /* value hidden layers from the GPU */
} N;

/* ------------------------------------------------------------------ thread pool */

typedef void (*task_fn)(void *ctx, int lo, int hi);

static struct {
    pthread_t th[MAX_THREADS];
    int nthreads; /* workers, the calling thread not included */
    pthread_mutex_t mu;
    pthread_cond_t go, done;
    atomic_uint generation;
    atomic_int busy;
    task_fn fn;
    void *ctx;
    int total, chunk;
    atomic_int next;
    int quit;
} P = {.mu = PTHREAD_MUTEX_INITIALIZER, .go = PTHREAD_COND_INITIALIZER, .done = PTHREAD_COND_INITIALIZER};

#ifndef SPIN
#define SPIN 50000
#endif
static inline void spin_pause(void) { __asm__ volatile("" ::: "memory"); }

static void run_chunks(void) {
    for (;;) {
        int lo = atomic_fetch_add(&P.next, P.chunk);
        if (lo >= P.total) break;
        int hi = lo + P.chunk < P.total ? lo + P.chunk : P.total;
        P.fn(P.ctx, lo, hi);
    }
}

static void *worker(void *arg) {
    (void)arg;
    unsigned seen = 0;
    for (;;) {
        /* spin a little first: a network run dispatches ~100 short jobs back to back */
        for (int i = 0; i < SPIN && atomic_load(&P.generation) == seen && !P.quit; i++) spin_pause();
        pthread_mutex_lock(&P.mu);
        while (atomic_load(&P.generation) == seen && !P.quit) pthread_cond_wait(&P.go, &P.mu);
        pthread_mutex_unlock(&P.mu);
        if (P.quit) break;
        seen = atomic_load(&P.generation);
        run_chunks();
        if (atomic_fetch_sub(&P.busy, 1) == 1) {
            pthread_mutex_lock(&P.mu);
            pthread_cond_signal(&P.done);
            pthread_mutex_unlock(&P.mu);
        }
    }
    return NULL;
}

/* fn(ctx, lo, hi) over [0, total) in pieces of ``chunk``, on every thread. */
static void parallel_for(task_fn fn, void *ctx, int total, int chunk) {
    if (P.nthreads == 0 || total <= chunk) {
        fn(ctx, 0, total);
        return;
    }
    pthread_mutex_lock(&P.mu);
    P.fn = fn;
    P.ctx = ctx;
    P.total = total;
    P.chunk = chunk;
    atomic_store(&P.next, 0);
    atomic_store(&P.busy, P.nthreads);
    atomic_fetch_add(&P.generation, 1);
    pthread_cond_broadcast(&P.go);
    pthread_mutex_unlock(&P.mu);
    run_chunks();
    for (int i = 0; i < SPIN && atomic_load(&P.busy); i++) spin_pause();
    pthread_mutex_lock(&P.mu);
    while (atomic_load(&P.busy)) pthread_cond_wait(&P.done, &P.mu);
    pthread_mutex_unlock(&P.mu);
}

/* Use ``n`` threads in all (1 = the caller only). Returns the number now in use. */
int nn_set_threads(int n) {
    if (n < 1) n = 1;
    if (n > MAX_THREADS + 1) n = MAX_THREADS + 1;
    if (n - 1 == P.nthreads) return n;
    pthread_mutex_lock(&P.mu);
    P.quit = 1;
    pthread_cond_broadcast(&P.go);
    pthread_mutex_unlock(&P.mu);
    for (int i = 0; i < P.nthreads; i++) pthread_join(P.th[i], NULL);
    P.quit = 0;
    P.nthreads = 0;
    P.generation = 0;
    for (int i = 0; i < n - 1; i++) {
        if (pthread_create(&P.th[i], NULL, worker, NULL)) break;
        P.nthreads++;
    }
    return P.nthreads + 1;
}

/* ------------------------------------------------------------------ GEMM */

/* C[m][0..npad) = A[m][0..k) * W + b over rows lo..hi (lo, hi multiples of 4 except the end),
 * with an optional ReLU. lda / ldc are row strides. */
static void gemm_cols(const Gemm *g, const float *A, int lda, float *C, int ldc, int lo, int hi, int relu, int j0,
                      int j1) {
    const int K = g->k, NP = g->npad;
    const float *W = g->w;
    int m = lo;
#ifdef __wasm_simd128__
    const v128_t zero = wasm_f32x4_splat(0.0f);
    for (; m + 4 <= hi; m += 4) {
        const float *a0 = A + (size_t)m * lda, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
        for (int j = j0; j < j1; j += 16) {
            v128_t c00 = wasm_v128_load(g->b + j), c01 = wasm_v128_load(g->b + j + 4);
            v128_t c02 = wasm_v128_load(g->b + j + 8), c03 = wasm_v128_load(g->b + j + 12);
            v128_t c10 = c00, c11 = c01, c12 = c02, c13 = c03;
            v128_t c20 = c00, c21 = c01, c22 = c02, c23 = c03;
            v128_t c30 = c00, c31 = c01, c32 = c02, c33 = c03;
            const float *w = W + j;
            for (int k = 0; k < K; k++, w += NP) {
                v128_t b0 = wasm_v128_load(w), b1 = wasm_v128_load(w + 4);
                v128_t b2 = wasm_v128_load(w + 8), b3 = wasm_v128_load(w + 12);
                v128_t x = wasm_f32x4_splat(a0[k]);
                c00 = MADD(x, b0, c00);
                c01 = MADD(x, b1, c01);
                c02 = MADD(x, b2, c02);
                c03 = MADD(x, b3, c03);
                x = wasm_f32x4_splat(a1[k]);
                c10 = MADD(x, b0, c10);
                c11 = MADD(x, b1, c11);
                c12 = MADD(x, b2, c12);
                c13 = MADD(x, b3, c13);
                x = wasm_f32x4_splat(a2[k]);
                c20 = MADD(x, b0, c20);
                c21 = MADD(x, b1, c21);
                c22 = MADD(x, b2, c22);
                c23 = MADD(x, b3, c23);
                x = wasm_f32x4_splat(a3[k]);
                c30 = MADD(x, b0, c30);
                c31 = MADD(x, b1, c31);
                c32 = MADD(x, b2, c32);
                c33 = MADD(x, b3, c33);
            }
            if (relu) {
                c00 = wasm_f32x4_max(c00, zero); c01 = wasm_f32x4_max(c01, zero);
                c02 = wasm_f32x4_max(c02, zero); c03 = wasm_f32x4_max(c03, zero);
                c10 = wasm_f32x4_max(c10, zero); c11 = wasm_f32x4_max(c11, zero);
                c12 = wasm_f32x4_max(c12, zero); c13 = wasm_f32x4_max(c13, zero);
                c20 = wasm_f32x4_max(c20, zero); c21 = wasm_f32x4_max(c21, zero);
                c22 = wasm_f32x4_max(c22, zero); c23 = wasm_f32x4_max(c23, zero);
                c30 = wasm_f32x4_max(c30, zero); c31 = wasm_f32x4_max(c31, zero);
                c32 = wasm_f32x4_max(c32, zero); c33 = wasm_f32x4_max(c33, zero);
            }
            float *o = C + (size_t)m * ldc + j;
            wasm_v128_store(o, c00); wasm_v128_store(o + 4, c01); wasm_v128_store(o + 8, c02); wasm_v128_store(o + 12, c03);
            o += ldc;
            wasm_v128_store(o, c10); wasm_v128_store(o + 4, c11); wasm_v128_store(o + 8, c12); wasm_v128_store(o + 12, c13);
            o += ldc;
            wasm_v128_store(o, c20); wasm_v128_store(o + 4, c21); wasm_v128_store(o + 8, c22); wasm_v128_store(o + 12, c23);
            o += ldc;
            wasm_v128_store(o, c30); wasm_v128_store(o + 4, c31); wasm_v128_store(o + 8, c32); wasm_v128_store(o + 12, c33);
        }
    }
#endif
    for (; m < hi; m++) {
        const float *a = A + (size_t)m * lda;
        float *o = C + (size_t)m * ldc;
        for (int j = j0; j < j1; j++) o[j] = g->b[j];
        for (int k = 0; k < K; k++) {
            const float x = a[k], *w = g->w + (size_t)k * NP;
            for (int j = j0; j < j1; j++) o[j] += x * w[j];
        }
        if (relu)
            for (int j = j0; j < j1; j++) o[j] = o[j] > 0 ? o[j] : 0;
    }
}

static void gemm_rows(const Gemm *g, const float *A, int lda, float *C, int ldc, int lo, int hi, int relu) {
    gemm_cols(g, A, lda, C, ldc, lo, hi, relu, 0, g->npad);
}

/* ------------------------------------------------------------------ layers */

typedef struct {
    const Gemm *g;
    const float *in;
    int cin;
    float *out;
    int relu, im2col;
} ConvJob;

/* im2col of rows lo..hi of a [rows][cin] activation into col[row][9 * cin]. */
static void im2col_rows(const float *in, int cin, float *col, int lo, int hi) {
    for (int m = lo; m < hi; m++) {
        int base = m & ~63, sq = m & 63, y = sq >> 3, x = sq & 7;
        float *o = col + (size_t)m * 9 * cin;
        for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++, o += cin) {
                int yy = y + dy, xx = x + dx;
                if (yy < 0 || yy > 7 || xx < 0 || xx > 7) memset(o, 0, (size_t)cin * sizeof(float));
                else memcpy(o, in + (size_t)(base + yy * 8 + xx) * cin, (size_t)cin * sizeof(float));
            }
    }
}

static void conv_task(void *ctx, int lo, int hi) {
    const ConvJob *j = ctx;
    if (j->im2col) {
        im2col_rows(j->in, j->cin, N.col, lo, hi);
        gemm_rows(j->g, N.col, 9 * j->cin, j->out, j->g->npad, lo, hi, j->relu);
    } else {
        gemm_rows(j->g, j->in, j->cin, j->out, j->g->npad, lo, hi, j->relu);
    }
}

static void conv(const Gemm *g, const float *in, int cin, float *out, int rows, int relu, int is3x3) {
    ConvJob j = {g, in, cin, out, relu, is3x3};
    int chunk = rows >= 512 ? 32 : 8;
    parallel_for(conv_task, &j, rows, chunk);
}

/* Winograd F(4x4, 3x3): the 8x8 board is 4 tiles of 4x4 outputs, each read from a 6x6 input
 * patch (zero outside the board). Per tile: V = B^T d B, then for each of the 36 points a
 * GEMM over channels (V x U), then Y = A^T M A. 4x fewer multiplies than im2col (F(2x2,3x3):
 * 2.25x). Three parallel steps so that small batches still use every thread: input transform
 * (tiles x channel groups), GEMMs (points x row groups), output transform. The transforms
 * work on 4 channels at a time with vector arithmetic (WASM SIMD when built with it). */
typedef float v4 __attribute__((vector_size(16), aligned(4)));
typedef int i4 __attribute__((vector_size(16), aligned(4)));
#define WCG 48 /* channels per transform work item */

typedef struct {
    const Wino *w;
    const float *in;
    float *out;
    int tiles, relu, cgroups, rgroups, rows, jsplit;
} WinoJob;

static const float wzeros[512] __attribute__((aligned(16)));

static void wino_in_task(void *ctx, int lo, int hi) {
    const WinoJob *j = ctx;
    const int cin = j->w->cin, M = j->tiles;
    const size_t stride = (size_t)M * cin;
    for (int it = lo; it < hi; it++) {
        int t = it / j->cgroups, c0 = (it % j->cgroups) * WCG, c1 = c0 + WCG < cin ? c0 + WCG : cin;
        int p = t >> 2, ty = (t >> 1) & 1, tx = t & 1;
        const float *src[36];
        for (int i = 0; i < 6; i++)
            for (int k = 0; k < 6; k++) {
                int y = 4 * ty - 1 + i, x = 4 * tx - 1 + k;
                src[i * 6 + k] = (y < 0 || y > 7 || x < 0 || x > 7) ? wzeros : j->in + (size_t)(p * 64 + y * 8 + x) * cin;
            }
        float *v = N.wv + (size_t)t * cin;
        for (int c = c0; c < c1; c += 4) {
            v4 d[36], r[36];
            for (int q = 0; q < 36; q++) d[q] = *(const v4 *)(src[q] + c);
            for (int k = 0; k < 6; k++) { /* B^T d, down each column */
                v4 x0 = d[k], x1 = d[6 + k], x2 = d[12 + k], x3 = d[18 + k], x4 = d[24 + k], x5 = d[30 + k];
                r[k] = 4 * x0 - 5 * x2 + x4;
                r[6 + k] = x3 + x4 - 4 * (x1 + x2);
                r[12 + k] = 4 * (x1 - x2) - x3 + x4;
                r[18 + k] = 2 * (x3 - x1) - x2 + x4;
                r[24 + k] = 2 * (x1 - x3) - x2 + x4;
                r[30 + k] = 4 * x1 - 5 * x3 + x5;
            }
            for (int i = 0; i < 6; i++) { /* (B^T d) B, along each row */
                const v4 *x = r + i * 6;
                v4 o[6];
                o[0] = 4 * x[0] - 5 * x[2] + x[4];
                o[1] = x[3] + x[4] - 4 * (x[1] + x[2]);
                o[2] = 4 * (x[1] - x[2]) - x[3] + x[4];
                o[3] = 2 * (x[3] - x[1]) - x[2] + x[4];
                o[4] = 2 * (x[1] - x[3]) - x[2] + x[4];
                o[5] = 4 * x[1] - 5 * x[3] + x[5];
                for (int k = 0; k < 6; k++) *(v4 *)(v + (i * 6 + k) * stride + c) = o[k];
            }
        }
    }
}

static void wino_gemm_task(void *ctx, int lo, int hi) {
    const WinoJob *j = ctx;
    const Wino *w = j->w;
    const int cin = w->cin, M = j->tiles, NP = w->npad;
    const int js = j->jsplit, jw = NP / 16 / js;
    for (int it = lo; it < hi; it++) {
        int part = it % js, rest = it / js;
        int q = rest / j->rgroups, r0 = (rest % j->rgroups) * j->rows, r1 = r0 + j->rows < M ? r0 + j->rows : M;
        int j0 = part * jw * 16, j1 = part == js - 1 ? NP : j0 + jw * 16;
        Gemm g = {cin, w->cout, NP, w->u + (size_t)q * cin * NP, N.zero};
        gemm_cols(&g, N.wv + (size_t)q * M * cin, cin, N.wm + (size_t)q * M * NP, NP, r0, r1, 0, j0, j1);
    }
}

static void wino_out_task(void *ctx, int lo, int hi) {
    const WinoJob *j = ctx;
    const Wino *w = j->w;
    const int NP = w->npad, cout = w->cout;
    const size_t mstride = (size_t)j->tiles * NP;
    const v4 zero = {0, 0, 0, 0};
    for (int it = lo; it < hi; it++) {
        int t = it / j->cgroups, c0 = (it % j->cgroups) * WCG, c1 = c0 + WCG < cout ? c0 + WCG : cout;
        int p = t >> 2, ty = (t >> 1) & 1, tx = t & 1;
        const float *m = N.wm + (size_t)t * NP;
        float *o = j->out + (size_t)(p * 64 + (4 * ty) * 8 + 4 * tx) * NP;
        for (int c = c0; c < c1; c += 4) {
            v4 a[36], s[24];
            for (int q = 0; q < 36; q++) a[q] = *(const v4 *)(m + q * mstride + c);
            for (int k = 0; k < 6; k++) { /* A^T m */
                v4 m0 = a[k], m1 = a[6 + k], m2 = a[12 + k], m3 = a[18 + k], m4 = a[24 + k], m5 = a[30 + k];
                v4 p12 = m1 + m2, n12 = m1 - m2, p34 = m3 + m4, n34 = m3 - m4;
                s[k] = m0 + p12 + p34;
                s[6 + k] = n12 + 2 * n34;
                s[12 + k] = p12 + 4 * p34;
                s[18 + k] = n12 + 8 * n34 + m5;
            }
            v4 b = *(const v4 *)(w->b + c);
            for (int i = 0; i < 4; i++) { /* (A^T m) A */
                const v4 *x = s + i * 6;
                v4 p12 = x[1] + x[2], n12 = x[1] - x[2], p34 = x[3] + x[4], n34 = x[3] - x[4];
                v4 y[4] = {x[0] + p12 + p34 + b, n12 + 2 * n34 + b, p12 + 4 * p34 + b, n12 + 8 * n34 + x[5] + b};
                float *row = o + (size_t)i * 8 * NP + c;
                for (int k = 0; k < 4; k++) {
                    if (j->relu) y[k] = (v4)((i4)y[k] & (y[k] > zero)); /* ReLU */
                    *(v4 *)(row + k * NP) = y[k];
                }
            }
        }
    }
}

/* A 3x3 convolution of k positions; out has row stride npad (= cout for 192 channels). */
static void wino_conv(const Wino *w, const float *in, float *out, int positions, int relu) {
    int tiles = positions * 4, rows = tiles >= 64 ? 16 : (tiles >= 32 ? 8 : 4);
    int js = tiles >= 64 ? 1 : (w->npad / 16 % 3 == 0 ? 3 : 2);
    if (w->npad / 16 < js) js = 1;
    WinoJob j = {w, in, out, tiles, relu, (w->cin + WCG - 1) / WCG, (tiles + rows - 1) / rows, rows, js};
    parallel_for(wino_in_task, &j, tiles * j.cgroups, 1);
    parallel_for(wino_gemm_task, &j, 36 * j.rgroups * js, 1);
    j.cgroups = (w->cout + WCG - 1) / WCG;
    parallel_for(wino_out_task, &j, tiles * j.cgroups, 1);
}

static float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

/* Squeeze-excitation and the residual for positions lo..hi: x = relu(u * se(u) + x). */
typedef struct {
    const Block *b;
} SeJob;

static void se_task(void *ctx, int lo, int hi) {
    const Block *b = ((SeJob *)ctx)->b;
    const int F = N.f, H = N.hidden;
    float s[512], h[512];
    for (int p = lo; p < hi; p++) {
        float *u = N.u + (size_t)p * 64 * F, *x = N.x + (size_t)p * 64 * F;
        for (int c = 0; c < F; c++) s[c] = 0;
        for (int q = 0; q < 64; q++)
            for (int c = 0; c < F; c++) s[c] += u[q * F + c];
        for (int c = 0; c < F; c++) s[c] *= 1.0f / 64.0f;
        for (int i = 0; i < H; i++) {
            float a = b->fc1b[i];
            const float *w = b->fc1w + (size_t)i * F;
            for (int c = 0; c < F; c++) a += w[c] * s[c];
            h[i] = a > 0 ? a : 0;
        }
        for (int c = 0; c < F; c++) {
            float a = b->fc2b[c];
            const float *w = b->fc2w + (size_t)c * H;
            for (int i = 0; i < H; i++) a += w[i] * h[i];
            s[c] = sigmoidf(a);
        }
        for (int q = 0; q < 64; q++)
            for (int c = 0; c < F; c++) {
                float v = u[q * F + c] * s[c] + x[q * F + c];
                x[q * F + c] = v > 0 ? v : 0;
            }
    }
}

/* ------------------------------------------------------------------ loading */

static float half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16, exp = (h >> 10) & 31, man = h & 1023, bits;
    if (exp == 0) {
        if (man == 0) bits = sign;
        else { /* subnormal */
            int e = -1;
            do { man <<= 1; e++; } while (!(man & 1024));
            bits = sign | (uint32_t)(127 - 15 - e) << 23 | (man & 1023) << 13;
        }
    } else if (exp == 31) bits = sign | 0x7F800000u | man << 13;
    else bits = sign | (exp + 127 - 15) << 23 | man << 13;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static const uint8_t *cursor;

static float *take(size_t n) {
    float *out = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        uint16_t h;
        memcpy(&h, cursor + 2 * i, 2);
        out[i] = half_to_float(h);
    }
    cursor += 2 * n;
    return out;
}

/* A conv weight [cout][cin][taps] as a GEMM matrix [taps * cin][npad] (tap-major rows). */
static Gemm take_conv(int cin, int cout, int taps) {
    Gemm g = {taps * cin, cout, (cout + 15) & ~15, NULL, NULL};
    float *w = take((size_t)cout * cin * taps), *b = take((size_t)cout);
    g.w = aligned_alloc(16, (size_t)g.k * g.npad * sizeof(float));
    g.b = aligned_alloc(16, (size_t)g.npad * sizeof(float));
    memset(g.w, 0, (size_t)g.k * g.npad * sizeof(float));
    memset(g.b, 0, (size_t)g.npad * sizeof(float));
    for (int o = 0; o < cout; o++) {
        g.b[o] = b[o];
        for (int c = 0; c < cin; c++)
            for (int t = 0; t < taps; t++) g.w[(size_t)(t * cin + c) * g.npad + o] = w[((size_t)o * cin + c) * taps + t];
    }
    free(w);
    free(b);
    return g;
}

/* A 3x3 conv weight [cout][cin][3][3] as Winograd F(4x4,3x3) matrices U = G g G^T (computed
 * in double, stored as float). */
static Wino take_wino(int cin, int cout) {
    static const double G[6][3] = {{1 / 4.0, 0, 0},           {-1 / 6.0, -1 / 6.0, -1 / 6.0},
                                   {-1 / 6.0, 1 / 6.0, -1 / 6.0}, {1 / 24.0, 1 / 12.0, 1 / 6.0},
                                   {1 / 24.0, -1 / 12.0, 1 / 6.0}, {0, 0, 1}};
    Wino w = {cin, cout, (cout + 15) & ~15, NULL, NULL};
    float *g = take((size_t)cout * cin * 9), *b = take((size_t)cout);
    w.u = aligned_alloc(16, (size_t)36 * cin * w.npad * sizeof(float));
    w.b = aligned_alloc(16, (size_t)w.npad * sizeof(float));
    memset(w.u, 0, (size_t)36 * cin * w.npad * sizeof(float));
    memset(w.b, 0, (size_t)w.npad * sizeof(float));
    for (int o = 0; o < cout; o++) {
        w.b[o] = b[o];
        for (int c = 0; c < cin; c++) {
            const float *k = g + ((size_t)o * cin + c) * 9;
            double t[6][3], u[6][6];
            for (int i = 0; i < 6; i++)
                for (int x = 0; x < 3; x++) t[i][x] = G[i][0] * k[0 * 3 + x] + G[i][1] * k[1 * 3 + x] + G[i][2] * k[2 * 3 + x];
            for (int i = 0; i < 6; i++)
                for (int q = 0; q < 6; q++) u[i][q] = t[i][0] * G[q][0] + t[i][1] * G[q][1] + t[i][2] * G[q][2];
            for (int i = 0; i < 6; i++)
                for (int q = 0; q < 6; q++) w.u[((size_t)(i * 6 + q) * cin + c) * w.npad + o] = (float)u[i][q];
        }
    }
    free(g);
    free(b);
    return w;
}

/* Load the weight file (wasm/export_weights.py); ``capacity`` = most positions per call.
 * Returns 0, or -1 for a bad file. */
int nn_init(const uint8_t *blob, size_t len, int capacity) {
    if (len < 32 || memcmp(blob, "HNW1", 4)) return -1;
    int32_t h[7];
    memcpy(h, blob + 4, sizeof h);
    N.cin = h[0], N.f = h[1], N.nblocks = h[2], N.hidden = h[3], N.pplanes = h[4], N.vch = h[5], N.vhid = h[6];
    if (N.f > 512 || N.f % 4 || N.hidden > 512 || N.pplanes * 64 != NN_POLICY || N.vhid > 512) return -1;
    cursor = blob + 32;
    N.conv_in = take_conv(N.cin, N.f, 9);
    N.blocks = calloc((size_t)N.nblocks, sizeof(Block));
    for (int i = 0; i < N.nblocks; i++) {
        Block *b = &N.blocks[i];
        b->conv1 = take_wino(N.f, N.f);
        b->conv2 = take_wino(N.f, N.f);
        b->fc1w = take((size_t)N.hidden * N.f);
        b->fc1b = take((size_t)N.hidden);
        b->fc2w = take((size_t)N.f * N.hidden);
        b->fc2b = take((size_t)N.f);
    }
    N.pconv = take_wino(N.f, N.f);
    N.pout = take_conv(N.f, N.pplanes, 1);
    N.vconv = take_conv(N.f, N.vch, 1);
    N.vfcw = take((size_t)N.vhid * N.vch * 64);
    N.vfcb = take((size_t)N.vhid);
    N.voutw = take((size_t)3 * N.vhid);
    N.voutb = take(3);
    if ((size_t)(cursor - blob) != len) return -1;
    N.cap = capacity;
    size_t rows = (size_t)capacity * 64, wide = N.f > N.pout.npad ? N.f : N.pout.npad;
    N.x = aligned_alloc(16, rows * wide * sizeof(float));
    N.t = aligned_alloc(16, rows * wide * sizeof(float));
    N.u = aligned_alloc(16, rows * wide * sizeof(float));
    N.pol = aligned_alloc(16, rows * N.pout.npad * sizeof(float));
    N.val = aligned_alloc(16, rows * N.vconv.npad * sizeof(float));
    size_t colw = (size_t)9 * (N.f > N.cin ? N.f : N.cin);
    N.col = aligned_alloc(16, rows * colw * sizeof(float));
    size_t tiles = (size_t)capacity * 4, fpad = (size_t)((N.f + 15) & ~15);
    N.wv = aligned_alloc(16, 36 * tiles * fpad * sizeof(float));
    N.wm = aligned_alloc(16, 36 * tiles * fpad * sizeof(float));
    N.zero = aligned_alloc(16, fpad * sizeof(float));
    if (!N.wv || !N.wm || !N.zero) return -1;
    memset(N.zero, 0, fpad * sizeof(float));
    N.hid = aligned_alloc(16, (size_t)capacity * N.vhid * sizeof(float));
    if (!N.hid) return -1;
    return (N.x && N.t && N.u && N.pol && N.val && N.col) ? 0 : -1;
}

int nn_input_planes(void) { return N.cin; }

/* ------------------------------------------------------------------ GPU (gpu.js) */

#ifdef __EMSCRIPTEN__
static _Atomic int gpu_state; /* 0 starting, 1 ready, -1 not available */
static int gpu_on = 1;        /* UCI option GPU */
static uint32_t *gpu_table;

/* Start WebGPU (if the browser has it) with the weights prepared above; call once on the main
 * runtime thread after nn_init. Network runs use the CPU until the GPU is ready. */
void nn_gpu_start(void) {
    int nb = N.nblocks;
    gpu_table = calloc((size_t)12 + 2 + nb * 8 + 8, sizeof(uint32_t));
    uint32_t *t = gpu_table, *p = t + 12;
    uint32_t h[12] = {N.cin, N.f, nb, N.hidden, N.pplanes, N.vch, N.vhid, N.cap, N.conv_in.k, N.conv_in.npad, N.pout.npad, N.vconv.npad};
    memcpy(t, h, sizeof h);
#define PTR(x) (*p++ = (uint32_t)(uintptr_t)(x))
    PTR(N.conv_in.w), PTR(N.conv_in.b);
    for (int i = 0; i < nb; i++) {
        const Block *b = &N.blocks[i];
        PTR(b->conv1.u), PTR(b->conv1.b), PTR(b->conv2.u), PTR(b->conv2.b);
        PTR(b->fc1w), PTR(b->fc1b), PTR(b->fc2w), PTR(b->fc2b);
    }
    PTR(N.pconv.u), PTR(N.pconv.b), PTR(N.pout.w), PTR(N.pout.b), PTR(N.vconv.w), PTR(N.vconv.b), PTR(N.vfcw), PTR(N.vfcb);
#undef PTR
    MAIN_THREAD_ASYNC_EM_ASM({ Module["hnGpuInit"]($0 >>> 0, $1 >>> 0); }, gpu_table, &gpu_state);
}

/* 1 while the GPU runs the network, 0 while it starts, -1 if it is off or unavailable. */
int nn_gpu_state(void) { return gpu_on ? atomic_load(&gpu_state) : -1; }
void nn_gpu_enable(int on) { gpu_on = on; }
#endif

/* ------------------------------------------------------------------ forward */

/* Policy reorder and the value head for positions lo..hi. */
typedef struct {
    float *logits, *wdl;
    const float *pol; /* policy planes [rows][pout.npad] */
    const float *hid; /* the value head's hidden layer from the GPU, or NULL */
} HeadJob;

static void head_task(void *ctx, int lo, int hi) {
    const HeadJob *j = ctx;
    for (int p = lo; p < hi; p++) {
        float *out = j->logits + (size_t)p * NN_POLICY;
        const float *src = j->pol + (size_t)p * 64 * N.pout.npad;
        for (int q = 0; q < 64; q++)
            for (int c = 0; c < N.pplanes; c++) out[c * 64 + q] = src[q * N.pout.npad + c];
        /* value: flatten [32][64] channel-major as torch does */
        float flat[64 * 64], hid[512], z[3];
        const float *v = N.val + (size_t)p * 64 * N.vconv.npad;
        if (!j->hid)
            for (int c = 0; c < N.vch; c++)
                for (int q = 0; q < 64; q++) flat[c * 64 + q] = v[q * N.vconv.npad + c];
        if (j->hid) memcpy(hid, j->hid + (size_t)p * N.vhid, (size_t)N.vhid * sizeof(float));
        else
            for (int i = 0; i < N.vhid; i++) {
                float a = N.vfcb[i];
                const float *w = N.vfcw + (size_t)i * N.vch * 64;
                for (int j = 0; j < N.vch * 64; j++) a += w[j] * flat[j];
                hid[i] = a > 0 ? a : 0;
            }
        float top = -INFINITY;
        for (int o = 0; o < 3; o++) {
            float a = N.voutb[o];
            for (int i = 0; i < N.vhid; i++) a += N.voutw[o * N.vhid + i] * hid[i];
            z[o] = a;
            if (a > top) top = a;
        }
        float sum = 0;
        for (int o = 0; o < 3; o++) sum += (z[o] = expf(z[o] - top));
        for (int o = 0; o < 3; o++) j->wdl[(size_t)p * 3 + o] = z[o] / sum;
    }
}

#ifdef __EMSCRIPTEN__
/* Asynchronous runs for the search, which keeps one batch on the GPU while it gathers the next:
 * nn_eval_begin hands slot (0..2) to the GPU if it is ready (returns 1), nn_eval_end waits for
 * it, or runs the CPU if the batch never went to the GPU or the GPU failed. */
static _Atomic int gflag[3];
static int gbusy[3];
static float *gpol[3], *ghid[3];

int nn_eval_begin(int slot, const float *planes, int n) {
    gbusy[slot] = 0;
    if (!gpu_on || atomic_load(&gpu_state) != 1 || n > N.cap) return 0;
    if (!gpol[slot]) {
        gpol[slot] = aligned_alloc(16, (size_t)N.cap * 64 * N.pout.npad * sizeof(float));
        ghid[slot] = aligned_alloc(16, (size_t)N.cap * N.vhid * sizeof(float));
        if (!gpol[slot] || !ghid[slot]) return 0;
    }
    atomic_store(&gflag[slot], 0);
    MAIN_THREAD_ASYNC_EM_ASM({ Module["hnGpuEval"]($0, $1 >>> 0, $2 >>> 0, $3 >>> 0, $4 >>> 0, $5); }, n, planes,
                             gpol[slot], ghid[slot], &gflag[slot], slot);
    gbusy[slot] = 1;
    return 1;
}

/* Wait for slot's GPU run and finish it; 0 if the GPU failed (now switched off). */
static int gpu_finish(int slot, int n, float *logits, float *wdl) {
    gbusy[slot] = 0;
    int r;
    double t0 = emscripten_get_now();
    while ((r = atomic_load(&gflag[slot])) == 0) {
        emscripten_futex_wait((void *)&gflag[slot], 0, 100.0);
        /* Watchdog: a GPU that has not answered in 5 s (a hung driver or device) is switched
         * off and the batch goes to the CPU, rather than the engine freezing. */
        if (emscripten_get_now() - t0 > 5000.0) {
            MAIN_THREAD_ASYNC_EM_ASM({ Module["hnOut"]("info string GPU timed out, using the CPU"); });
            r = -1;
            break;
        }
    }
    if (r != 1) {
        atomic_store(&gpu_state, -1);
        return 0;
    }
    HeadJob hj = {logits, wdl, gpol[slot], ghid[slot]};
    parallel_for(head_task, &hj, n, 1);
    return 1;
}

void nn_eval(const float *planes, int n, float *logits, float *wdl);

void nn_eval_end(int slot, const float *planes, int n, float *logits, float *wdl) {
    if (gbusy[slot] && gpu_finish(slot, n, logits, wdl)) return;
    nn_eval(planes, n, logits, wdl);
}
#endif

/* planes: n positions of [cin][64] (the search's layout); logits: [n][4672] in the policy
 * index order (plane * 64 + square); wdl: [n][3] probabilities. */
void nn_eval(const float *planes, int n, float *logits, float *wdl) {
    for (int lo = 0; lo < n; lo += N.cap) {
        int k = n - lo < N.cap ? n - lo : N.cap, rows = k * 64, F = N.f;
        const float *in = planes + (size_t)lo * N.cin * 64;
#ifdef __EMSCRIPTEN__
        if (nn_eval_begin(2, in, k) && gpu_finish(2, k, logits + (size_t)lo * NN_POLICY, wdl + (size_t)lo * 3)) continue;
#endif
        /* [pos][c][sq] -> [pos*64+sq][c], into t */
        for (int p = 0; p < k; p++)
            for (int c = 0; c < N.cin; c++)
                for (int q = 0; q < 64; q++) N.t[((size_t)p * 64 + q) * N.cin + c] = in[((size_t)p * N.cin + c) * 64 + q];
        conv(&N.conv_in, N.t, N.cin, N.x, rows, 1, 1);
        for (int i = 0; i < N.nblocks; i++) {
            const Block *b = &N.blocks[i];
            wino_conv(&b->conv1, N.x, N.t, k, 1);
            wino_conv(&b->conv2, N.t, N.u, k, 0);
            SeJob j = {b};
            parallel_for(se_task, &j, k, 1);
        }
        wino_conv(&N.pconv, N.x, N.t, k, 1);
        conv(&N.pout, N.t, F, N.pol, rows, 0, 0);
        conv(&N.vconv, N.x, F, N.val, rows, 1, 0);
        HeadJob hj = {logits + (size_t)lo * NN_POLICY, wdl + (size_t)lo * 3, N.pol, NULL};
        parallel_for(head_task, &hj, k, 1);
    }
}
