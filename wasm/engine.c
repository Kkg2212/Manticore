/* Manticore as a WebAssembly UCI engine (manticore.js + manticore.wasm, like Stockfish.js).
 *
 * The tree search is src/manticore/engine/search.c, included unchanged. This file adds
 * what Python does around it in the native engine:
 *
 *   - the UCI front end of manticore.engine.uci (options, position, go, stop, ponderhit),
 *   - the clock plan of manticore.engine.timeman,
 *   - the search loop and stopping rules of manticore.engine.native.NativeMCTS.search
 *     (soft and hard deadlines, "decided" and "unsettled", node limits, searchmoves),
 *   - result ordering, PVs, mate scores, centipawns and W/D/L as the Python engine prints them,
 *
 * with the network run by nn.c on the CPU. Search settings are those of config/default.yaml.
 * Not included: Syzygy tablebases (about 1 GB of files) and Chess960.
 *
 * Threads: JavaScript calls hn_command() for each input line; a UCI thread handles the
 * commands in order, a search thread runs each `go`, and the network uses the Threads option
 * for its pool. Output goes to Module.hnOut on the main JavaScript thread.
 */

#define _GNU_SOURCE
/* WebAssembly has no _Float16: the search keeps its move priors as float here instead. */
#define _Float16 float
#include "../src/manticore/engine/search.c"
#undef _Float16

#include <emscripten.h>
#include <emscripten/threading.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdarg.h>
#include <time.h>

int nn_init(const uint8_t *blob, size_t len, int capacity);
int nn_set_threads(int n);
void nn_eval(const float *planes, int n, float *logits, float *wdl);
void nn_gpu_start(void);
int nn_gpu_state(void);
void nn_gpu_enable(int on);
int nn_eval_begin(int slot, const float *planes, int n);
void nn_eval_end(int slot, const float *planes, int n, float *logits, float *wdl);

static const uint8_t WEIGHTS[] = {
#embed "build/weights.bin"
};

#define ENGINE_NAME "Manticore 0.1.0"
#define ENGINE_AUTHOR "the Manticore project"

/* config/default.yaml, search: */
#define CFG_NODES 400
/* c_puct: default.yaml has 1.2 (tuned for ~1,400 nodes). On the CPU (~100 nodes a move at 200 ms)
 * 0.8 is +26 Elo over 1.2; on the GPU (~800 nodes) 1.2 is +26 over 0.8 (self-play, 80 games). */
#define CFG_C_PUCT_CPU 0.8
#define CFG_C_PUCT_GPU 1.2
#define CFG_FPU 0.25
#define CFG_C_FACTOR 0.0
#define CFG_C_BASE 19652.0
#define CFG_TEMPERATURE 1.6
#define CFG_CACHE 200000
#define CFG_MAX_TREE 1000000
#define CFG_DRAW_SCORE 0.15
#define CFG_TWOFOLD 1
#define CFG_TIME_SCALE 2.5
#define CFG_HARD_FACTOR 4.0
#define MAX_BATCH 32
#define CPU_BATCH 4  /* leaves per network run on the CPU */
#define GPU_BATCH 16 /* and on the GPU, which wants bigger batches */
#define MOVETIME_MARGIN_MS 5
#define MAX_GAME 2048

/* ------------------------------------------------------------------ output */

static pthread_mutex_t out_mu = PTHREAD_MUTEX_INITIALIZER;

static void emit(const char *fmt, ...) {
    char buf[8192];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    pthread_mutex_lock(&out_mu);
    char *copy = strdup(buf);
    MAIN_THREAD_ASYNC_EM_ASM({ Module["hnOut"](UTF8ToString($0)); _free($0); }, copy);
    pthread_mutex_unlock(&out_mu);
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

/* ------------------------------------------------------------------ options & state */

static struct {
    int multipv, threads, overhead, show_wdl, batch;
} opt = {1, 1, 30, 1, 0}; /* batch 0: automatic (batch_size) */

static int batch_size(void) { return opt.batch ? opt.batch : nn_gpu_state() == 1 ? GPU_BATCH : CPU_BATCH; }

static int max_threads = 1;

/* the position: a start FEN and the moves after it */
static char pos_fen[128];
static uint16_t pos_moves[MAX_GAME];
static int pos_nmoves;
static Pos pos_cur;
static int pos_fullmove;

static Search *S;
static float *logits_buf, *wdl_buf;

/* the game's clock so far (uci._track_game) */
static double clock_base;
static int game_plies;

typedef struct {
    int nodes; /* 0 = none */
    double deadline, hard; /* ms, 0 = none */
    int infinite;
} Limits;

typedef struct {
    int has_own;
    long wtime, btime, winc, binc, movestogo, nodes, movetime;
    int has[8];
    int infinite, ponder;
} GoParams;
enum { G_WTIME, G_BTIME, G_WINC, G_BINC, G_MTG, G_NODES, G_MOVETIME, G_DEPTH };

static pthread_t search_thread;
static int search_running;
static atomic_int stop_flag, ponderhit_flag, live_infinite;
static GoParams ponder_params;

/* ------------------------------------------------------------------ positions */

static int parse_uci_move(const Pos *p, const char *t, uint16_t *out) {
    if (strlen(t) < 4) return -1;
    if (t[0] < 'a' || t[0] > 'h' || t[1] < '1' || t[1] > '8' || t[2] < 'a' || t[2] > 'h' || t[3] < '1' || t[3] > '8')
        return -1;
    int from = (t[1] - '1') * 8 + (t[0] - 'a'), to = (t[3] - '1') * 8 + (t[2] - 'a'), promo = 0;
    if (t[4]) {
        const char *at = strchr("nbrq", t[4]);
        if (!at || t[5]) return -1;
        promo = 2 + (int)(at - "nbrq");
    }
    uint16_t code = (uint16_t)(from | to << 6 | promo << 12), legal[MAX_MOVES];
    int n = generate_legal(p, legal);
    for (int i = 0; i < n; i++)
        if (legal[i] == code) {
            *out = code;
            return 0;
        }
    return -1;
}

static void move_str(uint16_t m, char *o) {
    int from = m & 63, to = (m >> 6) & 63, promo = m >> 12;
    o[0] = (char)('a' + (from & 7));
    o[1] = (char)('1' + (from >> 3));
    o[2] = (char)('a' + (to & 7));
    o[3] = (char)('1' + (to >> 3));
    o[4] = promo ? "nbrq"[promo - 2] : 0;
    o[5] = 0;
}

static const char *START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

static int fullmove_of(const char *fen) {
    int spaces = 0;
    const char *c = fen;
    for (; *c && spaces < 5; c++)
        if (*c == ' ') spaces++;
    int n = spaces == 5 ? atoi(c) : 1;
    return n > 0 ? n : 1;
}

/* position startpos|fen <fen> [moves ...]: returns 0, or -1 (state unchanged). */
static int set_position(char **tok, int ntok) {
    if (ntok < 1) return -1;
    char fen[128];
    int i;
    if (!strcmp(tok[0], "startpos")) {
        strcpy(fen, START_FEN);
        i = 1;
    } else if (!strcmp(tok[0], "fen")) {
        fen[0] = 0;
        for (i = 1; i < ntok && strcmp(tok[i], "moves"); i++) {
            if (strlen(fen) + strlen(tok[i]) + 2 >= sizeof fen) return -1;
            if (i > 1) strcat(fen, " ");
            strcat(fen, tok[i]);
        }
    } else {
        return -1;
    }
    Pos p;
    if (parse_fen(&p, fen)) return -1;
    /* the side not to move must not be in check */
    if (attacked(&p, lsb(p.pc[p.stm ^ 1][KING]), p.stm)) return -1;
    int full = fullmove_of(fen), n = 0;
    static uint16_t moves[MAX_GAME];
    if (i < ntok && !strcmp(tok[i], "moves")) {
        for (i++; i < ntok; i++) {
            if (n >= MAX_GAME) return -1;
            if (parse_uci_move(&p, tok[i], &moves[n])) return -1;
            if (p.stm == BLACK) full++;
            make_move(&p, moves[n++]);
        }
    }
    /* hn_set_position wants a FEN it wrote itself (no stray spaces, cleaned castling) */
    Pos start;
    parse_fen(&start, fen);
    char clean[128];
    write_fen(&start, clean);
    /* keep the fullmove field as given */
    char *last = strrchr(clean, ' ');
    snprintf(last + 1, sizeof clean - (size_t)(last + 1 - clean), "%d", fullmove_of(fen));
    strcpy(pos_fen, clean);
    memcpy(pos_moves, moves, (size_t)n * sizeof(uint16_t));
    pos_nmoves = n;
    pos_cur = p;
    pos_fullmove = full;
    return 0;
}

/* ------------------------------------------------------------------ time (timeman.py) */

typedef struct {
    double soft, hard;
    int emergency;
} TimePlan;

static double clampd(double x, double lo, double hi) { return x < lo ? lo : x > hi ? hi : x; }

static TimePlan plan_move(double own, double own_inc, int has_opp, double opp, double opp_inc, long movestogo,
                          int fullmove, double base, double overhead) {
    double available = own - overhead;
    double b = base > own ? base : own;
    double reserve = clampd(0.05 * b, 1000.0, 10000.0);
    reserve = reserve - 2.0 * own_inc;
    if (reserve < 300.0) reserve = 300.0;
    double left = available > 0 ? available : 0;
    double quick = 0.05 * left + 0.5 * own_inc;
    if (quick > 0.5 * left) quick = 0.5 * left;
    TimePlan fast = {quick, quick, 1};
    if (available < reserve) return fast;
    double moves_left, hard_share;
    if (movestogo > 0) {
        moves_left = (double)movestogo;
        hard_share = 1.5 / moves_left;
        if (hard_share < 0.2) hard_share = 0.2;
        if (hard_share > 0.8) hard_share = 0.8;
    } else {
        int fm = fullmove > 1 ? fullmove : 1;
        moves_left = 50.0 - 0.6 * (fm - 1);
        if (moves_left < 20.0) moves_left = 20.0;
        hard_share = 0.2;
    }
    double inc = own_inc - overhead;
    double future_inc = (inc > 0 ? inc : 0) * (moves_left - 1);
    double per_move = (available - reserve + future_inc) / moves_left;
    if (per_move < 100.0) return fast;
    double phase = 0.6 + 0.05 * ((fullmove > 1 ? fullmove : 1) - 1);
    if (phase > 1.0) phase = 1.0;
    double factor = 1.0;
    if (has_opp) {
        double o = own + 20.0 * own_inc, q = opp + 20.0 * opp_inc;
        if (o < 1.0) o = 1.0;
        if (q < 1.0) q = 1.0;
        factor = sqrt(clampd(o / q, 0.5, 2.0));
    }
    double soft = per_move * phase * factor * CFG_TIME_SCALE;
    double hard = CFG_HARD_FACTOR * soft;
    if (hard > hard_share * available) hard = hard_share * available;
    if (soft > hard) soft = hard;
    TimePlan plan = {soft > 10.0 ? soft : 10.0, hard > 10.0 ? hard : 10.0, 0};
    return plan;
}

/* uci._limits_for: the limits for `go`, measured from ``now``. */
static Limits limits_for(const GoParams *g, int white, int fullmove, double now, int announce) {
    Limits l = {0, 0, 0, 0};
    if (g->infinite || g->ponder) {
        l.infinite = 1;
        return l;
    }
    if (g->has[G_NODES]) {
        l.nodes = g->nodes > 1 ? (int)(g->nodes < 100000000 ? g->nodes : 100000000) : 1;
        return l;
    }
    if (g->has[G_MOVETIME]) {
        double ms = g->movetime - MOVETIME_MARGIN_MS;
        l.deadline = now + (ms > 1 ? ms : 1);
        return l;
    }
    int own_k = white ? G_WTIME : G_BTIME, opp_k = white ? G_BTIME : G_WTIME;
    if (!g->has[own_k]) {
        l.nodes = CFG_NODES;
        return l;
    }
    double own = white ? g->wtime : g->btime, opp = white ? g->btime : g->wtime;
    double own_inc = white ? g->winc : g->binc, opp_inc = white ? g->binc : g->winc;
    TimePlan p = plan_move(own, own_inc, g->has[opp_k], opp, opp_inc, g->has[G_MTG] ? g->movestogo : 0, fullmove,
                           clock_base, opt.overhead);
    if (p.emergency) l.nodes = CFG_NODES;
    l.deadline = now + p.soft;
    l.hard = now + p.hard;
    if (announce) {
        if (p.emergency) emit("info string low on time, moving fast (%.2fs at most)", p.hard / 1000);
        else emit("info string thinking %.2fs, up to %.2fs", p.soft / 1000, p.hard / 1000);
    }
    return l;
}

/* ------------------------------------------------------------------ the search */

typedef struct {
    int k;
    uint16_t codes[MAX_MOVES];
    float P[MAX_MOVES];
    double N[MAX_MOVES], W[MAX_MOVES], D[MAX_MOVES];
    double visits, vsum, dsum, n_total;
} Root;

static void refresh(Root *r) {
    double info[7];
    r->k = hn_root_info(S, info);
    hn_root_edges(S, r->codes, r->P, r->N, r->W, r->D);
    r->visits = info[0];
    r->vsum = info[1];
    r->dsum = info[2];
    r->n_total = info[6];
}

static int decided(const Root *r, const uint8_t *mask, const Limits *l, double now, double started, long playouts) {
    if (l->infinite) return 0;
    double left = INFINITY;
    if (l->nodes) left = l->nodes - r->visits;
    double end = l->deadline;
    if (l->hard && (!end || now >= end)) end = l->hard;
    if (end && playouts && now > started) {
        double more = playouts / (now - started) * (end - now);
        if (more < left) left = more;
    }
    if (isinf(left)) return 0;
    double a = -1, b = -1; /* top two */
    for (int i = 0; i < r->k; i++) {
        if (mask && !mask[i]) continue;
        double v = r->N[i];
        if (v > a) {
            b = a;
            a = v;
        } else if (v > b) {
            b = v;
        }
    }
    return a - b > left;
}

static int unsettled(const Root *r, const uint8_t *mask) {
    if (r->k < 2) return 0;
    int first = -1, second = -1;
    for (int i = 0; i < r->k; i++) {
        double v = (mask && !mask[i]) ? -1.0 : r->N[i];
        if (first < 0 || v > ((mask && !mask[first]) ? -1.0 : r->N[first])) {
            second = first;
            first = i;
        } else if (second < 0 || v > ((mask && !mask[second]) ? -1.0 : r->N[second])) {
            second = i;
        }
    }
    double n1 = (mask && !mask[first]) ? -1 : r->N[first], n2 = (mask && !mask[second]) ? -1 : r->N[second];
    if (n2 <= 0) return 0;
    double q1 = r->W[first] / n1, q2 = r->W[second] / n2;
    return n2 >= 0.6 * n1 || (q2 > q1 && n2 >= 0.25 * n1);
}

static int wdl_to_cp(double q) { return (int)lround(90.0 * tan(1.5637541897 * clampd(q, -1.0, 1.0))); }

static void wdl_from_q(double q, double d, double out[3]) {
    d = clampd(d, 0, 1);
    double w = clampd((1.0 + q - d) / 2.0, 0, 1), l = clampd((1.0 - q - d) / 2.0, 0, 1), t = w + d + l;
    if (t) {
        out[0] = w / t, out[1] = d / t, out[2] = l / t;
    } else {
        out[0] = 0, out[1] = 1, out[2] = 0;
    }
}

/* Root moves best first: visits, then value, then prior (lexsort in mcts._result). */
static int order_root(const Root *r, const uint8_t *mask, int *order) {
    int n = 0;
    for (int i = 0; i < r->k; i++)
        if (!mask || mask[i]) order[n++] = i;
    for (int a = 1; a < n; a++) {
        int x = order[a], b = a - 1;
        double qx = r->N[x] > 0 ? r->W[x] / r->N[x] : -2.0;
        while (b >= 0) {
            int y = order[b];
            double qy = r->N[y] > 0 ? r->W[y] / r->N[y] : -2.0;
            int better = r->N[x] != r->N[y] ? r->N[x] > r->N[y] : qx != qy ? qx > qy : r->P[x] > r->P[y];
            if (!better) break;
            order[b + 1] = y;
            b--;
        }
        order[b + 1] = x;
    }
    return n;
}

typedef struct {
    uint16_t pv[128];
    int len, mate, has_mate;
    double q, wdl[3], visits;
} Line;

static void make_line(const Root *r, int i, Line *ln) {
    double visits = r->N[i], q, draw;
    if (visits > 0) {
        q = r->W[i] / visits;
        draw = r->D[i] / visits;
    } else {
        q = r->vsum / r->visits;
        draw = r->dsum / r->visits;
    }
    int mate_flag = 0;
    ln->len = hn_pv(S, i, ln->pv, 128, &mate_flag);
    ln->has_mate = 0;
    if (mate_flag) {
        int certain = ln->len <= 2 || (fabs(q) >= 0.999 && visits >= 100);
        if (certain) {
            ln->has_mate = 1;
            ln->mate = ln->len % 2 ? (ln->len + 1) / 2 : -(ln->len / 2);
        }
    }
    ln->q = q;
    ln->visits = visits;
    wdl_from_q(q, draw, ln->wdl);
}

static void send_info(const Root *r, const uint8_t *mask, long playouts, double seconds, long depth_sum, int seldepth) {
    int order[MAX_MOVES];
    int n = order_root(r, mask, order);
    int shown = 0;
    long ms = lround(seconds * 1000);
    if (ms < 1) ms = 1;
    long nps = seconds > 0 ? lround(playouts / seconds) : 0;
    int depth = playouts ? (int)lround((double)depth_sum / playouts) : 1;
    if (depth < 1) depth = 1;
    if (seldepth < 1) seldepth = 1;
    for (int j = 0; j < n && shown < opt.multipv; j++) {
        if (r->N[order[j]] <= 0 && j > 0) break;
        Line ln;
        make_line(r, order[j], &ln);
        char score[96], pv[128 * 6 + 8], *o = pv;
        if (ln.has_mate) snprintf(score, sizeof score, "score mate %d", ln.mate);
        else snprintf(score, sizeof score, "score cp %d", wdl_to_cp(ln.q));
        if (opt.show_wdl) {
            int w = (int)lround(ln.wdl[0] * 1000), l = (int)lround(ln.wdl[2] * 1000);
            if (w > 1000) w = 1000;
            if (l > 1000 - w) l = 1000 - w;
            size_t len = strlen(score);
            snprintf(score + len, sizeof score - len, " wdl %d %d %d", w, 1000 - w - l, l);
        }
        for (int m = 0; m < ln.len; m++) {
            if (m) *o++ = ' ';
            move_str(ln.pv[m], o);
            o += strlen(o);
        }
        *o = 0;
        emit("info depth %d seldepth %d multipv %d %s nodes %.0f nps %ld time %ld pv %s", depth, seldepth, shown + 1,
             score, r->visits, nps, ms, pv);
        shown++;
    }
}

typedef struct {
    char fen[128];
    uint16_t moves[MAX_GAME];
    int nmoves, white, fullmove;
    Limits limits;
    int nsearch;
    uint16_t searchmoves[MAX_MOVES];
} Job;

static Job job;

static void evaluate_batch(int b, int n) {
    nn_eval(hn_planes(S, b), n, logits_buf, wdl_buf);
    hn_expand(S, b, logits_buf, wdl_buf, n);
}

/* Finish batch b started with nn_eval_begin (or run it now on the CPU). */
static void finish_batch(int b, int n) {
    nn_eval_end(b, hn_planes(S, b), n, logits_buf, wdl_buf);
    hn_expand(S, b, logits_buf, wdl_buf, n);
}

/* Search settings; settable for tuning with the options CPuct, FPU and PolicyTemp
 * (value x 100). Changing them clears the cache, whose priors depend on the temperature. */
static struct {
    double cpuct, fpu, temp;
} tune = {0, CFG_FPU, CFG_TEMPERATURE}; /* cpuct 0: by backend */

static void *search_main(void *arg) {
    (void)arg;
    Job *j = &job;
    Limits *l = &j->limits;
    double started = now_ms();
    double cpuct = tune.cpuct > 0 ? tune.cpuct : nn_gpu_state() == 1 ? CFG_C_PUCT_GPU : CFG_C_PUCT_CPU;
    hn_set_params(S, cpuct, tune.fpu, CFG_C_BASE, CFG_C_FACTOR, tune.temp, CFG_DRAW_SCORE, CFG_TWOFOLD, 0);
    int64_t reused = hn_set_position(S, j->fen, j->moves, j->nmoves, CFG_MAX_TREE);
    (void)reused;
    if (reused < 0) {
        emit("info string error: could not set up the position");
        emit("bestmove (none)");
        return NULL;
    }
    double out[2];
    int state = hn_prepare_root(S, 0, out);
    if (state == 2) {
        hn_reset(S);
        /* a game already over: wait out an infinite search as UCI requires */
        while (l->infinite && !atomic_load(&stop_flag)) emscripten_thread_sleep(10);
        emit("bestmove (none)");
        return NULL;
    }
    if (state < 0) {
        emit("info string error: out of memory");
        emit("bestmove (none)");
        return NULL;
    }
    if (state == 1) evaluate_batch(0, 1);
    hn_begin(S);
    Root root;
    refresh(&root);

    uint8_t maskbuf[MAX_MOVES], *mask = NULL;
    if (j->nsearch) {
        int any = 0;
        for (int i = 0; i < root.k; i++) {
            maskbuf[i] = 0;
            for (int s = 0; s < j->nsearch; s++)
                if (root.codes[i] == j->searchmoves[s]) maskbuf[i] = 1;
            any |= maskbuf[i];
        }
        if (any) mask = maskbuf;
    }
    hn_set_mask(S, mask, mask ? root.k : 0);
    int choices = 0;
    for (int i = 0; i < root.k; i++) choices += !mask || mask[i];

    long playouts = 0, depth_sum = 0;
    int seldepth = 0;
    double batch_time = 0, last_info = started;
    int64_t stats[5];
    int b = 0, fly = -1, fly_n = 0; /* fly: the slot whose batch is on the GPU */
    for (;;) {
        if (atomic_load(&stop_flag)) break;
        if (atomic_exchange(&ponderhit_flag, 0)) {
            *l = limits_for(&ponder_params, j->white, j->fullmove, now_ms(), 1);
            atomic_store(&live_infinite, 0);
        }
        double now = now_ms();
        if (l->hard && now + batch_time >= l->hard) break;
        if (l->deadline && now + batch_time >= l->deadline)
            if (!l->hard || !unsettled(&root, mask)) break;
        if (l->nodes && root.visits + fly_n >= l->nodes) break;
        int settled = choices < 2 || root.visits >= CFG_MAX_TREE || decided(&root, mask, l, now, started, playouts);
        if (settled) {
            if (l->infinite) {
                if (fly >= 0) {
                    finish_batch(fly, fly_n);
                    playouts += fly_n;
                    fly = -1, fly_n = 0;
                    refresh(&root);
                }
                emscripten_thread_sleep(10);
                continue;
            }
            break;
        }
        int want = batch_size();
        if (l->nodes && want > l->nodes - root.visits - fly_n) want = (int)(l->nodes - root.visits - fly_n);
        if (want < 1) want = 1;
        double t0 = now_ms();
        /* On the GPU one batch stays in flight while the next is gathered (as the native
         * engine does); on the CPU each batch is evaluated at once. */
        int n = hn_gather(S, b, want, stats);
        int on_gpu = n ? nn_eval_begin(b, hn_planes(S, b), n) : 0;
        long done = stats[0];
        if (fly >= 0) {
            finish_batch(fly, fly_n);
            done += fly_n;
            fly = -1, fly_n = 0;
        }
        if (n) {
            if (on_gpu) {
                fly = b, fly_n = n;
                b ^= 1;
            } else {
                finish_batch(b, n);
                done += n;
            }
        }
        batch_time = now_ms() - t0;
        playouts += done;
        depth_sum += stats[1];
        if (stats[2] > seldepth) seldepth = (int)stats[2];
        refresh(&root);
        if (now_ms() - last_info >= 1000.0) {
            last_info = now_ms();
            send_info(&root, mask, playouts, (last_info - started) / 1000.0, depth_sum, seldepth);
        }
    }
    if (fly >= 0) {
        finish_batch(fly, fly_n);
        playouts += fly_n;
        refresh(&root);
    }
    double seconds = (now_ms() - started) / 1000.0;
    send_info(&root, mask, playouts, seconds, depth_sum, seldepth);
    int order[MAX_MOVES];
    int n = order_root(&root, mask, order);
    if (!n) {
        emit("bestmove (none)");
        return NULL;
    }
    Line best;
    make_line(&root, order[0], &best);
    char m[8], p[8];
    move_str(best.pv[0], m);
    if (best.len > 1) {
        move_str(best.pv[1], p);
        emit("bestmove %s ponder %s", m, p);
    } else {
        emit("bestmove %s", m);
    }
    return NULL;
}

static void stop_search(void) {
    if (!search_running) return;
    atomic_store(&stop_flag, 1);
    pthread_join(search_thread, NULL);
    search_running = 0;
}

/* Let a running search finish; an infinite one is stopped (uci._wait_search). */
static void wait_search(void) {
    if (!search_running) return;
    if (atomic_load(&live_infinite)) atomic_store(&stop_flag, 1);
    pthread_join(search_thread, NULL);
    search_running = 0;
}

/* ------------------------------------------------------------------ commands */

static const char *GO_VALUES[] = {"wtime", "btime", "winc", "binc", "movestogo", "nodes", "movetime", "depth", "mate"};

static void cmd_go(char **tok, int ntok) {
    wait_search();
    double received = now_ms();
    GoParams g;
    memset(&g, 0, sizeof g);
    Job *j = &job;
    j->nsearch = 0;
    for (int i = 0; i < ntok; i++) {
        int k = -1;
        for (int v = 0; v < 9; v++)
            if (!strcmp(tok[i], GO_VALUES[v])) k = v;
        if (k >= 0 && i + 1 < ntok) {
            char *end;
            double x = strtod(tok[i + 1], &end);
            if (end != tok[i + 1] && k < 8) {
                long val = (long)x;
                long *slot[] = {&g.wtime, &g.btime, &g.winc, &g.binc, &g.movestogo, &g.nodes, &g.movetime, NULL};
                if (slot[k]) *slot[k] = val;
                g.has[k] = 1;
            }
            i++;
        } else if (!strcmp(tok[i], "infinite")) {
            g.infinite = 1;
        } else if (!strcmp(tok[i], "ponder")) {
            g.ponder = 1;
        } else if (!strcmp(tok[i], "searchmoves")) {
            for (i++; i < ntok; i++) {
                int stopword = !strcmp(tok[i], "infinite") || !strcmp(tok[i], "ponder");
                for (int v = 0; v < 9; v++) stopword |= !strcmp(tok[i], GO_VALUES[v]);
                if (stopword) {
                    i--;
                    break;
                }
                uint16_t code;
                if (!parse_uci_move(&pos_cur, tok[i], &code) && j->nsearch < MAX_MOVES) j->searchmoves[j->nsearch++] = code;
            }
        }
    }
    /* uci._track_game */
    int plies = pos_nmoves;
    if (plies < game_plies) clock_base = 0;
    game_plies = plies;
    if (g.has[G_WTIME] && g.wtime > clock_base) clock_base = (double)g.wtime;
    if (g.has[G_BTIME] && g.btime > clock_base) clock_base = (double)g.btime;

    strcpy(j->fen, pos_fen);
    memcpy(j->moves, pos_moves, (size_t)pos_nmoves * sizeof(uint16_t));
    j->nmoves = pos_nmoves;
    j->white = pos_cur.stm == WHITE;
    j->fullmove = pos_fullmove;
    j->limits = limits_for(&g, j->white, j->fullmove, received, 1);
    if (g.ponder) {
        ponder_params = g;
        ponder_params.ponder = 0;
    }
    atomic_store(&live_infinite, j->limits.infinite);
    atomic_store(&stop_flag, 0);
    atomic_store(&ponderhit_flag, 0);
    if (pthread_create(&search_thread, NULL, search_main, NULL)) {
        emit("info string error: could not start the search thread");
        emit("bestmove (none)");
        return;
    }
    search_running = 1;
}

static void cmd_setoption(char *rest) {
    /* setoption name <id> [value <x>] */
    while (*rest == ' ') rest++;
    if (strncasecmp(rest, "name ", 5)) {
        emit("info string error: expected: setoption name <id> [value <x>]");
        return;
    }
    char *name = rest + 5, *value = "";
    char *at = strcasestr(name, " value ");
    if (at) {
        *at = 0;
        value = at + 7;
    }
    while (*name == ' ') name++;
    for (char *e = name + strlen(name); e > name && e[-1] == ' ';) *--e = 0;
    wait_search();
    long v = atol(value);
    if (!strcasecmp(name, "MultiPV")) opt.multipv = (int)clampd(v, 1, 500);
    else if (!strcasecmp(name, "Threads")) opt.threads = nn_set_threads((int)clampd(v, 1, max_threads));
    else if (!strcasecmp(name, "MoveOverhead")) opt.overhead = (int)clampd(v, 0, 10000);
    else if (!strcasecmp(name, "Batch")) opt.batch = (int)clampd(v, 0, MAX_BATCH);
    else if (!strcasecmp(name, "GPU")) nn_gpu_enable(strncasecmp(value, "false", 5) != 0);
    else if (!strcasecmp(name, "CPuct")) tune.cpuct = clampd(v, 0, 1000) / 100.0, hn_reset(S);
    else if (!strcasecmp(name, "FPU")) tune.fpu = clampd(v, 0, 200) / 100.0, hn_reset(S);
    else if (!strcasecmp(name, "PolicyTemp")) tune.temp = clampd(v, 10, 500) / 100.0, hn_reset(S);
    else if (!strcasecmp(name, "UCI_ShowWDL")) {
        if (!strncasecmp(value, "true", 4)) opt.show_wdl = 1;
        else if (!strncasecmp(value, "false", 5)) opt.show_wdl = 0;
        else emit("info string error: expected true or false, got '%s'", value);
    }
}

/* Debug: the network's output for a FEN (W/D/L and the raw logits of the legal moves). */
static void cmd_nneval(char **tok, int ntok) {
    wait_search();
    if (set_position(tok, ntok)) {
        emit("info string error: bad position");
        return;
    }
    static float planes[64 * 64];
    double vd[2];
    if (hn_probe(S, pos_fen, pos_moves, pos_nmoves, 0, planes, vd) < 0) return;
    hn_reset(S);
    nn_eval(planes, 1, logits_buf, wdl_buf);
    char line[16384], *o = line, m[8];
    o += sprintf(o, "nneval wdl %.6f %.6f %.6f logits", wdl_buf[0], wdl_buf[1], wdl_buf[2]);
    uint16_t legal[MAX_MOVES];
    int n = generate_legal(&pos_cur, legal);
    for (int i = 0; i < n; i++) {
        move_str(legal[i], m);
        o += sprintf(o, " %s:%.5f", m, logits_buf[policy_index(legal[i], pos_cur.stm)]);
    }
    emit("%s", line);
}

/* Speed check: network evaluations per second at the current batch size. */
static void cmd_bench(void) {
    wait_search();
    static float planes[MAX_BATCH * 64 * 64];
    double vd[2];
    hn_probe(S, START_FEN, NULL, 0, 0, planes, vd);
    hn_reset(S);
    int b = batch_size(), np = hn_nplanes(S);
    for (int i = 1; i < b; i++) memcpy(planes + (size_t)i * np * 64, planes, (size_t)np * 64 * sizeof(float));
    nn_eval(planes, b, logits_buf, wdl_buf);
    double t0 = now_ms();
    int runs = 0;
    while (now_ms() - t0 < 3000 || runs < 2) {
        nn_eval(planes, b, logits_buf, wdl_buf);
        runs++;
    }
    double ms = now_ms() - t0;
    emit("info string bench: %s, %d threads, batch %d: %.1f ms per batch, %.0f positions/s", nn_gpu_state() == 1 ? "GPU" : "CPU", opt.threads, b, ms / runs,
         runs * b * 1000.0 / ms);
}

static int handle(char *line) {
    char *rest = strchr(line, ' ');
    char *cmd = line;
    if (rest) *rest++ = 0;
    else rest = "";
    char copy[16384];
    snprintf(copy, sizeof copy, "%s", rest);
    char *tok[2048];
    int ntok = 0;
    for (char *t = strtok(copy, " \t"); t && ntok < 2048; t = strtok(NULL, " \t")) tok[ntok++] = t;

    if (!strcmp(cmd, "quit")) return 0;
    if (!strcmp(cmd, "uci")) {
        emit("id name " ENGINE_NAME);
        emit("id author " ENGINE_AUTHOR);
        emit("option name MultiPV type spin default 1 min 1 max 500");
        emit("option name Threads type spin default %d min 1 max %d", opt.threads, max_threads);
        emit("option name MoveOverhead type spin default 30 min 0 max 10000");
        emit("option name UCI_ShowWDL type check default true");
        emit("option name Batch type spin default 0 min 0 max %d", MAX_BATCH); /* 0: 4 on the CPU, 16 on the GPU */
        emit("option name GPU type check default true");
        emit("option name CPuct type spin default 0 min 0 max 1000"); /* x100; 0: 80 on the CPU, 120 on the GPU */
        emit("option name FPU type spin default %d min 0 max 200", (int)(CFG_FPU * 100 + 0.5));
        emit("option name PolicyTemp type spin default %d min 10 max 500", (int)(CFG_TEMPERATURE * 100 + 0.5));
        emit("uciok");
    } else if (!strcmp(cmd, "isready")) {
        emit("readyok");
    } else if (!strcmp(cmd, "setoption")) {
        cmd_setoption(rest);
    } else if (!strcmp(cmd, "ucinewgame")) {
        wait_search();
        hn_reset(S);
        clock_base = 0;
        game_plies = 0;
    } else if (!strcmp(cmd, "position")) {
        if (set_position(tok, ntok)) emit("info string error: bad position command");
    } else if (!strcmp(cmd, "go")) {
        cmd_go(tok, ntok);
    } else if (!strcmp(cmd, "stop")) {
        stop_search();
    } else if (!strcmp(cmd, "ponderhit")) {
        if (search_running && atomic_load(&live_infinite)) atomic_store(&ponderhit_flag, 1);
    } else if (!strcmp(cmd, "nneval")) {
        cmd_nneval(tok, ntok);
    } else if (!strcmp(cmd, "bench")) {
        cmd_bench();
    }
    return 1;
}

/* ------------------------------------------------------------------ the command queue */

#define QUEUE 1024
static char *queue[QUEUE];
static int q_head, q_tail;
static pthread_mutex_t q_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t q_cv = PTHREAD_COND_INITIALIZER;

EMSCRIPTEN_KEEPALIVE void hn_command(const char *line) {
    size_t len = strlen(line);
    while (len && (line[len - 1] == '\n' || line[len - 1] == '\r' || line[len - 1] == ' ')) len--;
    const char *start = line;
    while (*start == ' ' || *start == '\t') start++, len--;
    if ((long)len <= 0) return;
    char *copy = strndup(start, len);
    pthread_mutex_lock(&q_mu);
    if ((q_tail + 1) % QUEUE != q_head) {
        queue[q_tail] = copy;
        q_tail = (q_tail + 1) % QUEUE;
        pthread_cond_signal(&q_cv);
    } else {
        free(copy);
    }
    pthread_mutex_unlock(&q_mu);
}

static void *uci_main(void *arg) {
    (void)arg;
    for (;;) {
        pthread_mutex_lock(&q_mu);
        while (q_head == q_tail) pthread_cond_wait(&q_cv, &q_mu);
        char *line = queue[q_head];
        q_head = (q_head + 1) % QUEUE;
        pthread_mutex_unlock(&q_mu);
        int more = handle(line);
        free(line);
        if (!more) break;
    }
    stop_search();
    MAIN_THREAD_ASYNC_EM_ASM({ Module["hnQuit"](); });
    return NULL;
}

int main(void) {
    init_tables();
    S = hn_new(MAX_BATCH, 0, CFG_CACHE);
    if (!S || nn_init(WEIGHTS, sizeof WEIGHTS, MAX_BATCH)) {
        EM_ASM({ Module["hnOut"]("info string error: could not load the network"); });
        return 1;
    }
    if (hn_nplanes(S) != 21) {
        EM_ASM({ Module["hnOut"]("info string error: network input planes do not match the search"); });
        return 1;
    }
    logits_buf = malloc((size_t)MAX_BATCH * 4672 * sizeof(float));
    wdl_buf = malloc((size_t)MAX_BATCH * 3 * sizeof(float));
    strcpy(pos_fen, START_FEN);
    parse_fen(&pos_cur, START_FEN);
    pos_fullmove = 1;
    int cores = emscripten_num_logical_cores();
    max_threads = cores > 32 ? 32 : cores < 1 ? 1 : cores;
    opt.threads = nn_set_threads(max_threads);
    nn_gpu_start();
    pthread_t t;
    pthread_create(&t, NULL, uci_main, NULL);
    pthread_detach(t);
    EM_ASM({ Module["hnReady"](); });
    return 0;
}
