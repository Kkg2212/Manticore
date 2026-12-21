/* Native core of the PUCT search (see manticore/engine/native.py, which drives it).
 *
 * Holds the tree, a bitboard move generator, game-end detection (checkmate, stalemate,
 * insufficient material, the fifty-move rule, threefold and twofold repetition), the
 * network input planes and a cache of evaluations. Python only runs the network, probes
 * the Syzygy tables and decides when to stop. The search itself is the one in mcts.py,
 * statement for statement: same selection formula, first-play urgency, virtual loss,
 * contempt and backup.
 *
 * Moves are 16-bit: from | to << 6 | promotion << 12, with python-chess piece types for
 * the promotion (2 knight .. 5 queen), the same keys mcts.py uses for its shared moves.
 * Castling is the king's two-square move. Standard chess only (no Chess960).
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint64_t U64;
typedef _Float16 f16;

enum { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING };
enum { WHITE, BLACK };
enum { S_NEW, S_PENDING, S_EXPANDED, S_TERMINAL };

#define POLICY_SIZE 4672
#define MAX_MOVES 256
#define MAX_DEPTH 1000

static U64 RAYS[8][64], KNIGHT_ATT[64], KING_ATT[64], PAWN_ATT[2][64];
static U64 Z_PIECE[12][64], Z_CASTLE[16], Z_EP[8], Z_STM, Z_REP, Z_NONE;
static uint8_t CASTLE_MASK[64];
static int16_t BY_SQ[64][64];
static int initialized = 0;

/* Directions N NE E SE S SW W NW as (file, rank) steps: the order of moves.py. */
static const int DF[8] = {0, 1, 1, 1, 0, -1, -1, -1};
static const int DR[8] = {1, 1, 0, -1, -1, -1, 0, 1};
static const int KN_F[8] = {1, 2, 2, 1, -1, -2, -2, -1};
static const int KN_R[8] = {2, 1, -1, -2, -2, -1, 1, 2};

static inline int lsb(U64 b) { return __builtin_ctzll(b); }
static inline int msb(U64 b) { return 63 - __builtin_clzll(b); }
static inline int popcount(U64 b) { return __builtin_popcountll(b); }

static U64 rng = 0x2545F4914F6CDD1DULL;
static U64 next_random(void) {
    U64 z = (rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static int on_board(int f, int r) { return f >= 0 && f < 8 && r >= 0 && r < 8; }

static void init_tables(void) {
    if (initialized) return;
    for (int s = 0; s < 64; s++) {
        int f = s & 7, r = s >> 3;
        for (int d = 0; d < 8; d++) {
            U64 ray = 0;
            for (int ff = f + DF[d], rr = r + DR[d]; on_board(ff, rr); ff += DF[d], rr += DR[d])
                ray |= 1ULL << (rr * 8 + ff);
            RAYS[d][s] = ray;
            if (on_board(f + DF[d], r + DR[d])) KING_ATT[s] |= 1ULL << ((r + DR[d]) * 8 + f + DF[d]);
            if (on_board(f + KN_F[d], r + KN_R[d]))
                KNIGHT_ATT[s] |= 1ULL << ((r + KN_R[d]) * 8 + f + KN_F[d]);
        }
        if (r < 7) {
            if (f > 0) PAWN_ATT[WHITE][s] |= 1ULL << (s + 7);
            if (f < 7) PAWN_ATT[WHITE][s] |= 1ULL << (s + 9);
        }
        if (r > 0) {
            if (f > 0) PAWN_ATT[BLACK][s] |= 1ULL << (s - 9);
            if (f < 7) PAWN_ATT[BLACK][s] |= 1ULL << (s - 7);
        }
    }
    for (int p = 0; p < 12; p++)
        for (int s = 0; s < 64; s++) Z_PIECE[p][s] = next_random();
    for (int c = 0; c < 16; c++) Z_CASTLE[c] = next_random();
    for (int f = 0; f < 8; f++) Z_EP[f] = next_random();
    Z_STM = next_random();
    Z_REP = next_random();
    Z_NONE = next_random();
    for (int s = 0; s < 64; s++) CASTLE_MASK[s] = 15;
    CASTLE_MASK[4] &= ~3;
    CASTLE_MASK[7] &= ~1;
    CASTLE_MASK[0] &= ~2;
    CASTLE_MASK[60] &= ~12;
    CASTLE_MASK[63] &= ~4;
    CASTLE_MASK[56] &= ~8;
    for (int a = 0; a < 64; a++)
        for (int b = 0; b < 64; b++) BY_SQ[a][b] = -1;
    for (int s = 0; s < 64; s++) {
        int f = s & 7, r = s >> 3;
        for (int d = 0; d < 8; d++) {
            for (int dist = 1; dist < 8; dist++) {
                int ff = f + DF[d] * dist, rr = r + DR[d] * dist;
                if (on_board(ff, rr)) BY_SQ[s][rr * 8 + ff] = (int16_t)((d * 7 + dist - 1) * 64 + s);
            }
            if (on_board(f + KN_F[d], r + KN_R[d]))
                BY_SQ[s][(r + KN_R[d]) * 8 + f + KN_F[d]] = (int16_t)((56 + d) * 64 + s);
        }
    }
    initialized = 1;
}

/* ------------------------------------------------------------------ positions */

typedef struct {
    U64 pc[2][6];
    U64 occ[2];
    int8_t sq[64]; /* -1 empty, else colour * 6 + type */
    uint8_t stm, castle; /* castle bits: 1 white O-O, 2 white O-O-O, 4 black O-O, 8 black O-O-O */
    int8_t ep;           /* square behind a pawn that just moved two, else -1 */
    uint16_t half;
    U64 key; /* pieces, side to move and castling rights (the en-passant part is added by rkey) */
} Pos;

static inline U64 ray_attacks(int d, int s, U64 occ) {
    U64 a = RAYS[d][s], b = a & occ;
    if (b) a ^= RAYS[d][(d <= 2 || d == 7) ? lsb(b) : msb(b)];
    return a;
}
static inline U64 bishop_attacks(int s, U64 o) {
    return ray_attacks(1, s, o) | ray_attacks(3, s, o) | ray_attacks(5, s, o) | ray_attacks(7, s, o);
}
static inline U64 rook_attacks(int s, U64 o) {
    return ray_attacks(0, s, o) | ray_attacks(2, s, o) | ray_attacks(4, s, o) | ray_attacks(6, s, o);
}

static int attacked(const Pos *p, int s, int by) {
    U64 occ = p->occ[0] | p->occ[1];
    if (PAWN_ATT[by ^ 1][s] & p->pc[by][PAWN]) return 1;
    if (KNIGHT_ATT[s] & p->pc[by][KNIGHT]) return 1;
    if (KING_ATT[s] & p->pc[by][KING]) return 1;
    U64 bq = p->pc[by][BISHOP] | p->pc[by][QUEEN];
    if (bq && (bishop_attacks(s, occ) & bq)) return 1;
    U64 rq = p->pc[by][ROOK] | p->pc[by][QUEEN];
    if (rq && (rook_attacks(s, occ) & rq)) return 1;
    return 0;
}

static inline int in_check(const Pos *p) {
    return attacked(p, lsb(p->pc[p->stm][KING]), p->stm ^ 1);
}

static inline void put(Pos *p, int s, int pc) {
    p->pc[pc / 6][pc % 6] |= 1ULL << s;
    p->occ[pc / 6] |= 1ULL << s;
    p->sq[s] = (int8_t)pc;
    p->key ^= Z_PIECE[pc][s];
}

static inline void take(Pos *p, int s) {
    int pc = p->sq[s];
    p->pc[pc / 6][pc % 6] &= ~(1ULL << s);
    p->occ[pc / 6] &= ~(1ULL << s);
    p->sq[s] = -1;
    p->key ^= Z_PIECE[pc][s];
}

static void make_move(Pos *p, uint16_t m) {
    int from = m & 63, to = (m >> 6) & 63, promo = m >> 12, us = p->stm;
    int pc = p->sq[from], type = pc % 6;
    int zeroing = type == PAWN;
    if (p->sq[to] >= 0) {
        take(p, to);
        zeroing = 1;
    } else if (type == PAWN && to == p->ep) {
        take(p, us == WHITE ? to - 8 : to + 8);
    }
    take(p, from);
    put(p, to, promo ? us * 6 + promo - 1 : pc);
    if (type == KING && (to - from == 2 || from - to == 2)) {
        int rook_from = to > from ? to + 1 : to - 2, rook_to = to > from ? to - 1 : to + 1;
        int rook = p->sq[rook_from];
        take(p, rook_from);
        put(p, rook_to, rook);
    }
    p->key ^= Z_CASTLE[p->castle];
    p->castle &= CASTLE_MASK[from] & CASTLE_MASK[to];
    p->key ^= Z_CASTLE[p->castle];
    p->ep = (int8_t)((type == PAWN && (to - from == 16 || from - to == 16)) ? (from + to) / 2 : -1);
    p->half = zeroing ? 0 : (uint16_t)(p->half + 1);
    p->stm ^= 1;
    p->key ^= Z_STM;
}

static int legal_after(const Pos *p, uint16_t m) {
    Pos q = *p;
    make_move(&q, m);
    return !attacked(&q, lsb(q.pc[p->stm][KING]), p->stm ^ 1);
}

static int add_pawn_moves(uint16_t *out, int n, int from, int to, U64 last_rank) {
    if ((1ULL << to) & last_rank) {
        for (int promo = 5; promo >= 2; promo--) out[n++] = (uint16_t)(from | to << 6 | promo << 12);
    } else {
        out[n++] = (uint16_t)(from | to << 6);
    }
    return n;
}

static int generate_legal(const Pos *p, uint16_t *out) {
    uint16_t pseudo[MAX_MOVES];
    int n = 0, us = p->stm, them = us ^ 1;
    U64 own = p->occ[us], opp = p->occ[them], occ = own | opp;
    int forward = us == WHITE ? 8 : -8;
    U64 start_rank = us == WHITE ? 0xFF00ULL : 0x00FF000000000000ULL;
    U64 last_rank = us == WHITE ? 0xFF00000000000000ULL : 0xFFULL;

    for (U64 b = p->pc[us][PAWN]; b; b &= b - 1) {
        int s = lsb(b), t = s + forward;
        if (!(occ >> t & 1)) {
            n = add_pawn_moves(pseudo, n, s, t, last_rank);
            if (((1ULL << s) & start_rank) && !(occ >> (t + forward) & 1))
                pseudo[n++] = (uint16_t)(s | (t + forward) << 6);
        }
        for (U64 c = PAWN_ATT[us][s] & opp; c; c &= c - 1) n = add_pawn_moves(pseudo, n, s, lsb(c), last_rank);
        if (p->ep >= 0 && (PAWN_ATT[us][s] >> p->ep & 1)) pseudo[n++] = (uint16_t)(s | p->ep << 6);
    }
    for (U64 b = p->pc[us][KNIGHT]; b; b &= b - 1) {
        int s = lsb(b);
        for (U64 t = KNIGHT_ATT[s] & ~own; t; t &= t - 1) pseudo[n++] = (uint16_t)(s | lsb(t) << 6);
    }
    for (U64 b = p->pc[us][BISHOP] | p->pc[us][QUEEN]; b; b &= b - 1) {
        int s = lsb(b);
        for (U64 t = bishop_attacks(s, occ) & ~own; t; t &= t - 1) pseudo[n++] = (uint16_t)(s | lsb(t) << 6);
    }
    for (U64 b = p->pc[us][ROOK] | p->pc[us][QUEEN]; b; b &= b - 1) {
        int s = lsb(b);
        for (U64 t = rook_attacks(s, occ) & ~own; t; t &= t - 1) pseudo[n++] = (uint16_t)(s | lsb(t) << 6);
    }
    {
        int s = lsb(p->pc[us][KING]);
        for (U64 t = KING_ATT[s] & ~own; t; t &= t - 1) pseudo[n++] = (uint16_t)(s | lsb(t) << 6);
        int base = us == WHITE ? 0 : 56, rights = us == WHITE ? p->castle & 3 : p->castle >> 2;
        if (rights && s == base + 4 && !attacked(p, s, them)) {
            if ((rights & 1) && !(occ & (3ULL << (base + 5))) && !attacked(p, base + 5, them) &&
                !attacked(p, base + 6, them))
                pseudo[n++] = (uint16_t)(s | (base + 6) << 6);
            if ((rights & 2) && !(occ & (7ULL << (base + 1))) && !attacked(p, base + 3, them) &&
                !attacked(p, base + 2, them))
                pseudo[n++] = (uint16_t)(s | (base + 2) << 6);
        }
    }
    int k = 0;
    for (int i = 0; i < n; i++)
        if (legal_after(p, pseudo[i])) out[k++] = pseudo[i];
    return k;
}

static int legal_en_passant(const Pos *p) {
    if (p->ep < 0) return 0;
    int us = p->stm;
    for (U64 c = PAWN_ATT[us ^ 1][p->ep] & p->pc[us][PAWN]; c; c &= c - 1)
        if (legal_after(p, (uint16_t)(lsb(c) | p->ep << 6))) return 1;
    return 0;
}

/* The repetition key: equal exactly when python-chess's transposition keys are equal. */
static U64 rkey(const Pos *p) { return p->key ^ (legal_en_passant(p) ? Z_EP[p->ep & 7] : 0); }

#define DARK_SQUARES 0xAA55AA55AA55AA55ULL

static int insufficient_for(const Pos *p, int c) {
    U64 mine = p->occ[c];
    U64 pawns = p->pc[0][PAWN] | p->pc[1][PAWN], knights = p->pc[0][KNIGHT] | p->pc[1][KNIGHT];
    U64 bishops = p->pc[0][BISHOP] | p->pc[1][BISHOP], rooks = p->pc[0][ROOK] | p->pc[1][ROOK];
    U64 queens = p->pc[0][QUEEN] | p->pc[1][QUEEN], kings = p->pc[0][KING] | p->pc[1][KING];
    if (mine & (pawns | rooks | queens)) return 0;
    if (mine & knights) return popcount(mine) <= 2 && !(p->occ[c ^ 1] & ~kings & ~queens);
    if (mine & bishops) {
        int same_colour = !(bishops & DARK_SQUARES) || !(bishops & ~DARK_SQUARES);
        return same_colour && !pawns && !knights;
    }
    return 1;
}

static int insufficient_material(const Pos *p) { return insufficient_for(p, WHITE) && insufficient_for(p, BLACK); }

static int piece_of(char c) {
    const char *names = "PNBRQKpnbrqk";
    const char *at = strchr(names, c);
    return (c && at) ? (int)(at - names) : -1;
}

static int parse_fen(Pos *p, const char *fen) {
    memset(p, 0, sizeof *p);
    memset(p->sq, -1, sizeof p->sq);
    p->ep = -1;
    const char *c = fen;
    int rank = 7, file = 0;
    for (; *c && *c != ' '; c++) {
        if (*c == '/') {
            rank--;
            file = 0;
        } else if (*c >= '1' && *c <= '8') {
            file += *c - '0';
        } else {
            int pc = piece_of(*c);
            if (pc < 0 || file > 7 || rank < 0) return -1;
            put(p, rank * 8 + file, pc);
            file++;
        }
    }
    if (popcount(p->pc[WHITE][KING]) != 1 || popcount(p->pc[BLACK][KING]) != 1) return -1;
    while (*c == ' ') c++;
    if (*c == 'b') p->stm = BLACK;
    else if (*c != 'w') return -1;
    if (*c) c++;
    while (*c == ' ') c++;
    int castle = 0;
    for (; *c && *c != ' '; c++) {
        if (*c == 'K') castle |= 1;
        else if (*c == 'Q') castle |= 2;
        else if (*c == 'k') castle |= 4;
        else if (*c == 'q') castle |= 8;
        else if (*c != '-') return -1; /* Shredder/X-FEN castling: Chess960, not handled here */
    }
    /* Keep only the rights whose king and rook are on their squares (clean_castling_rights). */
    if (p->sq[4] != KING || p->sq[7] != ROOK) castle &= ~1;
    if (p->sq[4] != KING || p->sq[0] != ROOK) castle &= ~2;
    if (p->sq[60] != 6 + KING || p->sq[63] != 6 + ROOK) castle &= ~4;
    if (p->sq[60] != 6 + KING || p->sq[56] != 6 + ROOK) castle &= ~8;
    p->castle = (uint8_t)castle;
    while (*c == ' ') c++;
    if (*c >= 'a' && *c <= 'h' && c[1] >= '1' && c[1] <= '8') {
        p->ep = (int8_t)((c[1] - '1') * 8 + (c[0] - 'a'));
        c += 2;
    } else if (*c == '-') {
        c++;
    }
    while (*c == ' ') c++;
    if (*c >= '0' && *c <= '9') p->half = (uint16_t)atoi(c);
    p->key ^= Z_CASTLE[p->castle];
    if (p->stm == BLACK) p->key ^= Z_STM;
    return 0;
}

static void write_fen(const Pos *p, char *out) {
    const char *names = "PNBRQKpnbrqk";
    char *o = out;
    for (int rank = 7; rank >= 0; rank--) {
        int empty = 0;
        for (int file = 0; file < 8; file++) {
            int pc = p->sq[rank * 8 + file];
            if (pc < 0) {
                empty++;
                continue;
            }
            if (empty) *o++ = (char)('0' + empty);
            empty = 0;
            *o++ = names[pc];
        }
        if (empty) *o++ = (char)('0' + empty);
        if (rank) *o++ = '/';
    }
    *o++ = ' ';
    *o++ = p->stm == WHITE ? 'w' : 'b';
    *o++ = ' ';
    if (!p->castle) *o++ = '-';
    if (p->castle & 1) *o++ = 'K';
    if (p->castle & 2) *o++ = 'Q';
    if (p->castle & 4) *o++ = 'k';
    if (p->castle & 8) *o++ = 'q';
    *o++ = ' ';
    if (legal_en_passant(p)) {
        *o++ = (char)('a' + (p->ep & 7));
        *o++ = (char)('1' + (p->ep >> 3));
    } else {
        *o++ = '-';
    }
    sprintf(o, " %d 1", p->half);
}

static int policy_index(uint16_t m, int stm) {
    int flip = stm == BLACK ? 56 : 0;
    int from = (m & 63) ^ flip, to = ((m >> 6) & 63) ^ flip, promo = m >> 12;
    if (promo == 0 || promo == 5) return BY_SQ[from][to];
    int plane = 64 + ((to & 7) - (from & 7) + 1) * 3 + (promo - 2);
    return plane * 64 + from;
}

/* ------------------------------------------------------------------ tree */

typedef struct {
    uint32_t N;       /* visits through the edge leading here, virtual ones included */
    uint32_t n_total; /* sum of the children's N */
    uint32_t visits;  /* real visits, the node's own evaluation included */
    int32_t edges;    /* first edge in the edge arena */
    uint16_t nedges;
    uint8_t state, tb;
    double W, D;          /* edge sums, for the side to move at the parent */
    double vsum, dsum;    /* node sums, for the side to move here */
    float tv, td;         /* game-end value and draw, when terminal */
    float wdl[3];
} Node;

typedef struct {
    uint16_t move;
    f16 prior;
    int32_t child;
} Edge;

typedef struct {
    int32_t path[MAX_DEPTH + 1];
    int depth;
    int32_t leaf;
    int nmoves;
    uint16_t moves[MAX_MOVES];
    U64 ckey;
    uint8_t tb_candidate, resolved;
    Pos pos;
} Slot;

typedef struct {
    U64 key;
    float wdl[3];
    uint16_t n, cap;
    f16 *priors;
} CacheEntry;

typedef struct {
    Node *nodes;
    int32_t nn, ncap;
    Edge *edges;
    int64_t ne, ecap;
    int32_t root;

    Pos *stack; /* positions from the start position; stack[game_len] is the root */
    U64 *rkeys;
    int scap, game_len;
    uint16_t *game_moves;
    int gm_cap;
    char fen[128];

    double c_puct, fpu_reduction, c_base, c_factor, inv_temperature, draw_score, contempt;
    int twofold, history, tb_pieces, root_stm;

    CacheEntry *cache;
    uint64_t cache_mask;

    Slot *slots[2];
    float *planes[2];
    int nslots[2];
    int capacity, nplanes;

    uint8_t *mask;
    int mask_len;
} Search;

static int grow_nodes(Search *s, int32_t need) {
    if (need <= s->ncap) return 0;
    int32_t cap = s->ncap ? s->ncap : 4096;
    while (cap < need) cap *= 2;
    Node *n = realloc(s->nodes, (size_t)cap * sizeof(Node));
    if (!n) return -1;
    s->nodes = n;
    s->ncap = cap;
    return 0;
}

static int grow_edges(Search *s, int64_t need) {
    if (need <= s->ecap) return 0;
    int64_t cap = s->ecap ? s->ecap : 65536;
    while (cap < need) cap *= 2;
    Edge *e = realloc(s->edges, (size_t)cap * sizeof(Edge));
    if (!e) return -1;
    s->edges = e;
    s->ecap = cap;
    return 0;
}

static int32_t new_node(Search *s) {
    if (grow_nodes(s, s->nn + 1)) return -1;
    Node *n = &s->nodes[s->nn];
    memset(n, 0, sizeof *n);
    n->edges = -1;
    n->state = S_NEW;
    return s->nn++;
}

static void expand_node(Search *s, int32_t ni, const uint16_t *moves, int nm, const f16 *priors,
                        const float *wdl) {
    if (grow_edges(s, s->ne + nm)) return;
    int64_t off = s->ne;
    s->ne += nm;
    for (int i = 0; i < nm; i++) {
        s->edges[off + i].move = moves[i];
        s->edges[off + i].prior = priors[i];
        s->edges[off + i].child = -1;
    }
    Node *n = &s->nodes[ni];
    n->edges = (int32_t)off;
    n->nedges = (uint16_t)nm;
    n->state = S_EXPANDED;
    n->visits = 1;
    n->vsum = (double)wdl[0] - (double)wdl[2];
    n->dsum = wdl[1];
    memcpy(n->wdl, wdl, sizeof n->wdl);
}

static void set_terminal(Node *n, double value, double draw, int tb) {
    n->state = S_TERMINAL;
    n->tb = (uint8_t)tb;
    n->tv = (float)value;
    n->td = (float)draw;
    /* wdl_from_q(value, draw): exact for the three game ends used here */
    double d = draw < 0 ? 0 : draw > 1 ? 1 : draw;
    double w = (1.0 + value - d) / 2.0, l = (1.0 - value - d) / 2.0;
    w = w < 0 ? 0 : w > 1 ? 1 : w;
    l = l < 0 ? 0 : l > 1 ? 1 : l;
    double t = w + d + l;
    n->wdl[0] = (float)(w / t);
    n->wdl[1] = (float)(d / t);
    n->wdl[2] = (float)(l / t);
    n->visits = 1;
    n->vsum = (double)n->wdl[0] - (double)n->wdl[2];
    n->dsum = n->wdl[1];
}

/* A game end's value for the side to move ``stm``, with contempt (mcts.MCTS._leaf). */
static void leaf_value(const Search *s, double tv, double td, int stm, double *v, double *d) {
    *v = tv;
    *d = td;
    if (td >= 1.0 && s->contempt != 0.0) *v = stm == s->root_stm ? -s->contempt : s->contempt;
}

static void backup(Search *s, const int32_t *path, int depth, double value, double draw) {
    double v = -value;
    for (int k = depth; k >= 1; k--) {
        Node *c = &s->nodes[path[k]], *p = &s->nodes[path[k - 1]];
        c->W += v + 1.0;
        c->D += draw;
        p->visits++;
        p->vsum += v;
        p->dsum += draw;
        v = -v;
    }
}

static void revert(Search *s, const int32_t *path, int depth) {
    for (int k = 1; k <= depth; k++) {
        Node *c = &s->nodes[path[k]];
        c->N--;
        c->W += 1.0;
        s->nodes[path[k - 1]].n_total--;
    }
}

/* Earlier occurrences of stack[idx] in the game (stops counting at 2). */
static int repetitions(const Search *s, int idx) {
    int limit = s->stack[idx].half < idx ? s->stack[idx].half : idx, count = 0;
    U64 key = s->rkeys[idx];
    for (int n = 2; n <= limit; n += 2)
        if (s->rkeys[idx - n] == key && ++count >= 2) break;
    return count;
}

static int repeated_within(const Search *s, int top, int plies) {
    int limit = plies;
    if (s->stack[top].half < limit) limit = s->stack[top].half;
    if (top < limit) limit = top;
    for (int n = 4; n <= limit; n += 2)
        if (s->rkeys[top - n] == s->rkeys[top]) return 1;
    return 0;
}

/* mcts.terminal_value: 1 and (value, draw) for the side to move if the game is over. */
static int game_over(const Search *s, int top, int nm, int since, double *v, double *d) {
    const Pos *p = &s->stack[top];
    *v = 0.0;
    *d = 1.0;
    if (nm == 0) {
        if (in_check(p)) {
            *v = -1.0;
            *d = 0.0;
        }
        return 1;
    }
    if (insufficient_material(p) || p->half >= 100) return 1;
    if (since >= 4 && repeated_within(s, top, since)) return 1;
    return repetitions(s, top) >= 2;
}

static U64 cache_key(const Search *s, int top, int repeated) {
    U64 k = s->rkeys[top] ^ (repeated ? Z_REP : 0);
    for (int j = 1; j <= s->history; j++) {
        U64 h = top - j >= 0 ? s->rkeys[top - j] : Z_NONE;
        k ^= (h << j) | (h >> (64 - j));
    }
    return k;
}

static CacheEntry *cache_get(Search *s, U64 key, int nm) {
    if (!s->cache) return NULL;
    CacheEntry *e = &s->cache[key & s->cache_mask];
    return (e->priors && e->key == key && e->n == nm) ? e : NULL;
}

static void cache_put(Search *s, U64 key, int nm, const f16 *priors, const float *wdl) {
    if (!s->cache || nm <= 0) return;
    CacheEntry *e = &s->cache[key & s->cache_mask];
    if (e->cap < nm) {
        f16 *mem = realloc(e->priors, (size_t)nm * sizeof(f16));
        if (!mem) return;
        e->priors = mem;
        e->cap = (uint16_t)nm;
    }
    memcpy(e->priors, priors, (size_t)nm * sizeof(f16));
    memcpy(e->wdl, wdl, sizeof e->wdl);
    e->n = (uint16_t)nm;
    e->key = key;
}

static void fill(float *plane, float value) {
    for (int i = 0; i < 64; i++) plane[i] = value;
}

/* encode.encode_board for stack[top]: planes from the side to move's point of view. */
static void write_planes(Search *s, float *out, int top, int repeated) {
    memset(out, 0, (size_t)s->nplanes * 64 * sizeof(float));
    const Pos *p = &s->stack[top];
    int us = p->stm, flip = us == BLACK ? 56 : 0, H = s->history, stm_plane = 12 * (H + 1);
    for (int k = 0; k <= H && top - k >= 0; k++) {
        const Pos *q = &s->stack[top - k];
        for (int side = 0; side < 2; side++) {
            int colour = side ? us ^ 1 : us;
            for (int t = 0; t < 6; t++) {
                float *plane = out + (12 * k + 6 * side + t) * 64;
                for (U64 b = q->pc[colour][t]; b; b &= b - 1) plane[lsb(b) ^ flip] = 1.0f;
            }
        }
        if (k == 0 ? repeated : repetitions(s, top - k) >= 1) fill(out + (stm_plane + 6 + k) * 64, 1.0f);
    }
    if (us == WHITE) fill(out + stm_plane * 64, 1.0f);
    int castle = us == WHITE ? p->castle : ((p->castle >> 2) | ((p->castle & 3) << 2));
    for (int bit = 0; bit < 4; bit++)
        if (castle >> bit & 1) fill(out + (stm_plane + 1 + bit) * 64, 1.0f);
    if (legal_en_passant(p)) out[(stm_plane + 5) * 64 + 40 + (p->ep & 7)] = 1.0f;
    fill(out + (stm_plane + 7 + H) * 64, (float)(p->half < 255 ? p->half : 255) / 100.0f);
    fill(out + (stm_plane + 8 + H) * 64, 1.0f);
}

static int select_edge(const Search *s, int32_t ni, const uint8_t *mask) {
    const Node *n = &s->nodes[ni];
    const Edge *e = &s->edges[n->edges];
    int k = n->nedges;
    double visited_prior = 0.0;
    for (int i = 0; i < k; i++)
        if (e[i].child >= 0 && s->nodes[e[i].child].N > 0) visited_prior += (double)e[i].prior;
    double fpu = n->vsum / n->visits - s->fpu_reduction * sqrt(visited_prior);
    double c = s->c_puct;
    if (s->c_factor != 0.0) c += s->c_factor * log((n->n_total + s->c_base) / s->c_base);
    double factor = c * sqrt((double)n->n_total + 1.0);
    int best = -1;
    double best_score = -INFINITY;
    for (int i = 0; i < k; i++) {
        if (mask && !mask[i]) continue;
        double visits = 0.0, q = fpu;
        if (e[i].child >= 0) {
            const Node *c = &s->nodes[e[i].child];
            if (c->N > 0) {
                visits = c->N;
                q = c->W / visits;
            }
        }
        double score = q + factor * (double)e[i].prior / (visits + 1.0);
        if (score > best_score) {
            best_score = score;
            best = i;
        }
    }
    return best < 0 ? 0 : best;
}

static void priors_from_logits(const Search *s, const Pos *p, const uint16_t *moves, int nm,
                               const float *logits, f16 *out) {
    double tmp[MAX_MOVES], top = -INFINITY, sum = 0.0;
    for (int i = 0; i < nm; i++) {
        tmp[i] = logits[policy_index(moves[i], p->stm)];
        if (tmp[i] > top) top = tmp[i];
    }
    double inv_t = nm > 1 ? s->inv_temperature : 1.0;
    for (int i = 0; i < nm; i++) {
        tmp[i] = exp((tmp[i] - top) * inv_t);
        sum += tmp[i];
    }
    for (int i = 0; i < nm; i++) out[i] = (f16)(tmp[i] / sum);
}

/* ------------------------------------------------------------------ API */

void hn_free(Search *s);

Search *hn_new(int capacity, int history, int64_t cache_size) {
    init_tables();
    Search *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->capacity = capacity < 1 ? 1 : capacity;
    s->history = history;
    s->nplanes = 13 * (history + 1) + 8;
    s->root = -1;
    s->inv_temperature = 1.0;
    s->c_puct = 1.0;
    s->c_base = 19652.0;
    for (int b = 0; b < 2; b++) {
        s->slots[b] = calloc((size_t)s->capacity, sizeof(Slot));
        s->planes[b] = calloc((size_t)s->capacity * s->nplanes * 64, sizeof(float));
        if (!s->slots[b] || !s->planes[b]) {
            hn_free(s);
            return NULL;
        }
    }
    if (cache_size > 0) {
        uint64_t size = 1;
        while (size < (uint64_t)cache_size) size <<= 1;
        s->cache = calloc(size, sizeof(CacheEntry));
        s->cache_mask = size - 1;
        if (!s->cache) {
            hn_free(s);
            return NULL;
        }
    }
    return s;
}

void hn_clear_cache(Search *s) {
    if (!s->cache) return;
    for (uint64_t i = 0; i <= s->cache_mask; i++) {
        free(s->cache[i].priors);
        s->cache[i].priors = NULL;
        s->cache[i].cap = s->cache[i].n = 0;
    }
}

void hn_free(Search *s) {
    if (!s) return;
    hn_clear_cache(s);
    free(s->cache);
    for (int b = 0; b < 2; b++) {
        free(s->slots[b]);
        free(s->planes[b]);
    }
    free(s->nodes);
    free(s->edges);
    free(s->stack);
    free(s->rkeys);
    free(s->game_moves);
    free(s->mask);
    free(s);
}

void hn_set_params(Search *s, double c_puct, double fpu_reduction, double c_base, double c_factor,
                   double temperature, double draw_score, int twofold, int tb_pieces) {
    s->c_puct = c_puct;
    s->fpu_reduction = fpu_reduction;
    s->c_base = c_base;
    s->c_factor = c_factor;
    s->inv_temperature = 1.0 / temperature;
    s->draw_score = draw_score;
    s->twofold = twofold;
    s->tb_pieces = tb_pieces;
}

int hn_nplanes(const Search *s) { return s->nplanes; }
float *hn_planes(Search *s, int b) { return s->planes[b]; }

void hn_reset(Search *s) {
    s->root = -1;
    s->nn = 0;
    s->ne = 0;
    s->nslots[0] = s->nslots[1] = 0;
}

static int64_t subtree_size(const Search *s, int32_t ni, int64_t *edges) {
    const Node *n = &s->nodes[ni];
    int64_t count = 1;
    if (n->state == S_EXPANDED) {
        *edges += n->nedges;
        for (int i = 0; i < n->nedges; i++) {
            int32_t c = s->edges[n->edges + i].child;
            if (c >= 0) count += subtree_size(s, c, edges);
        }
    }
    return count;
}

static int32_t copy_subtree(const Search *s, Node *nodes, int32_t *nn, Edge *edges, int64_t *ne, int32_t old) {
    int32_t idx = (*nn)++;
    const Node *o = &s->nodes[old];
    nodes[idx] = *o;
    if (o->state == S_EXPANDED) {
        int64_t off = *ne;
        *ne += o->nedges;
        nodes[idx].edges = (int32_t)off;
        for (int i = 0; i < o->nedges; i++) edges[off + i] = s->edges[o->edges + i];
        for (int i = 0; i < o->nedges; i++)
            if (edges[off + i].child >= 0)
                edges[off + i].child = copy_subtree(s, nodes, nn, edges, ne, s->edges[o->edges + i].child);
    }
    return idx;
}

/* Keep only the subtree under ``root``, in fresh arenas. */
static int keep_subtree(Search *s, int32_t root) {
    int64_t ecount = 0, ncount = subtree_size(s, root, &ecount);
    int32_t ncap = 4096;
    while (ncap < ncount * 2) ncap *= 2;
    int64_t ecap = 65536;
    while (ecap < ecount * 2) ecap *= 2;
    Node *nodes = malloc((size_t)ncap * sizeof(Node));
    Edge *edges = malloc((size_t)ecap * sizeof(Edge));
    if (!nodes || !edges) {
        free(nodes);
        free(edges);
        return -1;
    }
    int32_t nn = 0;
    int64_t ne = 0;
    copy_subtree(s, nodes, &nn, edges, &ne, root);
    free(s->nodes);
    free(s->edges);
    s->nodes = nodes;
    s->ncap = ncap;
    s->nn = nn;
    s->edges = edges;
    s->ecap = ecap;
    s->ne = ne;
    s->root = 0;
    return 0;
}

/* Set the position to search: the start position and the moves played from it. Keeps the
 * subtree of the previous search when this position follows from its root by an even number
 * of moves already in the tree, and that root has fewer than max_nodes / 2 visits. Returns
 * the visits kept (0 for a fresh tree), or -1 for a bad FEN or an illegal move. */
int64_t hn_set_position(Search *s, const char *fen, const uint16_t *moves, int nm, int64_t max_nodes) {
    s->nslots[0] = s->nslots[1] = 0;
    if (strlen(fen) >= sizeof s->fen) return -1;
    int need = nm + MAX_DEPTH + 2;
    if (need > s->scap) {
        Pos *stack = realloc(s->stack, (size_t)need * sizeof(Pos));
        if (!stack) return -1;
        s->stack = stack;
        U64 *keys = realloc(s->rkeys, (size_t)need * sizeof(U64));
        if (!keys) return -1;
        s->rkeys = keys;
        s->scap = need;
    }
    if (parse_fen(&s->stack[0], fen)) return -1;
    s->rkeys[0] = rkey(&s->stack[0]);
    for (int i = 0; i < nm; i++) {
        uint16_t legal[MAX_MOVES];
        int k = generate_legal(&s->stack[i], legal), found = 0;
        for (int j = 0; j < k && !found; j++) found = legal[j] == moves[i];
        if (!found) return -1;
        s->stack[i + 1] = s->stack[i];
        make_move(&s->stack[i + 1], moves[i]);
        s->rkeys[i + 1] = rkey(&s->stack[i + 1]);
    }

    int32_t node = -1;
    if (s->root >= 0 && strcmp(fen, s->fen) == 0 && nm >= s->game_len && (nm - s->game_len) % 2 == 0 &&
        memcmp(moves, s->game_moves, (size_t)s->game_len * sizeof(uint16_t)) == 0) {
        node = s->root;
        for (int i = s->game_len; i < nm && node >= 0; i++) {
            const Node *n = &s->nodes[node];
            int32_t next = -1;
            for (int j = 0; j < n->nedges; j++) {
                const Edge *e = &s->edges[n->edges + j];
                if (e->move == moves[i]) {
                    next = e->child;
                    break;
                }
            }
            node = (next >= 0 && s->nodes[next].state == S_EXPANDED) ? next : -1;
        }
        if (node >= 0 && s->nodes[node].visits >= max_nodes / 2) node = -1;
    }

    if (nm > s->gm_cap) {
        uint16_t *gm = realloc(s->game_moves, (size_t)nm * sizeof(uint16_t));
        if (!gm) return -1;
        s->game_moves = gm;
        s->gm_cap = nm;
    }
    if (nm) memcpy(s->game_moves, moves, (size_t)nm * sizeof(uint16_t));
    s->game_len = nm;
    strcpy(s->fen, fen);
    s->root_stm = s->stack[nm].stm;

    if (node < 0) {
        hn_reset(s);
        return 0;
    }
    if (node != s->root && keep_subtree(s, node)) {
        hn_reset(s);
        return 0;
    }
    return s->nodes[s->root].visits;
}

/* Make sure the root is expanded. Returns 0 when it is, 1 when slot 0 of batch b holds the
 * root for the network (pass the result to hn_expand), 2 when the game is over at the root
 * (out = value, draw). */
int hn_prepare_root(Search *s, int b, double *out) {
    if (s->root >= 0 && s->nodes[s->root].state == S_EXPANDED) return 0;
    hn_reset(s);
    s->root = new_node(s);
    if (s->root < 0) return -1;
    int top = s->game_len;
    Slot *x = &s->slots[b][0];
    int nm = generate_legal(&s->stack[top], x->moves);
    double v, d;
    if (game_over(s, top, nm, 0, &v, &d)) {
        out[0] = v;
        out[1] = d;
        hn_reset(s);
        return 2;
    }
    int repeated = repetitions(s, top) >= 1;
    U64 key = cache_key(s, top, repeated);
    CacheEntry *e = cache_get(s, key, nm);
    if (e) {
        expand_node(s, s->root, x->moves, nm, e->priors, e->wdl);
        return 0;
    }
    s->nodes[s->root].state = S_PENDING;
    x->depth = 0;
    x->path[0] = s->root;
    x->leaf = s->root;
    x->nmoves = nm;
    x->ckey = key;
    x->tb_candidate = 0;
    x->resolved = 0;
    x->pos = s->stack[top];
    write_planes(s, s->planes[b], top, repeated);
    s->nslots[b] = 1;
    return 1;
}

/* Contempt for this search, from the root's value (mcts.MCTS.search). Returns it. */
double hn_begin(Search *s) {
    const Node *r = &s->nodes[s->root];
    double q = r->vsum / r->visits, scale = q / 0.25;
    scale = scale < 0 ? 0 : scale > 1 ? 1 : scale;
    s->contempt = s->draw_score * scale;
    return s->contempt;
}

int hn_set_mask(Search *s, const uint8_t *mask, int n) {
    if (!mask) {
        free(s->mask);
        s->mask = NULL;
        s->mask_len = 0;
        return 0;
    }
    uint8_t *m = realloc(s->mask, (size_t)(n > 0 ? n : 1));
    if (!m) return -1;
    memcpy(m, mask, (size_t)n);
    s->mask = m;
    s->mask_len = n;
    return 0;
}

/* Walk the tree up to ``want`` times (mcts.MCTS._gather). Game ends and cached positions are
 * backed up at once; new leaves go to batch b for the network. stats = completed playouts,
 * sum of depths, max depth, collisions, tablebase candidates. Returns the leaves in the batch. */
int hn_gather(Search *s, int b, int want, int64_t *stats) {
    Slot *slots = s->slots[b];
    int n = 0, done = 0, collisions = 0, tb = 0, depth_max = 0;
    int64_t depth_sum = 0;
    if (want > s->capacity) want = s->capacity;
    const uint8_t *mask = (s->mask && s->mask_len == s->nodes[s->root].nedges) ? s->mask : NULL;
    while (done + n < want && collisions < want) {
        Slot *x = &slots[n];
        int32_t node = s->root, child = -1;
        int depth = 0, top = s->game_len;
        x->path[0] = node;
        for (;;) {
            int i = select_edge(s, node, depth == 0 ? mask : NULL);
            int64_t ei = s->nodes[node].edges + i;
            if (s->edges[ei].child < 0) {
                int32_t fresh = new_node(s);
                if (fresh < 0) {
                    revert(s, x->path, depth);
                    goto out;
                }
                s->edges[ei].child = fresh;
            }
            child = s->edges[ei].child;
            Node *c = &s->nodes[child];
            c->N++;
            c->W -= 1.0;
            s->nodes[node].n_total++;
            x->path[++depth] = child;
            s->stack[top + 1] = s->stack[top];
            make_move(&s->stack[top + 1], s->edges[ei].move);
            top++;
            s->rkeys[top] = rkey(&s->stack[top]);
            if (c->state != S_EXPANDED || depth >= MAX_DEPTH) break;
            node = child;
        }
        Node *c = &s->nodes[child];
        x->depth = depth;
        x->leaf = child;
        if (c->state == S_TERMINAL) {
            double v, d;
            leaf_value(s, c->tv, c->td, s->stack[top].stm, &v, &d);
            c->visits++;
            c->vsum += v;
            c->dsum += d;
            backup(s, x->path, depth, v, d);
            done++;
        } else if (c->state == S_PENDING) {
            revert(s, x->path, depth);
            collisions++;
            depth = 0;
        } else if (c->state == S_EXPANDED) { /* the depth cap: back up the node's own average */
            double v = c->vsum / c->visits, d = c->dsum / c->visits;
            c->visits++;
            c->vsum += v;
            c->dsum += d;
            backup(s, x->path, depth, v, d);
            done++;
        } else {
            int nm = generate_legal(&s->stack[top], x->moves);
            double tv, td;
            x->nmoves = nm;
            if (game_over(s, top, nm, s->twofold ? depth : 0, &tv, &td)) {
                double v, d;
                set_terminal(c, tv, td, 0);
                leaf_value(s, tv, td, s->stack[top].stm, &v, &d);
                backup(s, x->path, depth, v, d);
                done++;
            } else {
                const Pos *p = &s->stack[top];
                int repeated = repetitions(s, top) >= 1;
                int candidate = s->tb_pieces && !p->castle && popcount(p->occ[0] | p->occ[1]) <= s->tb_pieces;
                x->ckey = cache_key(s, top, repeated);
                CacheEntry *e = candidate ? NULL : cache_get(s, x->ckey, nm);
                if (e) {
                    expand_node(s, child, x->moves, nm, e->priors, e->wdl);
                    backup(s, x->path, depth, (double)e->wdl[0] - (double)e->wdl[2], e->wdl[1]);
                    done++;
                } else {
                    c->state = S_PENDING;
                    x->tb_candidate = (uint8_t)candidate;
                    x->resolved = 0;
                    x->pos = *p;
                    tb += candidate;
                    write_planes(s, s->planes[b] + (size_t)n * s->nplanes * 64, top, repeated);
                    n++;
                }
            }
        }
        depth_sum += depth;
        if (depth > depth_max) depth_max = depth;
    }
out:
    s->nslots[b] = n;
    stats[0] = done;
    stats[1] = depth_sum;
    stats[2] = depth_max;
    stats[3] = collisions;
    stats[4] = tb;
    return n;
}

int hn_tb_candidate(const Search *s, int b, int i) { return s->slots[b][i].tb_candidate; }

void hn_slot_fen(const Search *s, int b, int i, char *out) { write_fen(&s->slots[b][i].pos, out); }

/* Score leaf i of batch b as a game end found by the tablebases (value, draw for the side to
 * move there) and back it up; hn_compact then drops it from the batch. */
void hn_resolve(Search *s, int b, int i, double value, double draw) {
    Slot *x = &s->slots[b][i];
    Node *c = &s->nodes[x->leaf];
    double v, d;
    set_terminal(c, value, draw, 1);
    leaf_value(s, value, draw, x->pos.stm, &v, &d);
    backup(s, x->path, x->depth, v, d);
    x->resolved = 1;
}

int hn_compact(Search *s, int b) {
    Slot *slots = s->slots[b];
    size_t size = (size_t)s->nplanes * 64;
    int k = 0;
    for (int i = 0; i < s->nslots[b]; i++) {
        if (slots[i].resolved) continue;
        if (k != i) {
            slots[k] = slots[i];
            memcpy(s->planes[b] + k * size, s->planes[b] + i * size, size * sizeof(float));
        }
        k++;
    }
    s->nslots[b] = k;
    return k;
}

/* Attach the network's results for batch b (logits (n, 4672), W/D/L (n, 3)) and back them up. */
int hn_expand(Search *s, int b, const float *logits, const float *wdl, int n) {
    if (n != s->nslots[b]) return -1;
    for (int i = 0; i < n; i++) {
        Slot *x = &s->slots[b][i];
        f16 priors[MAX_MOVES];
        const float *w = wdl + 3 * i;
        priors_from_logits(s, &x->pos, x->moves, x->nmoves, logits + (size_t)i * POLICY_SIZE, priors);
        if (s->nodes[x->leaf].state == S_PENDING) expand_node(s, x->leaf, x->moves, x->nmoves, priors, w);
        cache_put(s, x->ckey, x->nmoves, priors, w);
        if (x->depth > 0) backup(s, x->path, x->depth, (double)w[0] - (double)w[2], w[1]);
    }
    s->nslots[b] = 0;
    return n;
}

/* Undo a batch that will never be evaluated (an error between gather and expand). */
void hn_cancel(Search *s, int b) {
    for (int i = 0; i < s->nslots[b]; i++) {
        Slot *x = &s->slots[b][i];
        if (x->resolved) continue;
        Node *c = &s->nodes[x->leaf];
        if (c->state == S_PENDING) c->state = S_NEW;
        revert(s, x->path, x->depth);
    }
    s->nslots[b] = 0;
    if (s->root >= 0 && s->nodes[s->root].state != S_EXPANDED) hn_reset(s);
}

/* Root statistics: out = visits, value sum, draw sum, W, D, L of its evaluation, n_total.
 * Returns the number of root moves. */
int hn_root_info(const Search *s, double *out) {
    const Node *r = &s->nodes[s->root];
    out[0] = r->visits;
    out[1] = r->vsum;
    out[2] = r->dsum;
    out[3] = r->wdl[0];
    out[4] = r->wdl[1];
    out[5] = r->wdl[2];
    out[6] = r->n_total;
    return r->nedges;
}

void hn_root_edges(const Search *s, uint16_t *moves, float *priors, double *N, double *W, double *D) {
    const Node *r = &s->nodes[s->root];
    for (int i = 0; i < r->nedges; i++) {
        const Edge *e = &s->edges[r->edges + i];
        if (moves) moves[i] = e->move;
        if (priors) priors[i] = (float)e->prior;
        double n = 0, w = 0, d = 0;
        if (e->child >= 0) {
            const Node *c = &s->nodes[e->child];
            n = c->N;
            w = c->W;
            d = c->D;
        }
        N[i] = n;
        W[i] = w;
        if (D) D[i] = d;
    }
}

/* Principal variation through root move i: the most visited move at each node. *mate is set
 * when it ends in a checkmate found by the rules (not the tablebases). */
int hn_pv(const Search *s, int i, uint16_t *out, int maxlen, int *mate) {
    const Node *r = &s->nodes[s->root];
    const Edge *e = &s->edges[r->edges + i];
    int len = 0;
    out[len++] = e->move;
    int32_t node = e->child;
    while (node >= 0 && s->nodes[node].state == S_EXPANDED && len < maxlen) {
        const Node *n = &s->nodes[node];
        int best = -1;
        uint32_t most = 0;
        for (int j = 0; j < n->nedges; j++) {
            int32_t c = s->edges[n->edges + j].child;
            uint32_t visits = c >= 0 ? s->nodes[c].N : 0;
            if (visits > most) {
                most = visits;
                best = j;
            }
        }
        if (best < 0) break;
        out[len++] = s->edges[n->edges + best].move;
        node = s->edges[n->edges + best].child;
    }
    *mate = node >= 0 && s->nodes[node].state == S_TERMINAL && s->nodes[node].tv == -1.0f &&
            s->nodes[node].td == 0.0f && !s->nodes[node].tb;
    return len;
}

int64_t hn_tree_nodes(const Search *s) { return s->nn; }

static int check_node(const Search *s, int32_t ni) {
    const Node *n = &s->nodes[ni];
    if (n->state == S_PENDING) return 1;
    if (n->state != S_EXPANDED) return 0;
    uint64_t sum = 0;
    for (int i = 0; i < n->nedges; i++) {
        int32_t c = s->edges[n->edges + i].child;
        if (c < 0) continue;
        const Node *ch = &s->nodes[c];
        sum += ch->N;
        if (fabs(ch->W) > ch->N + 1e-6) return 2;
        if (ch->state == S_EXPANDED && ch->visits != ch->N) return 3;
        int bad = check_node(s, c);
        if (bad) return bad;
    }
    if (n->n_total != sum) return 4;
    if (n->visits != 1 + sum) return 5;
    return 0;
}

/* Tests: 0 when visit bookkeeping holds everywhere and no virtual loss or pending leaf is
 * left in the tree, else a code for the first broken rule. */
int hn_check_tree(const Search *s) { return s->root < 0 ? 0 : check_node(s, s->root); }

/* ------------------------------------------------------------------ testing hooks */

/* Legal moves of a FEN (standalone, for tests against python-chess). Returns the count or -1. */
int hn_legal_moves(const char *fen, uint16_t *out) {
    init_tables();
    Pos p;
    if (parse_fen(&p, fen)) return -1;
    return generate_legal(&p, out);
}

static int64_t perft(const Pos *p, int depth) {
    uint16_t moves[MAX_MOVES];
    int n = generate_legal(p, moves);
    if (depth <= 1) return depth == 1 ? n : 1;
    int64_t total = 0;
    for (int i = 0; i < n; i++) {
        Pos q = *p;
        make_move(&q, moves[i]);
        total += perft(&q, depth - 1);
    }
    return total;
}

int64_t hn_perft(const char *fen, int depth) {
    init_tables();
    Pos p;
    if (parse_fen(&p, fen)) return -1;
    return perft(&p, depth);
}

/* FEN after ``moves`` from ``fen`` (tests: checks make_move and the FEN writer). */
int hn_fen_after(const char *fen, const uint16_t *moves, int nm, char *out) {
    init_tables();
    Pos p;
    if (parse_fen(&p, fen)) return -1;
    for (int i = 0; i < nm; i++) make_move(&p, moves[i]);
    write_fen(&p, out);
    return 0;
}

/* Planes and game-end status of the position after ``moves`` from ``fen``, as the search sees
 * it at a leaf ``since`` plies below the root (0 = threefold only). Returns -1 on bad input,
 * else 0 (game on) or 1 (over; out_vd = value, draw). */
int hn_probe(Search *s, const char *fen, const uint16_t *moves, int nm, int since, float *planes,
             double *out_vd) {
    if (hn_set_position(s, fen, moves, nm, 0) < 0) return -1;
    hn_reset(s);
    uint16_t legal[MAX_MOVES];
    int k = generate_legal(&s->stack[nm], legal);
    double v, d;
    int over = game_over(s, nm, k, since, &v, &d);
    out_vd[0] = v;
    out_vd[1] = d;
    write_planes(s, planes, nm, repetitions(s, nm) >= 1);
    return over;
}
