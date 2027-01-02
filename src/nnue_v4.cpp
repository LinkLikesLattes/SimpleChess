// -----------------------------------------------------------------------------
// nnue_v4.cpp -- the SCNNUEv4 network: the evaluation of a V4 build (SC_V4, nnue.hpp), in place of nnue.cpp
// and the SCN4/SCN5 loader of nnue_load.cpp (whose threat tables, large pages and probes it shares).
//
// Network (train_bullet/src/v4.rs and v4_inputs.rs; every index here is the trainer's):
//   inputs, per perspective, 101,328:
//     HalfKA       (block * 16 + bucket) * 768 + piece-square                          36,864
//                  bucket: the perspective's king square, mirrored to files a-d, through kBuckets4;
//                  block: 0 no rook or queen on the board, 1 rooks or queens but the perspective's
//                  opponent has no queen, 2 the opponent has a queen
//     FullThreats  36,864 + the threat index of nnue_internal.hpp                       59,808
//     PP_3Wide     36,864 + 59,808 + the pawn-pair index                                 4,560
//     PassedPawns  101,232 + 48 * (own 0 / enemy 1) + square - 8                            96
//                  in the threat orientation; a pawn is passed when no enemy pawn stands ahead of it
//                  on its own or an adjacent file and no pawn of its own side ahead of it on its file
//   FT -> HL, CReLU, pairwise product of the two halves, [side to move | other side]
//   one of the net's stacks, through its table of the 192 keys
//   ((band * 4 + queens) * 3 + pawn layout) * 2 + officers (see key4):
//     a1 = L1(HL -> 32); d1 = [CReLU(a1) | Sq(a1)]; a2 = L2(64 -> 32); d2 = [CReLU(a2) | Sq(a2)];
//     out = L3([d1 | d2] -> 1) + a1[30] - a1[31];  centipawns = 400 x out
//   Sq(a) = min(a^2, 1) squares negative values too, so a neuron below 0 still has an output and a gradient.
//
// Variants, read from the net file's header (one V4 build plays them all):
//   passed dims 0 (the trainer's PASSED=0): no PassedPawns features, 101,232 inputs
//   format: the layer stack
//     3  the network above, 8 stacks by men on the board (the file's table maps key k to k / 24)
//     4  the network above, up to 192 stacks
//     1  as 4 with SCReLU(a) = clamp(a, 0, 1)^2 in place of Sq (a neuron below 0 is silent)
//     2  8 stacks as in 3: a1 = L1(HL -> 32); a2 = L2(SCReLU(a1) -> 32); out = L3(SCReLU(a2) -> 1); no skip
//
// Net files: ".scnnue" (magic SCNQ, tools/net/quantize_v4.py): int8 feature transformer (x127, int16 bias) and
// int8 L1 with one scale per output, float L2/L3 -- the playing net. ".scnnuefl" (magic SCNF, the trainer's
// EXPORT_CKPT): all float -- the self-play labeller's net and the trainer parity check's.
//
// Accumulators are per absolute colour (0 white, 1 black) and kept around make/unmake: int16 sums of int8
// columns for SCNQ, int32 sums of the float columns x 2^22 for SCNF, so an incremental accumulator always
// equals a refresh exactly. A normal move applies the columns it changes; when it changes a perspective's
// HalfKA key (its king crosses a bucket, or a capture changes its block) every man of that perspective moves
// from the old key's columns to the new key's in the same pass. Castling, promotion, en passant and a king
// crossing between the d- and e-files refresh both perspectives.
//
// The float body (L1 of SCNF, L2, L3) is a fixed sequence of fused multiply-adds in every build (NEON, AVX2,
// scalar), so a net evaluates to the same value on every machine.
// -----------------------------------------------------------------------------
#include "nnue_internal.hpp"

#if SC_V4

#include <fstream>
#include <type_traits>
#include <istream>
#include <streambuf>

#include "hce.hpp"

static_assert(!SC_HCE, "the hand-crafted label build (SC_HCE) evaluates without a net: build it without V4");

namespace engine::nnue {

namespace {

// ---- feature set --------------------------------------------------------------
constexpr int KB4 = 16;                                         // king buckets
constexpr int BLOCKS4 = 3;                                      // material blocks
constexpr int HALFKA4 = 768 * KB4 * BLOCKS4;                    // 36,864
constexpr int THREAT_BASE4 = HALFKA4;
constexpr int PASSED_BASE4 = HALFKA4 + THREAT_DIMS + PP_DIMS;   // 101,232
constexpr int PASSED_DIMS4 = 96;
constexpr int INPUTS4 = PASSED_BASE4 + PASSED_DIMS4;            // 101,328
constexpr int L1N = 32;                                         // L1 outputs
constexpr int L2N = 32;                                         // L2 outputs
constexpr int KEYS4 = 192;
static_assert(INPUTS4 == 101328, "SCNNUEv4 has 101,328 inputs per perspective");

// King bucket over the 32 mirrored king squares (rank-major, files a-d), as v4_inputs.rs BUCKET_LAYOUT. A net
// file carries its map; the loader refuses one that differs.
constexpr std::array<std::uint8_t, 32> kBuckets4 = {
     0,  1,  2,  3,
     4,  5,  6,  7,
     8,  9, 10, 11,
     8,  9, 10, 11,
    12, 12, 13, 13,
    12, 12, 13, 13,
    14, 14, 15, 15,
    14, 14, 15, 15,
};
// The bucket of a king square in its own side's frame.
constexpr auto kKingBucket4 = [] {
    std::array<std::uint8_t, 64> t{};
    for (int sq = 0; sq < 64; ++sq) t[sq] = kBuckets4[(sq / 8) * 4 + MIRROR[sq % 8]];
    return t;
}();

// Passed-pawn masks per colour (0 moves up the board, 1 down) and square: the own and adjacent files strictly
// ahead (span), the own file strictly ahead (file).
struct PassMasks4 {
    std::uint64_t span[2][64];
    std::uint64_t file[2][64];
};
constexpr PassMasks4 kPass4 = [] {
    PassMasks4 m{};
    for (int c = 0; c < 2; ++c)
        for (int sq = 0; sq < 64; ++sq) {
            const int f = sq & 7, r = sq >> 3;
            for (int rr = 0; rr < 8; ++rr) {
                if (c == 0 ? rr <= r : rr >= r) continue;
                for (int ff = f - 1; ff <= f + 1; ++ff)
                    if (ff >= 0 && ff < 8) m.span[c][sq] |= 1ull << (rr * 8 + ff);
                m.file[c][sq] |= 1ull << (rr * 8 + f);
            }
        }
    return m;
}();

// The passed pawns of colour c among `own`, against the enemy pawns.
inline std::uint64_t passed4(std::uint64_t own, std::uint64_t enemy, int c) {
    std::uint64_t out = 0;
    for (std::uint64_t bb = own; bb; bb &= bb - 1) {
        const int sq = __builtin_ctzll(bb);
        if (!(kPass4.span[c][sq] & enemy) && !(kPass4.file[c][sq] & own)) out |= 1ull << sq;
    }
    return out;
}

// ---- net ------------------------------------------------------------------------
struct Net4 {
    bool loaded = false;
    bool quant = false;                      // true: SCNQ (int8); false: SCNF (float, fixed-point accumulator)
    bool passed = true;                      // PassedPawns features (passed dims 96; 0 without)
    int format = 1;                          // the layer stack, 1 to 4 (see the top of the file)
    int inputs = INPUTS4;                    // feature columns: INPUTS4, or PASSED_BASE4 without passed pawns
    int hl = 0, stacks = 0;
    std::array<std::uint8_t, KEYS4> stack{}; // stack of each key
    // SCNQ
    WVec<std::int8_t> ft_w8;                 // [inputs][hl]
    WVec<std::int16_t> ft_b16;               // [hl]
    std::vector<std::int8_t> l1_dot;         // [stack][32][hl]
    WVec<std::int8_t> l1_sp;                 // [stack][hl / 4][32][4]: per 4-input chunk, its weights for all 32 outputs
    std::vector<float> l1_deq;               // [stack][32]: 127 x the output's L1 scale
    // SCNF
    WVec<std::int32_t> ft_wfx;               // [inputs][hl]: round(w x 2^22)
    WVec<std::int32_t> ft_bfx;               // [hl]
    WVec<float> l1_wf;                       // [stack][hl][32]: input-major
    // both
    std::vector<float> l1_b;                 // [stack][32]
    WVec<float> l2_wt;                       // [stack][64][32]: input-major (format 2: [stack][32][32])
    std::vector<float> l2_b;                 // [stack][32]
    WVec<float> l3_w;                        // [stack][128] (format 2: [stack][32])
    std::vector<float> l3_b;                 // [stack]
};
Net4 g4;

#if SC_NNUE_PROBES
bool g_trace4 = false;   // SCNNUE_TRACE: evaluate() prints its features, stack, L1 and output to stderr
#else
constexpr bool g_trace4 = false;
#endif

// ---- board ----------------------------------------------------------------------
// Absolute board in threat-index piece codes (sf = colour << 3 | (type + 1)): by[sf], occupancy, the man on
// each square, the kings. Built from a Board at a root or a refresh, then carried from ply to ply.
struct BB4 {
    std::uint64_t occ = 0;
    std::uint64_t by[16] = {};
    std::int8_t piece_on[64];
    int wk = 0, bk = 0;
    BB4() = default;
    explicit BB4(const Board& b) {
        for (auto& p : piece_on) p = -1;
        occ = b.occ().getBits();
        for (std::uint64_t o = occ; o; o &= o - 1) {
            const int sq = __builtin_ctzll(o);
            const int pi = static_cast<int>(b.at(Square(sq)).internal());   // 0..11: white pawn..king, black pawn..king
            const int sf = ((pi / 6) << 3) | ((pi % 6) + 1);
            by[sf] |= 1ull << sq;
            piece_on[sq] = static_cast<std::int8_t>(sf);
        }
        wk = b.kingSq(Color::WHITE).index();
        bk = b.kingSq(Color::BLACK).index();
    }
};

// The board after a normal move or a promotion (mt0 the type that leaves `from`, mt1 the type that lands on `to`;
// no castling or en passant).
inline void bb_apply4(const BB4& bb0, BB4& bb1, int from, int to, int mcolor, int mt0, int mt1, bool cap, int cpi) {
    bb1 = bb0;
    const int sf_moved = (mcolor << 3) | (mt0 + 1), sf_landed = (mcolor << 3) | (mt1 + 1);
    bb1.by[sf_moved] &= ~(1ull << from);
    if (cap) bb1.by[((cpi / 6) << 3) | ((cpi % 6) + 1)] &= ~(1ull << to);
    bb1.by[sf_landed] |= 1ull << to;
    bb1.piece_on[from] = -1;
    bb1.piece_on[to] = static_cast<std::int8_t>(sf_landed);
    bb1.occ = (bb0.occ & ~(1ull << from)) | (1ull << to);
    if (mt0 == 5) (mcolor == 0 ? bb1.wk : bb1.bk) = to;
}

// ---- feature indices ------------------------------------------------------------
// Material block of perspective p (0 white, 1 black).
inline int block4(const BB4& b, int p) {
    if (!(b.by[4] | b.by[5] | b.by[12] | b.by[13])) return 0;   // no rook or queen on the board
    return b.by[p == 0 ? 13 : 5] ? 2 : 1;                       // the opponent's queens
}
// HalfKA column of a man (colour, type 0..5, square) for perspective p, its king on kabs, in block `block`.
inline int halfka4(int p, int color, int t0, int sq, int kabs, int block) {
    const int kp = (p == 0) ? kabs : (kabs ^ 56);
    const int flip = (file_of(kp) > 3) ? 7 : 0;
    const int rsq = (p == 0) ? sq : (sq ^ 56);
    const int ps = ((color == p) ? 0 : 384) + 64 * t0 + rsq;
    return (block * KB4 + kKingBucket4[kp]) * 768 + (ps ^ flip);
}
// The square orientation of perspective p's threat, pawn-pair and passed-pawn features.
inline int orient4(const BB4& b, int p) { return p == 0 ? orient_tbl(b.wk) : (orient_tbl(b.bk) ^ 56); }
inline int passed_col4(int p, int color, int sq, int orient) {
    return PASSED_BASE4 + 48 * (color ^ p) + ((sq ^ orient) - 8);
}
// Pawn-pair column of the pawns (colour ca on sa, colour cb on sb) for perspective p.
inline int pp_col4(int orient, int p, int ca, int sa, int sb, int cb) {
    const int id_a = 48 * (ca ^ p) + ((sa ^ orient) - 8), id_b = 48 * (cb ^ p) + ((sb ^ orient) - 8);
    const int hi = std::max(id_a, id_b), lo = std::min(id_a, id_b);
    return THREAT_BASE4 + PP_INDEX_BASE + hi * (hi - 1) / 2 + lo;
}

// Every active feature of the position, add(perspective, column); `passed`: the net has PassedPawns features.
// kHalfKA false: all but the HalfKA features (the HalfKA cache supplies those).
template <bool kHalfKA = true, class Add>
void gather4(const BB4& b, bool passed, Add add) {
    const int blk[2] = {block4(b, 0), block4(b, 1)};
    if constexpr (kHalfKA) for (std::uint64_t o = b.occ; o; o &= o - 1) {   // HalfKA: every man, the kings too
        const int sq = __builtin_ctzll(o);
        const int sf = b.piece_on[sq], c = sf >> 3, t0 = (sf & 7) - 1;
        add(0, halfka4(0, c, t0, sq, b.wk, blk[0]));
        add(1, halfka4(1, c, t0, sq, b.bk, blk[1]));
    }
    const int wo = orient4(b, 0), bo = orient4(b, 1);
    // Threats: each man but a king against the men it attacks (pawns: knights and rooks; knights and queens:
    // all but kings; bishops and rooks: all but queens and kings).
    auto threat = [&](int a_sf, int a_sq, int t_sq, int attacked) {
        const std::uint32_t s = make_threat_index(a_sf, a_sq ^ wo, t_sq ^ wo, attacked);
        if (s < static_cast<std::uint32_t>(THREAT_DIMS)) add(0, THREAT_BASE4 + static_cast<int>(s));
        const std::uint32_t n = make_threat_index(a_sf ^ 8, a_sq ^ bo, t_sq ^ bo, attacked ^ 8);
        if (n < static_cast<std::uint32_t>(THREAT_DIMS)) add(1, THREAT_BASE4 + static_cast<int>(n));
    };
    const std::uint64_t N = b.by[2] | b.by[10], B = b.by[3] | b.by[11], R = b.by[4] | b.by[12],
                        Q = b.by[5] | b.by[13], P = b.by[SF_W_PAWN] | b.by[SF_B_PAWN];
    for (int sf : {1, 2, 3, 4, 5, 9, 10, 11, 12, 13}) {
        const int pt = sf & 7;
        for (std::uint64_t bb = b.by[sf]; bb; bb &= bb - 1) {
            const int sq = __builtin_ctzll(bb);
            std::uint64_t a = (pt == 1) ? (pawn_attacks(sf >> 3, sq) & (N | R))
                                        : (attacks_bb(pt, sq, b.occ) & ((pt == 2 || pt == 5) ? (P | N | B | R | Q) : (P | N | B | R)));
            for (; a; a &= a - 1) {
                const int t = __builtin_ctzll(a);
                threat(sf, sq, t, b.piece_on[t]);
            }
        }
    }
    // Pawn pairs: every two pawns in a three-file band, once.
    const std::uint64_t wp = b.by[SF_W_PAWN], bp = b.by[SF_B_PAWN];
    auto pair = [&](int ca, int sa, int sb, int cb) {
        add(0, pp_col4(wo, 0, ca, sa, sb, cb));
        add(1, pp_col4(bo, 1, ca, sa, sb, cb));
    };
    for (std::uint64_t bb = wp; bb;) {
        const int s = __builtin_ctzll(bb);
        bb &= bb - 1;   // the white pawns after s
        const std::uint64_t band = g_tab.pawn_pair[s];
        for (std::uint64_t x = band & bb; x; x &= x - 1) pair(0, s, __builtin_ctzll(x), 0);
        for (std::uint64_t x = band & bp; x; x &= x - 1) pair(0, s, __builtin_ctzll(x), 1);
    }
    for (std::uint64_t bb = bp; bb;) {
        const int s = __builtin_ctzll(bb);
        bb &= bb - 1;   // the black pawns after s
        for (std::uint64_t x = g_tab.pawn_pair[s] & bb; x; x &= x - 1) pair(1, s, __builtin_ctzll(x), 1);
    }
    // Passed pawns.
    if (!passed) return;
    const std::uint64_t pas[2] = {passed4(wp, bp, 0), passed4(bp, wp, 1)};
    for (int c = 0; c < 2; ++c)
        for (std::uint64_t x = pas[c]; x; x &= x - 1) {
            const int s = __builtin_ctzll(x);
            add(0, passed_col4(0, c, s, wo));
            add(1, passed_col4(1, c, s, bo));
        }
}

// Output-stack key of the position (side to move `us`): band = (men - 2) / 4, queens = none / side to move only /
// other side only / both, pawn layout = pawns on both halves (files a-d and e-h) / one half / none, officers =
// some side has two or more knights, bishops, rooks and queens. `swap`: the key of the position after a pass.
inline int key4(const Board& board, bool swap) {
    Color us = board.sideToMove();
    Color them = ~us;
    if (swap) std::swap(us, them);
    const int men = board.occ().count();
    const int band = std::min((men - 2) / 4, 7);
    const int queens = int(!board.pieces(PieceType::QUEEN, us).empty()) + 2 * int(!board.pieces(PieceType::QUEEN, them).empty());
    const std::uint64_t pawns = board.pieces(PieceType::PAWN).getBits();
    constexpr std::uint64_t kLow = 0x0F0F0F0F0F0F0F0Full;   // files a-d
    const bool lo = (pawns & kLow) != 0, hi = (pawns & ~kLow) != 0;
    const int layout = (lo && hi) ? 0 : ((lo || hi) ? 1 : 2);
    auto officers = [&](Color c) {
        return (board.pieces(PieceType::KNIGHT, c) | board.pieces(PieceType::BISHOP, c) | board.pieces(PieceType::ROOK, c)
                | board.pieces(PieceType::QUEEN, c)).count();
    };
    const int off = (officers(Color::WHITE) >= 2 || officers(Color::BLACK) >= 2) ? 1 : 0;
    return ((band * 4 + queens) * 3 + layout) * 2 + off;
}

// ---- column kernels -------------------------------------------------------------
// dst = src + the add columns - the sub columns, in one pass over the accumulator (int16 wraps, so any order of
// the sums gives the same result). hl is a multiple of 64.
inline void apply_src(std::int16_t* dst, const std::int16_t* src, const std::int8_t* const* add, int na,
                      const std::int8_t* const* sub, int ns, int hl) {
#if defined(__ARM_NEON)
#define SC4_COL64(V0, V1, V2, V3, V4, V5, V6, V7, P, OP)                                             \
    {                                                                                                \
        const int8x16_t p0 = vld1q_s8((P) + c),      p1 = vld1q_s8((P) + c + 16),                    \
                        p2 = vld1q_s8((P) + c + 32), p3 = vld1q_s8((P) + c + 48);                    \
        V0 = OP(V0, vmovl_s8(vget_low_s8(p0)));  V1 = OP(V1, vmovl_s8(vget_high_s8(p0)));           \
        V2 = OP(V2, vmovl_s8(vget_low_s8(p1)));  V3 = OP(V3, vmovl_s8(vget_high_s8(p1)));           \
        V4 = OP(V4, vmovl_s8(vget_low_s8(p2)));  V5 = OP(V5, vmovl_s8(vget_high_s8(p2)));           \
        V6 = OP(V6, vmovl_s8(vget_low_s8(p3)));  V7 = OP(V7, vmovl_s8(vget_high_s8(p3)));           \
    }
    int c = 0;
    for (; c + 128 <= hl; c += 128) {
        int16x8_t v0 = vld1q_s16(src + c),       v1 = vld1q_s16(src + c + 8),
                  v2 = vld1q_s16(src + c + 16),  v3 = vld1q_s16(src + c + 24),
                  v4 = vld1q_s16(src + c + 32),  v5 = vld1q_s16(src + c + 40),
                  v6 = vld1q_s16(src + c + 48),  v7 = vld1q_s16(src + c + 56),
                  v8 = vld1q_s16(src + c + 64),  v9 = vld1q_s16(src + c + 72),
                  v10 = vld1q_s16(src + c + 80), v11 = vld1q_s16(src + c + 88),
                  v12 = vld1q_s16(src + c + 96), v13 = vld1q_s16(src + c + 104),
                  v14 = vld1q_s16(src + c + 112), v15 = vld1q_s16(src + c + 120);
        for (int k = 0; k < na; ++k) {
            const std::int8_t* P = add[k];
            SC4_COL64(v0, v1, v2, v3, v4, v5, v6, v7, P, vaddq_s16)
            SC4_COL64(v8, v9, v10, v11, v12, v13, v14, v15, P + 64, vaddq_s16)
        }
        for (int k = 0; k < ns; ++k) {
            const std::int8_t* P = sub[k];
            SC4_COL64(v0, v1, v2, v3, v4, v5, v6, v7, P, vsubq_s16)
            SC4_COL64(v8, v9, v10, v11, v12, v13, v14, v15, P + 64, vsubq_s16)
        }
        vst1q_s16(dst + c,       v0);  vst1q_s16(dst + c + 8,   v1);  vst1q_s16(dst + c + 16,  v2);
        vst1q_s16(dst + c + 24,  v3);  vst1q_s16(dst + c + 32,  v4);  vst1q_s16(dst + c + 40,  v5);
        vst1q_s16(dst + c + 48,  v6);  vst1q_s16(dst + c + 56,  v7);  vst1q_s16(dst + c + 64,  v8);
        vst1q_s16(dst + c + 72,  v9);  vst1q_s16(dst + c + 80,  v10); vst1q_s16(dst + c + 88,  v11);
        vst1q_s16(dst + c + 96,  v12); vst1q_s16(dst + c + 104, v13); vst1q_s16(dst + c + 112, v14);
        vst1q_s16(dst + c + 120, v15);
    }
    for (; c < hl; c += 64) {
        int16x8_t v0 = vld1q_s16(src + c),      v1 = vld1q_s16(src + c + 8),
                  v2 = vld1q_s16(src + c + 16), v3 = vld1q_s16(src + c + 24),
                  v4 = vld1q_s16(src + c + 32), v5 = vld1q_s16(src + c + 40),
                  v6 = vld1q_s16(src + c + 48), v7 = vld1q_s16(src + c + 56);
        for (int k = 0; k < na; ++k) SC4_COL64(v0, v1, v2, v3, v4, v5, v6, v7, add[k], vaddq_s16)
        for (int k = 0; k < ns; ++k) SC4_COL64(v0, v1, v2, v3, v4, v5, v6, v7, sub[k], vsubq_s16)
        vst1q_s16(dst + c,      v0);  vst1q_s16(dst + c + 8,  v1);  vst1q_s16(dst + c + 16, v2);
        vst1q_s16(dst + c + 24, v3);  vst1q_s16(dst + c + 32, v4);  vst1q_s16(dst + c + 40, v5);
        vst1q_s16(dst + c + 48, v6);  vst1q_s16(dst + c + 56, v7);
    }
#undef SC4_COL64
#elif defined(__AVX2__)
    auto w16 = [](const std::int8_t* p) { return _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))); };
    auto ld = [](const std::int16_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); };
    auto st = [](std::int16_t* p, __m256i v) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v); };
    int c = 0;
    for (; c + 128 <= hl; c += 128) {
        __m256i v0 = ld(src + c),      v1 = ld(src + c + 16), v2 = ld(src + c + 32), v3 = ld(src + c + 48),
                v4 = ld(src + c + 64), v5 = ld(src + c + 80), v6 = ld(src + c + 96), v7 = ld(src + c + 112);
        for (int k = 0; k < na; ++k) {
            const std::int8_t* p = add[k] + c;
            v0 = _mm256_add_epi16(v0, w16(p));      v1 = _mm256_add_epi16(v1, w16(p + 16));
            v2 = _mm256_add_epi16(v2, w16(p + 32)); v3 = _mm256_add_epi16(v3, w16(p + 48));
            v4 = _mm256_add_epi16(v4, w16(p + 64)); v5 = _mm256_add_epi16(v5, w16(p + 80));
            v6 = _mm256_add_epi16(v6, w16(p + 96)); v7 = _mm256_add_epi16(v7, w16(p + 112));
        }
        for (int k = 0; k < ns; ++k) {
            const std::int8_t* p = sub[k] + c;
            v0 = _mm256_sub_epi16(v0, w16(p));      v1 = _mm256_sub_epi16(v1, w16(p + 16));
            v2 = _mm256_sub_epi16(v2, w16(p + 32)); v3 = _mm256_sub_epi16(v3, w16(p + 48));
            v4 = _mm256_sub_epi16(v4, w16(p + 64)); v5 = _mm256_sub_epi16(v5, w16(p + 80));
            v6 = _mm256_sub_epi16(v6, w16(p + 96)); v7 = _mm256_sub_epi16(v7, w16(p + 112));
        }
        st(dst + c, v0);      st(dst + c + 16, v1); st(dst + c + 32, v2); st(dst + c + 48, v3);
        st(dst + c + 64, v4); st(dst + c + 80, v5); st(dst + c + 96, v6); st(dst + c + 112, v7);
    }
    for (; c < hl; c += 64) {
        __m256i v0 = ld(src + c), v1 = ld(src + c + 16), v2 = ld(src + c + 32), v3 = ld(src + c + 48);
        for (int k = 0; k < na; ++k) {
            const std::int8_t* p = add[k] + c;
            v0 = _mm256_add_epi16(v0, w16(p));      v1 = _mm256_add_epi16(v1, w16(p + 16));
            v2 = _mm256_add_epi16(v2, w16(p + 32)); v3 = _mm256_add_epi16(v3, w16(p + 48));
        }
        for (int k = 0; k < ns; ++k) {
            const std::int8_t* p = sub[k] + c;
            v0 = _mm256_sub_epi16(v0, w16(p));      v1 = _mm256_sub_epi16(v1, w16(p + 16));
            v2 = _mm256_sub_epi16(v2, w16(p + 32)); v3 = _mm256_sub_epi16(v3, w16(p + 48));
        }
        st(dst + c, v0); st(dst + c + 16, v1); st(dst + c + 32, v2); st(dst + c + 48, v3);
    }
#else
    if (dst != src) std::memcpy(dst, src, static_cast<std::size_t>(hl) * sizeof(std::int16_t));
    for (int k = 0; k < na; ++k)
        for (int j = 0; j < hl; ++j) dst[j] = static_cast<std::int16_t>(dst[j] + add[k][j]);
    for (int k = 0; k < ns; ++k)
        for (int j = 0; j < hl; ++j) dst[j] = static_cast<std::int16_t>(dst[j] - sub[k][j]);
#endif
}

// The same for the int32 fixed-point accumulator of a float net.
inline void apply_src(std::int32_t* dst, const std::int32_t* src, const std::int32_t* const* add, int na,
                      const std::int32_t* const* sub, int ns, int hl) {
#if defined(__ARM_NEON)
    for (int c = 0; c < hl; c += 32) {
        int32x4_t v[8];
        for (int q = 0; q < 8; ++q) v[q] = vld1q_s32(src + c + 4 * q);
        for (int k = 0; k < na; ++k)
            for (int q = 0; q < 8; ++q) v[q] = vaddq_s32(v[q], vld1q_s32(add[k] + c + 4 * q));
        for (int k = 0; k < ns; ++k)
            for (int q = 0; q < 8; ++q) v[q] = vsubq_s32(v[q], vld1q_s32(sub[k] + c + 4 * q));
        for (int q = 0; q < 8; ++q) vst1q_s32(dst + c + 4 * q, v[q]);
    }
#elif defined(__AVX2__)
    auto ld = [](const std::int32_t* q) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q)); };
    for (int c = 0; c < hl; c += 64) {
        __m256i v[8];
        for (int q = 0; q < 8; ++q) v[q] = ld(src + c + 8 * q);
        for (int k = 0; k < na; ++k)
            for (int q = 0; q < 8; ++q) v[q] = _mm256_add_epi32(v[q], ld(add[k] + c + 8 * q));
        for (int k = 0; k < ns; ++k)
            for (int q = 0; q < 8; ++q) v[q] = _mm256_sub_epi32(v[q], ld(sub[k] + c + 8 * q));
        for (int q = 0; q < 8; ++q) _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + c + 8 * q), v[q]);
    }
#else
    if (dst != src) std::memcpy(dst, src, static_cast<std::size_t>(hl) * sizeof(std::int32_t));
    for (int k = 0; k < na; ++k)
        for (int j = 0; j < hl; ++j) dst[j] = static_cast<std::int32_t>(static_cast<std::uint32_t>(dst[j]) + static_cast<std::uint32_t>(add[k][j]));
    for (int k = 0; k < ns; ++k)
        for (int j = 0; j < hl; ++j) dst[j] = static_cast<std::int32_t>(static_cast<std::uint32_t>(dst[j]) - static_cast<std::uint32_t>(sub[k][j]));
#endif
}

// ---- accumulators -----------------------------------------------------------------
constexpr int ACC_STACK4 = MAX_PLY + 8;
static_assert(ACC_STACK4 > MAX_PLY + 1, "the accumulator stack must cover every search ply");
struct Acc4 {
    alignas(64) std::int16_t v[2][MAX_HL];   // [0] white perspective, [1] black
};
struct AccFx4 {
    alignas(64) std::int32_t v[2][MAX_HL];
};
constexpr int kMaxCols = 1024;   // columns of one perspective in one update (a refresh: ~120; a move: ~250 at most)

// A ply's accumulators are computed when something reads them (an evaluation), not when its move is made: about
// 40% of the plies the search makes are never evaluated and make no move of their own that is evaluated (a TT
// cutoff, an eval-cache hit, a draw). acc_make records the move here and the new board; acc_ensure4 brings the
// stack up to date from the deepest computed ply. The sums wrap (int16 / int32), so the order the columns are
// applied in never changes a value: the accumulators are the eager ones exactly.
struct Pend4 {
    // kMirror: a king move across the d/e-file line; its own side refreshes (its mirror changes), the other
    // side updates as for any move.
    enum Kind : std::uint8_t { kMove, kRefresh, kNull, kMirror } kind = kMove;
    std::int8_t from = 0, to = 0, mcolor = 0, mt0 = 0, mt1 = 0, cpi = 0;   // mt1: the type that lands
    bool cap = false;
    bool start = false;   // a refresh here costs little more than the update (a refresh, mirror or promotion ply)
};

}  // namespace

// Per-search-thread incremental state.
struct Context {
    std::vector<Acc4> stack;      // SCNQ accumulators, one per ply
    std::vector<AccFx4> stack_fx; // SCNF accumulators
    std::vector<BB4> bb;          // the board at each ply
    std::vector<Pend4> pend;      // how each ply's accumulators follow from the ply before (lazy: see acc_ensure4)
    std::vector<std::uint8_t> done;   // 1: stack[ply] / stack_fx[ply] holds that ply's accumulators
    int ply = -1;                 // -1: no incremental state, evaluate() refreshes from the board
    const void* addp[2][kMaxCols];
    const void* subp[2][kMaxCols];
    Acc4 fb;                      // evaluate()'s refresh when there is no incremental state
    AccFx4 fbfx;
    // HalfKA cache: per perspective, mirror side, king bucket and block, the sum of the HalfKA columns of the men
    // in hby (no bias). A key change or a refresh brings the key's entry to the board by the men that differ.
    std::vector<std::int16_t> hq;                     // SCNQ sums, kHKeys4 x hl
    std::vector<std::int32_t> hf;                     // SCNF sums
    std::vector<std::array<std::uint64_t, 16>> hby;   // the men each entry holds, as BB4::by
    const void* hnet = nullptr;                       // the weights the entries were summed from
};

namespace {

constexpr int kHKeys4 = 2 * 2 * KB4 * 3;   // perspective x mirror side x king bucket x block
// Men on the board from which a key change or a refresh takes the HalfKA sum from the cache; with fewer, summing
// the men's columns directly is faster (measured: the cache gains ~3% nps from 21 men up, loses ~4% at 18 and
// fewer). Either way the sums are the same.
constexpr int kHCacheMen4 = 20;

template <class VT> std::vector<VT>& hcache4(Context& cx);
template <> std::vector<std::int16_t>& hcache4(Context& cx) { return cx.hq; }
template <> std::vector<std::int32_t>& hcache4(Context& cx) { return cx.hf; }

// The HalfKA sum of perspective p for the men on b, its king on kabs, in block blk (the entry of that key,
// updated to b).
template <class VT, class WT>
const VT* hsum4(Context& cx, int p, const BB4& b, int kabs, int blk, const WT* l0, int hl) {
    std::vector<VT>& H = hcache4<VT>(cx);
    if (cx.hnet != static_cast<const void*>(l0) || H.size() != static_cast<std::size_t>(kHKeys4) * hl) {
        H.assign(static_cast<std::size_t>(kHKeys4) * hl, 0);   // an empty entry: no men, sum 0
        cx.hby.assign(kHKeys4, {});
        cx.hnet = l0;
    }
    const int kp = (p == 0) ? kabs : (kabs ^ 56);
    const int key = ((p * 2 + (file_of(kp) > 3 ? 1 : 0)) * KB4 + kKingBucket4[kp]) * 3 + blk;
    VT* h = H.data() + static_cast<std::size_t>(key) * hl;
    std::array<std::uint64_t, 16>& st = cx.hby[key];
    const WT* add[32];
    const WT* sub[32];
    int na = 0, ns = 0;
    for (int sf = 1; sf < 15; ++sf) {
        const std::uint64_t now = b.by[sf], was = st[sf];
        if (now == was) continue;
        const int c = sf >> 3, t0 = (sf & 7) - 1;
        for (std::uint64_t o = was & ~now; o; o &= o - 1)
            sub[ns++] = l0 + static_cast<std::size_t>(halfka4(p, c, t0, __builtin_ctzll(o), kabs, blk)) * hl;
        for (std::uint64_t o = now & ~was; o; o &= o - 1)
            add[na++] = l0 + static_cast<std::size_t>(halfka4(p, c, t0, __builtin_ctzll(o), kabs, blk)) * hl;
        st[sf] = now;
    }
    if (na | ns) apply_src(h, h, add, na, sub, ns, hl);
    return h;
}

// d += a - s, wrapping (the accumulators' arithmetic).
template <class VT>
inline void add_sub4(VT* d, const VT* a, const VT* s, int hl) {
    for (int i = 0; i < hl; ++i)
        d[i] = static_cast<VT>(static_cast<std::uint32_t>(d[i]) + static_cast<std::uint32_t>(a[i])
                               - static_cast<std::uint32_t>(s[i]));
}
template <class VT>
inline void add4(VT* d, const VT* a, int hl) {
    for (int i = 0; i < hl; ++i)
        d[i] = static_cast<VT>(static_cast<std::uint32_t>(d[i]) + static_cast<std::uint32_t>(a[i]));
}

// The accumulators of the perspectives in pmask, from the bias, the HalfKA cache and the other features of b.
template <class AccT, class WT, class BT>
void refresh4_c(Context& cx, AccT& a, const BB4& b, unsigned pmask, const WT* l0, const BT* bias) {
    using VT = std::remove_cvref_t<decltype(a.v[0][0])>;
    const int hl = g4.hl;
    const WT** c[2] = {reinterpret_cast<const WT**>(cx.addp[0]), reinterpret_cast<const WT**>(cx.addp[1])};
    int n[2] = {0, 0};
    auto col = [&](int q, int f) {
        if ((pmask >> q) & 1) c[q][n[q]++] = l0 + static_cast<std::size_t>(f) * hl;
    };
    const bool cached = __builtin_popcountll(b.occ) >= kHCacheMen4;
    if (cached) gather4<false>(b, g4.passed, col); else gather4<true>(b, g4.passed, col);
    for (int p = 0; p < 2; ++p) {
        if (!((pmask >> p) & 1)) continue;
        apply_src(a.v[p], bias, c[p], n[p], nullptr, 0, hl);
        if (cached) add4<VT>(a.v[p], hsum4<VT>(cx, p, b, p == 0 ? b.wk : b.bk, block4(b, p), l0, hl), hl);
    }
}

// The accumulators of the position on b, from the bias.
template <class AccT, class WT, class BT>
void refresh4(Context& cx, AccT& a, const BB4& b, const WT* l0, const BT* bias) {
    const int hl = g4.hl;
    const WT** c0 = reinterpret_cast<const WT**>(cx.addp[0]);
    const WT** c1 = reinterpret_cast<const WT**>(cx.addp[1]);
    int n0 = 0, n1 = 0;
    gather4(b, g4.passed, [&](int p, int f) {
        const WT* col = l0 + static_cast<std::size_t>(f) * hl;
        if (p == 0) c0[n0++] = col; else c1[n1++] = col;
    });
    apply_src(a.v[0], bias, c0, n0, nullptr, 0, hl);
    apply_src(a.v[1], bias, c1, n1, nullptr, 0, hl);
}
void refresh_q4(Context& cx, Acc4& a, const BB4& b) { refresh4(cx, a, b, g4.ft_w8.data(), g4.ft_b16.data()); }
void refresh_fx4(Context& cx, AccFx4& a, const BB4& b) { refresh4(cx, a, b, g4.ft_wfx.data(), g4.ft_bfx.data()); }

#if defined(__ARM_NEON) || !(defined(__x86_64__) || defined(_M_X64))
constexpr bool kPrefetchCols4 = true;    // every line of a column as soon as it is known (v3's P1)
#else
constexpr bool kPrefetchCols4 = false;   // x86: none (v3's i7-9700 measurement)
#endif

// The columns a normal move changes, per perspective, every HalfKA column under the keys of bb0 (the same
// mirror as bb1; a key change is applied after, see acc_apply4): the moved and the captured man, the threats
// and pawn pairs the move changes (the incremental form of gather4), and the passed pawns.
template <class WT>
void delta4(const BB4& bb0, const BB4& bb1, int from, int to, int mcolor, int mt0, int mt1, bool cap, int cpi, const WT* l0,
            int hl, const WT** (&addp)[2], const WT** (&subp)[2], int (&na)[2], int (&ns)[2], unsigned pmask = 3) {
    auto push = [&](int p, int col, bool add) {
        if (!((pmask >> p) & 1)) return;   // a perspective that refreshes instead
        const WT* c = l0 + static_cast<std::size_t>(col) * hl;
        if constexpr (kPrefetchCols4) {
            const char* q = reinterpret_cast<const char*>(c);
            for (std::size_t off = 0; off < static_cast<std::size_t>(hl) * sizeof(WT); off += kCacheLine)
                __builtin_prefetch(q + off, 0, 3);
        }
        if (add) addp[p][na[p]++] = c; else subp[p][ns[p]++] = c;
    };
    const int sf_moved = (mcolor << 3) | (mt0 + 1), sf_landed = (mcolor << 3) | (mt1 + 1);
    // HalfKA: the moved man (a promotion lands as its new type) and the captured one.
    const int kabs[2] = {bb0.wk, bb0.bk};
    for (int p = 0; p < 2; ++p) {
        const int blk = block4(bb0, p);
        push(p, halfka4(p, mcolor, mt1, to, kabs[p], blk), true);
        push(p, halfka4(p, mcolor, mt0, from, kabs[p], blk), false);
        if (cap) push(p, halfka4(p, cpi / 6, cpi % 6, to, kabs[p], blk), false);
    }
    const int wo = orient4(bb0, 0), bo = orient4(bb0, 1);
    const std::uint64_t excl = (1ull << from) | (1ull << to);
    auto emit_threat = [&](int a_sf, int a_sq, int t_sq, int attacked, bool add) {
        const std::uint32_t s = make_threat_index(a_sf, a_sq ^ wo, t_sq ^ wo, attacked);
        if (s < static_cast<std::uint32_t>(THREAT_DIMS)) push(0, THREAT_BASE4 + static_cast<int>(s), add);
        const std::uint32_t n = make_threat_index(a_sf ^ 8, a_sq ^ bo, t_sq ^ bo, attacked ^ 8);
        if (n < static_cast<std::uint32_t>(THREAT_DIMS)) push(1, THREAT_BASE4 + static_cast<int>(n), add);
    };
    // Every threat of the man `sf` on `sq` on board b.
    auto emit_full = [&](const BB4& b, int sq, int sf, bool add) {
        const int pt = sf & 7;
        if (pt == 6 || pt == 0) return;
        const std::uint64_t N = b.by[2] | b.by[10], Bs = b.by[3] | b.by[11], R = b.by[4] | b.by[12],
                            Q = b.by[5] | b.by[13], P = b.by[SF_W_PAWN] | b.by[SF_B_PAWN];
        std::uint64_t a = (pt == 1) ? (pawn_attacks(sf >> 3, sq) & (N | R))
                                    : (attacks_bb(pt, sq, b.occ) & ((pt == 2 || pt == 5) ? (P | N | Bs | R | Q) : (P | N | Bs | R)));
        for (; a; a &= a - 1) {
            const int t = __builtin_ctzll(a);
            emit_threat(sf, sq, t, b.piece_on[t], add);
        }
    };
    // A knight's or pawn's threat on one square of board b.
    auto emit_ns = [&](int a_sq, int a_sf, int tgt, const BB4& b, bool add) {
        const int pt = a_sf & 7;
        const std::uint64_t atk = (pt == 1) ? pawn_attacks(a_sf >> 3, a_sq) : knight_attacks(a_sq);
        if (!(atk & (1ull << tgt))) return;
        const int attacked = b.piece_on[tgt];
        if (attacked < 0) return;
        emit_threat(a_sf, a_sq, tgt, attacked, add);
    };
    // 1) the mover's threats; 2) the captured man's
    emit_full(bb0, from, sf_moved, false);
    emit_full(bb1, to, sf_landed, true);
    if (cap) emit_full(bb0, to, ((cpi / 6) << 3) | ((cpi % 6) + 1), false);
    // 3) threats of other men on from / to: knights and pawns (independent of occupancy) and the sliders that
    //    see from or to on either board, each by the exact change of its attack set
    const std::uint64_t Nb = bb0.by[2] | bb0.by[10];
    const std::uint64_t Wp = bb0.by[SF_W_PAWN], Bp = bb0.by[SF_B_PAWN];
    std::uint64_t nsatt = (knight_attacks(from) | knight_attacks(to)) & Nb;
    nsatt |= Wp & (pawn_attacks(1, from) | pawn_attacks(1, to));
    nsatt |= Bp & (pawn_attacks(0, from) | pawn_attacks(0, to));
    nsatt &= ~excl;
    const std::uint64_t BQ = bb0.by[3] | bb0.by[11] | bb0.by[5] | bb0.by[13];
    const std::uint64_t RQ = bb0.by[4] | bb0.by[12] | bb0.by[5] | bb0.by[13];
    std::uint64_t sliders =
        (((attacks_bb(3, from, bb0.occ) | attacks_bb(3, from, bb1.occ) | attacks_bb(3, to, bb0.occ) | attacks_bb(3, to, bb1.occ)) & BQ)
         | ((attacks_bb(4, from, bb0.occ) | attacks_bb(4, from, bb1.occ) | attacks_bb(4, to, bb0.occ) | attacks_bb(4, to, bb1.occ)) & RQ))
        & ~excl;
    for (; sliders; sliders &= sliders - 1) {
        const int s = __builtin_ctzll(sliders);
        const int sf = bb0.piece_on[s];
        const int pt = sf & 7;
        const std::uint64_t a0 = attacks_bb(pt, s, bb0.occ), a1 = attacks_bb(pt, s, bb1.occ);
        for (std::uint64_t rel = (a0 ^ a1) | ((a0 & a1) & excl); rel; rel &= rel - 1) {
            const int q = __builtin_ctzll(rel);
            if ((a0 >> q) & 1) { const int p0 = bb0.piece_on[q]; if (p0 >= 0) emit_threat(sf, s, q, p0, false); }
            if ((a1 >> q) & 1) { const int p1 = bb1.piece_on[q]; if (p1 >= 0) emit_threat(sf, s, q, p1, true); }
        }
    }
    for (; nsatt; nsatt &= nsatt - 1) {
        const int s = __builtin_ctzll(nsatt);
        const int sf = bb0.piece_on[s];
        emit_ns(s, sf, from, bb0, false);
        emit_ns(s, sf, to, bb0, false);
        emit_ns(s, sf, to, bb1, true);
    }
    // 4) pawn pairs: the moved pawn's pairs move, the captured pawn's go (the pair of the two counted once)
    auto emit_pp = [&](const BB4& b, int sq, int color, bool add, int exclude_sq) {
        const std::uint64_t bp = b.by[SF_B_PAWN];
        for (std::uint64_t band = g_tab.pawn_pair[sq] & (b.by[SF_W_PAWN] | bp); band; band &= band - 1) {
            const int t = __builtin_ctzll(band);
            if (t == exclude_sq) continue;
            const int cB = static_cast<int>((bp >> t) & 1);
            push(0, pp_col4(wo, 0, color, sq, t, cB), add);
            push(1, pp_col4(bo, 1, color, sq, t, cB), add);
        }
    };
    const bool pawn_moved = (mt0 == 0), pawn_taken = cap && (cpi % 6) == 0;
    if (pawn_moved) {
        emit_pp(bb0, from, mcolor, false, -1);
        if (mt1 == 0) emit_pp(bb1, to, mcolor, true, -1);   // a promoted pawn has no pairs
    }
    if (pawn_taken) emit_pp(bb0, to, cpi / 6, false, pawn_moved ? from : -1);
    // 5) passed pawns: only pawns decide them
    if (g4.passed && (pawn_moved || pawn_taken)) {
        const std::uint64_t w0 = bb0.by[SF_W_PAWN], b0 = bb0.by[SF_B_PAWN], w1 = bb1.by[SF_W_PAWN], b1 = bb1.by[SF_B_PAWN];
        const std::uint64_t old_p[2] = {passed4(w0, b0, 0), passed4(b0, w0, 1)};
        const std::uint64_t new_p[2] = {passed4(w1, b1, 0), passed4(b1, w1, 1)};
        for (int c = 0; c < 2; ++c) {
            for (std::uint64_t x = old_p[c] & ~new_p[c]; x; x &= x - 1) {
                const int s = __builtin_ctzll(x);
                push(0, passed_col4(0, c, s, wo), false);
                push(1, passed_col4(1, c, s, bo), false);
            }
            for (std::uint64_t x = new_p[c] & ~old_p[c]; x; x &= x - 1) {
                const int s = __builtin_ctzll(x);
                push(0, passed_col4(0, c, s, wo), true);
                push(1, passed_col4(1, c, s, bo), true);
            }
        }
    }
}

// Push one ply (the move m from `before`): the board after it and how its accumulators follow; acc_ensure4
// computes them.
void acc_make_lazy4(Context& cx, const Board& before, Move m) {
    if (cx.ply < 0 || cx.ply + 1 >= ACC_STACK4) { cx.ply = -1; return; }
    const BB4& bb0 = cx.bb[cx.ply];
    BB4& bb1 = cx.bb[cx.ply + 1];
    Pend4& pd = cx.pend[cx.ply + 1];
    const int from = m.from().index(), to = m.to().index();
    const int moved_pi = static_cast<int>(before.at(m.from()).internal());
    const int mcolor = moved_pi / 6, mt0 = moved_pi % 6;
    const bool promo = (m.typeOf() == Move::PROMOTION);
    const bool refresh = (m.typeOf() != Move::NORMAL) && !promo;   // castling, en passant
    bool mirror = false;
    if (!refresh && mt0 == 5) {                     // a king crossing between the d- and e-files
        const int kf = (mcolor == 0) ? from : (from ^ 56), kt = (mcolor == 0) ? to : (to ^ 56);
        mirror = (file_of(kf) > 3) != (file_of(kt) > 3);
    }
    cx.done[cx.ply + 1] = 0;
    if (refresh) {
        // Make the move on the caller's board for the new board state, then take it back (as v3's G8).
        Board& b = const_cast<Board&>(before);
        b.makeMove(m);
        bb1 = BB4(b);
        b.unmakeMove(m);
        pd.kind = Pend4::kRefresh;
        pd.start = true;
        cx.ply++;
        return;
    }
    const chess::Piece capp = before.at(m.to());
    const bool cap = (capp != chess::Piece::NONE);
    const int cpi = cap ? static_cast<int>(capp.internal()) : 0;
    const int mt1 = promo ? static_cast<int>(m.promotionType()) : mt0;
    bb_apply4(bb0, bb1, from, to, mcolor, mt0, mt1, cap, cpi);
    pd.kind = mirror ? Pend4::kMirror : Pend4::kMove;
    pd.start = mirror || promo;
    pd.from = static_cast<std::int8_t>(from); pd.to = static_cast<std::int8_t>(to);
    pd.mcolor = static_cast<std::int8_t>(mcolor); pd.mt0 = static_cast<std::int8_t>(mt0);
    pd.mt1 = static_cast<std::int8_t>(mt1);
    pd.cpi = static_cast<std::int8_t>(cpi); pd.cap = cap;
    cx.ply++;
}

// The accumulators of ply k from those of ply k - 1 (computed), by its recorded move.
// full: refresh both perspectives from the board (the ply before is not computed).
template <class AccT, class WT, class BT>
void acc_apply4(Context& cx, int k, std::vector<AccT>& stk, const WT* l0, const BT* bias, bool full = false) {
    const Pend4& pd = cx.pend[k];
    AccT& nxt = stk[k];
    const BB4& bb1 = cx.bb[k];
    if (full || pd.kind == Pend4::kRefresh) { refresh4_c(cx, nxt, bb1, 3u, l0, bias); return; }
    const int hl = g4.hl;
    const AccT& cur = stk[k - 1];
    if (pd.kind == Pend4::kNull) {
        for (int p = 0; p < 2; ++p) std::memcpy(nxt.v[p], cur.v[p], static_cast<std::size_t>(hl) * sizeof(cur.v[p][0]));
        return;
    }
    const BB4& bb0 = cx.bb[k - 1];
    const WT** addp[2] = {reinterpret_cast<const WT**>(cx.addp[0]), reinterpret_cast<const WT**>(cx.addp[1])};
    const WT** subp[2] = {reinterpret_cast<const WT**>(cx.subp[0]), reinterpret_cast<const WT**>(cx.subp[1])};
    int na[2] = {0, 0}, ns[2] = {0, 0};
    const int own = (pd.kind == Pend4::kMirror) ? pd.mcolor : -1;   // the perspective that refreshes, if any
    const unsigned pmask = (own < 0) ? 3u : (1u << (1 - own));
    delta4(bb0, bb1, pd.from, pd.to, pd.mcolor, pd.mt0, pd.mt1, pd.cap, pd.cpi, l0, hl, addp, subp, na, ns, pmask);
    if (own >= 0) refresh4_c(cx, nxt, bb1, 1u << own, l0, bias);
    using VT = std::remove_cvref_t<decltype(nxt.v[0][0])>;
    const bool cached = __builtin_popcountll(bb1.occ) >= kHCacheMen4;
    for (int p = 0; p < 2; ++p) {
        if (p == own) continue;
        // A perspective whose HalfKA key (king bucket, block) changed: every man from the old key's column to the
        // new, or (cached) the old key's HalfKA sum out and the new one in after the update.
        const int k0 = (p == 0) ? bb0.wk : bb0.bk, k1 = (p == 0) ? bb1.wk : bb1.bk;
        const int b0 = block4(bb0, p), b1 = block4(bb1, p);
        const bool kch = !(b0 == b1 && kKingBucket4[p == 0 ? k0 : (k0 ^ 56)] == kKingBucket4[p == 0 ? k1 : (k1 ^ 56)]);
        if (kch && !cached) {
            for (std::uint64_t o = bb1.occ; o; o &= o - 1) {
                const int sq = __builtin_ctzll(o);
                const int sf = bb1.piece_on[sq], c = sf >> 3, t0 = (sf & 7) - 1;
                subp[p][ns[p]++] = l0 + static_cast<std::size_t>(halfka4(p, c, t0, sq, k0, b0)) * hl;
                addp[p][na[p]++] = l0 + static_cast<std::size_t>(halfka4(p, c, t0, sq, k1, b1)) * hl;
            }
        }
        apply_src(nxt.v[p], cur.v[p], addp[p], na[p], subp[p], ns[p], hl);
        if (kch && cached) {
            const VT* hn = hsum4<VT>(cx, p, bb1, k1, b1, l0, hl);
            const VT* ho = hsum4<VT>(cx, p, bb1, k0, b0, l0, hl);
            add_sub4<VT>(nxt.v[p], hn, ho, hl);
        }
    }
}

// Bring stack[cx.ply] up to date: from the deepest computed ply, or from the deepest start ply after it (refreshed
// in full unless the ply before it is computed).
template <class AccT, class WT, class BT>
void acc_ensure4(Context& cx, std::vector<AccT>& stk, const WT* l0, const BT* bias) {
    int j = cx.ply;
    while (!cx.done[j] && !cx.pend[j].start) --j;   // ply 0 is always computed
    if (!cx.done[j]) { acc_apply4(cx, j, stk, l0, bias, !cx.done[j - 1]); cx.done[j] = 1; }
    for (int k = j + 1; k <= cx.ply; ++k) { acc_apply4(cx, k, stk, l0, bias); cx.done[k] = 1; }
}
void acc_ensure_q4(Context& cx) { if (!cx.done[cx.ply]) acc_ensure4(cx, cx.stack, g4.ft_w8.data(), g4.ft_b16.data()); }
void acc_ensure_fx4(Context& cx) { if (!cx.done[cx.ply]) acc_ensure4(cx, cx.stack_fx, g4.ft_wfx.data(), g4.ft_bfx.data()); }

// ---- inference ----------------------------------------------------------------------
// [CReLU(a) | Sq(a)] of 32 values, or with SQ false [CReLU(a) | SCReLU(a)].
template <bool SQ>
inline void act4(const float* a, float* d) {
    for (int i = 0; i < 32; ++i) {
        const float c = std::clamp(a[i], 0.0f, 1.0f);
        d[i] = c;
        d[32 + i] = SQ ? std::min(a[i] * a[i], 1.0f) : c * c;
    }
}

// The float body of formats 1, 3 and 4: L2, L3 and the skip, from a1. Every sum is a chain of fused multiply-adds in a fixed order
// (L2: per output, ascending input; L3: eight chains over the inputs i = j (mod 8), then a fixed tree), the same
// in the NEON, AVX2 and scalar forms.
template <bool SQ>
inline float body4(int s, const float* a1) {
    static_assert(L1N == 32 && L2N == 32);
    alignas(32) float d[128];   // [d1 | d2]
    act4<SQ>(a1, d);
    // The nonzero inputs of L2, ascending, listed without branches; a zero input adds 0 (at most a zero's sign
    // changes, which the activation erases).
    int nzi[64], nn = 0;
    for (int i = 0; i < 64; ++i) {
        nzi[nn] = i;
        nn += (d[i] != 0.0f);
    }
    alignas(32) float a2[L2N];
    const float* w2 = g4.l2_wt.data() + static_cast<std::size_t>(s) * 64 * L2N;   // [i][o]
    const float* b2 = g4.l2_b.data() + static_cast<std::size_t>(s) * L2N;
#if defined(__ARM_NEON)
    {
        float32x4_t acc[8];
        for (int q = 0; q < 8; ++q) acc[q] = vld1q_f32(b2 + 4 * q);
        for (int k = 0; k < nn; ++k) {
            const float x = d[nzi[k]];
            const float* w = w2 + nzi[k] * L2N;
            for (int q = 0; q < 8; ++q) acc[q] = vfmaq_n_f32(acc[q], vld1q_f32(w + 4 * q), x);
        }
        for (int q = 0; q < 8; ++q) vst1q_f32(a2 + 4 * q, acc[q]);
    }
#elif defined(__AVX2__)
    {
        __m256 acc[4];
        for (int q = 0; q < 4; ++q) acc[q] = _mm256_loadu_ps(b2 + 8 * q);
        for (int k = 0; k < nn; ++k) {
            const __m256 xv = _mm256_set1_ps(d[nzi[k]]);
            const float* w = w2 + nzi[k] * L2N;
            for (int q = 0; q < 4; ++q) acc[q] = _mm256_fmadd_ps(_mm256_loadu_ps(w + 8 * q), xv, acc[q]);
        }
        for (int q = 0; q < 4; ++q) _mm256_store_ps(a2 + 8 * q, acc[q]);
    }
#else
    for (int o = 0; o < L2N; ++o) a2[o] = b2[o];
    for (int k = 0; k < nn; ++k) {
        const float x = d[nzi[k]];
        const float* w = w2 + nzi[k] * L2N;
        for (int o = 0; o < L2N; ++o) a2[o] = std::fma(w[o], x, a2[o]);
    }
#endif
    act4<SQ>(a2, d + 64);
    const float* w3 = g4.l3_w.data() + static_cast<std::size_t>(s) * 128;
    alignas(32) float t[8];
#if defined(__ARM_NEON)
    {
        float32x4_t lo = vdupq_n_f32(0.0f), hi = lo;
        for (int i = 0; i < 128; i += 8) {
            lo = vfmaq_f32(lo, vld1q_f32(w3 + i), vld1q_f32(d + i));
            hi = vfmaq_f32(hi, vld1q_f32(w3 + i + 4), vld1q_f32(d + i + 4));
        }
        vst1q_f32(t, lo);
        vst1q_f32(t + 4, hi);
    }
#elif defined(__AVX2__)
    {
        __m256 acc = _mm256_setzero_ps();
        for (int i = 0; i < 128; i += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + i), _mm256_load_ps(d + i), acc);
        _mm256_store_ps(t, acc);
    }
#else
    for (int j = 0; j < 8; ++j) {
        float acc = 0.0f;
        for (int i = j; i < 128; i += 8) acc = std::fma(w3[i], d[i], acc);
        t[j] = acc;
    }
#endif
    const float l3 = ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
    return (g4.l3_b[s] + l3) + (a1[30] - a1[31]);
}

// The float body of format 2 (the v3 layer stack), from a1: h1 = SCReLU(a1); a2 = L2(h1) as per-output chains of
// fused multiply-adds over ascending inputs from the bias; h2 = SCReLU(a2); L3 as eight chains over the inputs
// i = j (mod 8) and body4's tree. Every operation is a std::fma or an exact clamp/product, so any vector form the
// compiler picks gives the same value.
// SCReLU of n (a multiple of 4) finite floats: clamp to [0, 1], square. NEON max/min give the clamp's value (a -0
// clamps to +0 instead of -0; its square is +0 either way).
inline void screlu4(const float* a, float* h, int n) {
#if defined(__ARM_NEON)
    const float32x4_t z = vdupq_n_f32(0.0f), o = vdupq_n_f32(1.0f);
    for (int i = 0; i < n; i += 4) {
        const float32x4_t c = vminq_f32(vmaxq_f32(vld1q_f32(a + i), z), o);
        vst1q_f32(h + i, vmulq_f32(c, c));
    }
#else
    for (int i = 0; i < n; ++i) {
        const float c = std::clamp(a[i], 0.0f, 1.0f);
        h[i] = c * c;
    }
#endif
}

// x86 B3L2: body3's L2 as four ymm accumulators (the 32 outputs) held in registers over the nonzero inputs,
// ascending: per output the same fma chain from the bias. Without it clang keeps the outputs in xmm registers in
// L3's stride-8 order, shuffles every weight row into that order, and spills four accumulators.
#ifndef SC_X86_B3L2
#if defined(__x86_64__) || defined(_M_X64)
#define SC_X86_B3L2 1
#else
#define SC_X86_B3L2 0
#endif
#endif
// x86 B3L3: body3's L3 as one ymm fma chain (lane j holds the scalar form's chain j), then the same tree.
#ifndef SC_X86_B3L3
#if defined(__x86_64__) || defined(_M_X64)
#define SC_X86_B3L3 1
#else
#define SC_X86_B3L3 0
#endif
#endif

inline float body3(int s, const float* a1) {
    alignas(32) float h1[L1N];
    screlu4(a1, h1, L1N);
    alignas(32) float a2[L2N];
    const float* w2 = g4.l2_wt.data() + static_cast<std::size_t>(s) * L1N * L2N;   // [i][o]
    const float* b2 = g4.l2_b.data() + static_cast<std::size_t>(s) * L2N;
#if defined(__AVX2__) && SC_X86_B3L2
    static_assert(L1N == 32 && L2N == 32, "B3L2 holds 32 outputs in four ymm and the nonzero inputs in a 32-bit mask");
    {
        __m256 acc0 = _mm256_loadu_ps(b2), acc1 = _mm256_loadu_ps(b2 + 8);
        __m256 acc2 = _mm256_loadu_ps(b2 + 16), acc3 = _mm256_loadu_ps(b2 + 24);
        const __m256 z = _mm256_setzero_ps();
        std::uint32_t m = 0;   // bit i: h1[i] != 0 (the C != : unordered counts as not equal)
        for (int q = 0; q < 4; ++q)
            m |= static_cast<std::uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(h1 + 8 * q), z, _CMP_NEQ_UQ)))
                 << (8 * q);
        for (; m; m &= m - 1) {
            const int i = __builtin_ctz(m);
            const __m256 xv = _mm256_broadcast_ss(h1 + i);
            const float* w = w2 + i * L2N;
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w), xv, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + 8), xv, acc1);
            acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(w + 16), xv, acc2);
            acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(w + 24), xv, acc3);
        }
        _mm256_store_ps(a2, acc0);
        _mm256_store_ps(a2 + 8, acc1);
        _mm256_store_ps(a2 + 16, acc2);
        _mm256_store_ps(a2 + 24, acc3);
    }
#else
    for (int o = 0; o < L2N; ++o) a2[o] = b2[o];
    // The nonzero inputs, ascending, listed without branches; a zero input adds 0 (at most a zero's sign changes,
    // which the clamp below erases).
    int nzi[L1N], nn = 0;
    for (int i = 0; i < L1N; ++i) {
        nzi[nn] = i;
        nn += (h1[i] != 0.0f);
    }
    for (int k = 0; k < nn; ++k) {
        const int i = nzi[k];
        const float x = h1[i];
        const float* w = w2 + i * L2N;
        for (int o = 0; o < L2N; ++o) a2[o] = std::fma(w[o], x, a2[o]);
    }
#endif
    alignas(32) float h2[L2N];
    screlu4(a2, h2, L2N);
    const float* w3 = g4.l3_w.data() + static_cast<std::size_t>(s) * L2N;
    alignas(32) float t[8];
#if defined(__AVX2__) && SC_X86_B3L3
    {   // lane j = the chain over i = j, j + 8, j + 16, j + 24 from +0 (an fma onto +0, as the scalar form)
        __m256 acc = _mm256_setzero_ps();
        for (int i = 0; i < L2N; i += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + i), _mm256_load_ps(h2 + i), acc);
        _mm256_store_ps(t, acc);
    }
#else
    for (int j = 0; j < 8; ++j) {
        float acc = 0.0f;
        for (int i = j; i < L2N; i += 8) acc = std::fma(w3[i], h2[i], acc);
        t[j] = acc;
    }
#endif
    const float l3 = ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
    return g4.l3_b[s] + l3;
}

inline float body_of(int s, const float* a1) {
    if (g4.format >= 3) return body4<true>(s, a1);
    return g4.format == 2 ? body3(s, a1) : body4<false>(s, a1);
}

inline Value to_cp4(float y) {
    return static_cast<Value>(std::lround(std::clamp(400.0f * y, -15000.0f, 15000.0f)));
}

[[gnu::cold, gnu::noinline]] void trace4(const Board& board, bool swap, int key, int s, const float* a1,
                                         const std::int32_t* sums, float y) {
    const BB4 b(board);
    std::vector<int> f[2];
    gather4(b, g4.passed, [&](int p, int col) { f[p].push_back(col); });
    // stm = the perspective in the first half of the net's input: the side to move, or after a pass the other.
    const int stmp = ((board.sideToMove() == Color::WHITE) ? 0 : 1) ^ (swap ? 1 : 0);
    std::sort(f[0].begin(), f[0].end());
    std::sort(f[1].begin(), f[1].end());
    auto list = [](const std::vector<int>& v) {
        std::string out;
        for (std::size_t i = 0; i < v.size(); ++i) out += (i ? "," : "") + std::to_string(v[i]);
        return out;
    };
    std::fprintf(stderr, "trace4 swap=%d key=%d stack=%d stm=%s ntm=%s\n", swap ? 1 : 0, key, s,
                 list(f[stmp]).c_str(), list(f[1 - stmp]).c_str());
    std::string l1;
    for (int o = 0; o < L1N; ++o) {
        char buf[64];
        if (sums) std::snprintf(buf, sizeof(buf), "%s%d", o ? "," : "", sums[o]);
        else std::snprintf(buf, sizeof(buf), "%s%.9g", o ? "," : "", static_cast<double>(a1[o]));
        l1 += buf;
    }
    std::fprintf(stderr, "trace4 %s=%s y=%.9g\n", sums ? "l1sum" : "a1", l1.c_str(), static_cast<double>(y));
}

[[gnu::cold, gnu::noinline]] void verify4(Context& cx, const Board& board, bool quant) {
    const BB4 chk(board);
    const BB4& b = cx.bb[cx.ply];
    if (b.occ != chk.occ || b.wk != chk.wk || b.bk != chk.bk || std::memcmp(b.by, chk.by, sizeof(chk.by)) != 0
        || std::memcmp(b.piece_on, chk.piece_on, sizeof(chk.piece_on)) != 0)
        std::fprintf(stderr, "[nnue] BB MISMATCH ply=%d\n", cx.ply);
    const int hl = g4.hl;
    if (quant) {
        Acc4& r = cx.fb;
        refresh_q4(cx, r, chk);
        const Acc4& a = cx.stack[cx.ply];
        for (int p = 0; p < 2; ++p)
            if (std::memcmp(a.v[p], r.v[p], static_cast<std::size_t>(hl) * sizeof(std::int16_t)) != 0) {
                std::fprintf(stderr, "[nnue] ACC MISMATCH ply=%d persp=%d fen=%s\n", cx.ply, p, board.getFen().c_str());
                break;
            }
    } else {
        AccFx4& r = cx.fbfx;
        refresh_fx4(cx, r, chk);
        const AccFx4& a = cx.stack_fx[cx.ply];
        for (int p = 0; p < 2; ++p)
            if (std::memcmp(a.v[p], r.v[p], static_cast<std::size_t>(hl) * sizeof(std::int32_t)) != 0) {
                std::fprintf(stderr, "[nnue] FX ACC MISMATCH ply=%d persp=%d fen=%s\n", cx.ply, p, board.getFen().c_str());
                break;
            }
    }
}

#if defined(__ARM_NEON)
alignas(8) const std::uint16_t kNnzLut16_4[16][4] = {
    {0,0,0,0},{0,0,0,0},{1,0,0,0},{0,1,0,0},{2,0,0,0},{0,2,0,0},{1,2,0,0},{0,1,2,0},
    {3,0,0,0},{0,3,0,0},{1,3,0,0},{0,1,3,0},{2,3,0,0},{0,2,3,0},{1,2,3,0},{0,1,2,3}};
const std::uint8_t kNnzPop4[16] = {0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4};
#endif
#if defined(__AVX2__)
alignas(16) constexpr auto kNnzLut8_4 = [] {
    std::array<std::array<std::uint16_t, 8>, 256> t{};
    for (int m = 0; m < 256; ++m) {
        int c = 0;
        for (int i = 0; i < 8; ++i)
            if ((m >> i) & 1) t[m][c++] = static_cast<std::uint16_t>(i);
    }
    return t;
}();
#endif

// SCNQ: int16 accumulators -> int8 pairwise products -> int32 L1 sums of the stack (over the nonzero 4-input
// chunks) -> a1 = sum / (127 x scale) + bias -> float body. SWAP: the two perspectives exchanged and the key of
// the position after a pass, negated to the original side to move's point of view.
template <bool SWAP>
Value eval_q4(Context& cx, const Board& board) {
    const Net4& n = g4;
    const int hl = n.hl, half = hl / 2;
    const int stmp = (board.sideToMove() == Color::WHITE) ? 0 : 1;
    const std::int16_t* acc_stm;
    const std::int16_t* acc_ntm;
    if (cx.ply >= 0) {
        acc_ensure_q4(cx);
        if (g_verify) verify4(cx, board, true);
        const Acc4& a = cx.stack[cx.ply];
        acc_stm = a.v[stmp];
        acc_ntm = a.v[1 - stmp];
    } else {
        refresh_q4(cx, cx.fb, BB4(board));
        acc_stm = cx.fb.v[stmp];
        acc_ntm = cx.fb.v[1 - stmp];
    }
    // h8 = floor(clamp(a, 0, 127) x clamp(b, 0, 127) / 127) per pair of the two halves.
    alignas(64) std::int8_t h8[MAX_HL];
    const int off_stm = SWAP ? half : 0, off_ntm = SWAP ? 0 : half;
#if defined(__ARM_NEON)
    {   // floor(x / 127) == (x + 1 + ((x + 1) >> 7)) >> 7 for x in [0, 16129] (v3's P2)
        static_assert(QA == 127, "the NEON division by 127 assumes QA == 127");
        const int16x8_t vz = vdupq_n_s16(0), vqa = vdupq_n_s16(QA);
        const uint16x8_t one = vdupq_n_u16(1);
        auto pw16 = [&](const std::int16_t* src, std::int8_t* dst) {
            const uint16x8_t a0 = vreinterpretq_u16_s16(vminq_s16(vmaxq_s16(vld1q_s16(src), vz), vqa));
            const uint16x8_t a1 = vreinterpretq_u16_s16(vminq_s16(vmaxq_s16(vld1q_s16(src + 8), vz), vqa));
            const uint16x8_t b0 = vreinterpretq_u16_s16(vminq_s16(vmaxq_s16(vld1q_s16(src + half), vz), vqa));
            const uint16x8_t b1 = vreinterpretq_u16_s16(vminq_s16(vmaxq_s16(vld1q_s16(src + half + 8), vz), vqa));
            uint16x8_t x0 = vmlaq_u16(one, a0, b0), x1 = vmlaq_u16(one, a1, b1);
            x0 = vsraq_n_u16(x0, x0, 7);
            x1 = vsraq_n_u16(x1, x1, 7);
            vst1q_u8(reinterpret_cast<std::uint8_t*>(dst), vshrn_high_n_u16(vshrn_n_u16(x0, 7), x1, 7));
        };
        for (int i = 0; i < half; i += 16) {
            pw16(acc_stm + i, h8 + off_stm + i);
            pw16(acc_ntm + i, h8 + off_ntm + i);
        }
    }
#else
    {
        auto cr = [](int x) -> int { return x < 0 ? 0 : (x > QA ? QA : x); };
        for (int i = 0; i < half; ++i) {
            h8[off_stm + i] = static_cast<std::int8_t>((cr(acc_stm[i]) * cr(acc_stm[i + half])) / QA);
            h8[off_ntm + i] = static_cast<std::int8_t>((cr(acc_ntm[i]) * cr(acc_ntm[i + half])) / QA);
        }
    }
#endif
    const int key = key4(board, SWAP);
    const int s = n.stack[key];
    alignas(32) std::int32_t sum[L1N];
#if defined(__ARM_FEATURE_DOTPROD)
    {   // the nonzero 4-byte chunks of h8, ascending; each adds its 4 inputs x 32 outputs (one 128-byte block)
        alignas(16) std::uint16_t nz[MAX_HL / 4 + 8];
        int nnz = 0;
        const std::uint32_t* h32 = reinterpret_cast<const std::uint32_t*>(h8);
        const uint32x4_t bit = {1u, 2u, 4u, 8u};
        for (int k = 0; k < hl / 4; k += 4) {
            const uint32x4_t v = vld1q_u32(h32 + k);
            const unsigned msk = vaddvq_u32(vandq_u32(vtstq_u32(v, v), bit));
            vst1_u16(nz + nnz, vadd_u16(vdup_n_u16(static_cast<std::uint16_t>(k)), vld1_u16(kNnzLut16_4[msk])));
            nnz += kNnzPop4[msk];
        }
        const std::int8_t* W = n.l1_sp.data() + static_cast<std::size_t>(s) * (hl / 4) * 128;
        int32x4_t a[8], c[8];
        for (int q = 0; q < 8; ++q) a[q] = c[q] = vdupq_n_s32(0);
        int j = 0;
        for (; j + 2 <= nnz; j += 2) {
            const int8x16_t i0 = vreinterpretq_s8_u32(vdupq_n_u32(h32[nz[j]]));
            const int8x16_t i1 = vreinterpretq_s8_u32(vdupq_n_u32(h32[nz[j + 1]]));
            const std::int8_t* w0 = W + static_cast<std::size_t>(nz[j]) * 128;
            const std::int8_t* w1 = W + static_cast<std::size_t>(nz[j + 1]) * 128;
            for (int q = 0; q < 8; ++q) {
                a[q] = vdotq_s32(a[q], vld1q_s8(w0 + 16 * q), i0);
                c[q] = vdotq_s32(c[q], vld1q_s8(w1 + 16 * q), i1);
            }
        }
        if (j < nnz) {
            const int8x16_t i0 = vreinterpretq_s8_u32(vdupq_n_u32(h32[nz[j]]));
            const std::int8_t* w0 = W + static_cast<std::size_t>(nz[j]) * 128;
            for (int q = 0; q < 8; ++q) a[q] = vdotq_s32(a[q], vld1q_s8(w0 + 16 * q), i0);
        }
        for (int q = 0; q < 8; ++q) vst1q_s32(sum + 4 * q, vaddq_s32(a[q], c[q]));
    }
#elif defined(__AVX2__)
    {   // the same over the nonzero chunks: maddubs (u8 h8 <= 127 x s8 weight; a pair sum <= 32512) + madd
        alignas(32) std::uint16_t nz[MAX_HL / 4 + 8];
        int nnz = 0;
        const __m256i zero = _mm256_setzero_si256();
        __m128i base = _mm_setzero_si128();
        const __m128i eight = _mm_set1_epi16(8);
        for (int i = 0; i < hl; i += 32) {
            const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(h8 + i));
            const unsigned msk = ~static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(h, zero)))) & 0xFFu;
            _mm_storeu_si128(reinterpret_cast<__m128i*>(nz + nnz),
                             _mm_add_epi16(base, _mm_load_si128(reinterpret_cast<const __m128i*>(kNnzLut8_4[msk].data()))));
            nnz += __builtin_popcount(msk);
            base = _mm_add_epi16(base, eight);
        }
        const std::int8_t* W = n.l1_sp.data() + static_cast<std::size_t>(s) * (hl / 4) * 128;
        const __m256i ones16 = _mm256_set1_epi16(1);
        auto in4 = [&](int k) { std::int32_t v; std::memcpy(&v, h8 + 4 * k, 4); return _mm256_set1_epi32(v); };
        auto dp = [&](__m256i acc, __m256i in, const std::int8_t* w) {
            return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(in, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w))), ones16));
        };
        __m256i a0 = zero, a1 = zero, a2 = zero, a3 = zero, c0 = zero, c1 = zero, c2 = zero, c3 = zero;
        int j = 0;
        for (; j + 2 <= nnz; j += 2) {
            const __m256i i0 = in4(nz[j]), i1 = in4(nz[j + 1]);
            const std::int8_t* w0 = W + static_cast<std::size_t>(nz[j]) * 128;
            const std::int8_t* w1 = W + static_cast<std::size_t>(nz[j + 1]) * 128;
            a0 = dp(a0, i0, w0);      c0 = dp(c0, i1, w1);
            a1 = dp(a1, i0, w0 + 32); c1 = dp(c1, i1, w1 + 32);
            a2 = dp(a2, i0, w0 + 64); c2 = dp(c2, i1, w1 + 64);
            a3 = dp(a3, i0, w0 + 96); c3 = dp(c3, i1, w1 + 96);
        }
        if (j < nnz) {
            const __m256i i0 = in4(nz[j]);
            const std::int8_t* w0 = W + static_cast<std::size_t>(nz[j]) * 128;
            a0 = dp(a0, i0, w0);      a1 = dp(a1, i0, w0 + 32);
            a2 = dp(a2, i0, w0 + 64); a3 = dp(a3, i0, w0 + 96);
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(sum),      _mm256_add_epi32(a0, c0));
        _mm256_store_si256(reinterpret_cast<__m256i*>(sum + 8),  _mm256_add_epi32(a1, c1));
        _mm256_store_si256(reinterpret_cast<__m256i*>(sum + 16), _mm256_add_epi32(a2, c2));
        _mm256_store_si256(reinterpret_cast<__m256i*>(sum + 24), _mm256_add_epi32(a3, c3));
    }
#else
    for (int o = 0; o < L1N; ++o) {
        const std::int8_t* w = n.l1_dot.data() + (static_cast<std::size_t>(s) * L1N + o) * hl;
        std::int32_t acc = 0;
        for (int i = 0; i < hl; ++i) acc += static_cast<int>(h8[i]) * w[i];
        sum[o] = acc;
    }
#endif
    alignas(32) float a1[L1N];
    const float* deq = n.l1_deq.data() + static_cast<std::size_t>(s) * L1N;
    const float* b1 = n.l1_b.data() + static_cast<std::size_t>(s) * L1N;
    for (int o = 0; o < L1N; ++o) a1[o] = static_cast<float>(sum[o]) / deq[o] + b1[o];
    const float y = body_of(s, a1);
    if (g_trace4) trace4(board, SWAP, key, s, a1, sum, y);
    const Value v = to_cp4(y);
    return SWAP ? -v : v;
}

// SCNF: int32 fixed-point accumulators -> float pairwise products -> float L1 of the stack (per output a chain of
// fused multiply-adds over the nonzero inputs, ascending) -> float body.
template <bool SWAP>
Value eval_f4(Context& cx, const Board& board) {
    const Net4& n = g4;
    const int hl = n.hl, half = hl / 2;
    const int stmp = (board.sideToMove() == Color::WHITE) ? 0 : 1;
    const std::int32_t* acc_stm;
    const std::int32_t* acc_ntm;
    if (cx.ply >= 0) {
        acc_ensure_fx4(cx);
        if (g_verify) verify4(cx, board, false);
        const AccFx4& a = cx.stack_fx[cx.ply];
        acc_stm = a.v[stmp];
        acc_ntm = a.v[1 - stmp];
    } else {
        refresh_fx4(cx, cx.fbfx, BB4(board));
        acc_stm = cx.fbfx.v[stmp];
        acc_ntm = cx.fbfx.v[1 - stmp];
    }
    // clamp(v x 2^-22, 0, 1) is exact: (float)v is exact below 2^24, and anything from 2^22 on clamps to 1.
    alignas(64) float h[MAX_HL];
    const int off_stm = SWAP ? half : 0, off_ntm = SWAP ? 0 : half;
    const float inv = static_cast<float>(1.0 / FX_S);
    for (int i = 0; i < half; ++i) {
        h[off_stm + i] = std::clamp(static_cast<float>(acc_stm[i]) * inv, 0.0f, 1.0f)
                       * std::clamp(static_cast<float>(acc_stm[i + half]) * inv, 0.0f, 1.0f);
        h[off_ntm + i] = std::clamp(static_cast<float>(acc_ntm[i]) * inv, 0.0f, 1.0f)
                       * std::clamp(static_cast<float>(acc_ntm[i + half]) * inv, 0.0f, 1.0f);
    }
    const int key = key4(board, SWAP);
    const int s = n.stack[key];
    alignas(32) float a1[L1N];
    const float* b1 = n.l1_b.data() + static_cast<std::size_t>(s) * L1N;
    const float* W = n.l1_wf.data() + static_cast<std::size_t>(s) * hl * L1N;   // [i][o]
#if defined(__ARM_NEON)
    {
        float32x4_t acc[8];
        for (int q = 0; q < 8; ++q) acc[q] = vld1q_f32(b1 + 4 * q);
        for (int i = 0; i < hl; ++i) {
            const float x = h[i];
            if (x == 0.0f) continue;   // adds 0 (at most a zero's sign changes)
            const float* w = W + static_cast<std::size_t>(i) * L1N;
            for (int q = 0; q < 8; ++q) acc[q] = vfmaq_n_f32(acc[q], vld1q_f32(w + 4 * q), x);
        }
        for (int q = 0; q < 8; ++q) vst1q_f32(a1 + 4 * q, acc[q]);
    }
#elif defined(__AVX2__)
    {
        __m256 acc[4];
        for (int q = 0; q < 4; ++q) acc[q] = _mm256_loadu_ps(b1 + 8 * q);
        for (int i = 0; i < hl; ++i) {
            const float x = h[i];
            if (x == 0.0f) continue;
            const __m256 xv = _mm256_set1_ps(x);
            const float* w = W + static_cast<std::size_t>(i) * L1N;
            for (int q = 0; q < 4; ++q) acc[q] = _mm256_fmadd_ps(_mm256_loadu_ps(w + 8 * q), xv, acc[q]);
        }
        for (int q = 0; q < 4; ++q) _mm256_store_ps(a1 + 8 * q, acc[q]);
    }
#else
    for (int o = 0; o < L1N; ++o) a1[o] = b1[o];
    for (int i = 0; i < hl; ++i) {
        const float x = h[i];
        if (x == 0.0f) continue;
        const float* w = W + static_cast<std::size_t>(i) * L1N;
        for (int o = 0; o < L1N; ++o) a1[o] = std::fma(w[o], x, a1[o]);
    }
#endif
    const float y = body_of(s, a1);
    if (g_trace4) trace4(board, SWAP, key, s, a1, nullptr, y);
    const Value v = to_cp4(y);
    return SWAP ? -v : v;
}

// ---- loading ----------------------------------------------------------------------------
template <class T, class Vec>
bool read_arr4(std::istream& f, Vec& dst, std::size_t expect) {
    std::uint32_t cnt = 0;
    f.read(reinterpret_cast<char*>(&cnt), 4);
    if (!f || cnt != expect) return false;
    dst.resize(expect);
    f.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(expect * sizeof(T)));
    return static_cast<bool>(f);
}

bool all_finite(const std::vector<float>& v) {
    for (float x : v)
        if (!std::isfinite(x)) return false;
    return true;
}
template <class Vec>
bool all_finite_w(const Vec& v) {
    for (float x : v)
        if (!std::isfinite(x)) return false;
    return true;
}

// Reorder the hidden neurons of an int8 net so the ones whose pairwise product is most often 0 sit together
// (more all-zero 4-input chunks for the sparse L1), measured over deterministic random games. A neuron moves as a
// unit: its two accumulator halves, its bias, its weight in every feature column, its L1 weight in both the side
// to move's and the other block of every stack. Every L1 sum is the same integer in any order. (v3's S1.)
void permute4(Net4& n, Context& cx) {
    const int hl = n.hl, half = hl / 2;
    std::vector<std::uint32_t> zeros(static_cast<std::size_t>(half), 0);
    Acc4& a = cx.fb;
    std::uint64_t rng = 0x9E3779B97F4A7C15ull;
    auto next = [&] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    auto cr = [](int x) { return x < 0 ? 0 : (x > QA ? QA : x); };
    for (int game = 0; game < 128; ++game) {
        Board b;
        for (int ply = 0; ply < 160; ++ply) {
            if (ply >= 6) {
                const std::int8_t** c0 = reinterpret_cast<const std::int8_t**>(cx.addp[0]);
                const std::int8_t** c1 = reinterpret_cast<const std::int8_t**>(cx.addp[1]);
                int n0 = 0, n1 = 0;
                gather4(BB4(b), n.passed, [&](int p, int f) {
                    const std::int8_t* col = n.ft_w8.data() + static_cast<std::size_t>(f) * hl;
                    if (p == 0) c0[n0++] = col; else c1[n1++] = col;
                });
                apply_src(a.v[0], n.ft_b16.data(), c0, n0, nullptr, 0, hl);
                apply_src(a.v[1], n.ft_b16.data(), c1, n1, nullptr, 0, hl);
                for (int p = 0; p < 2; ++p)
                    for (int j = 0; j < half; ++j) zeros[j] += (cr(a.v[p][j]) * cr(a.v[p][j + half]) / QA == 0);
            }
            Movelist ml;
            chess::movegen::legalmoves(ml, b);
            if (ml.empty()) break;
            b.makeMove(ml[static_cast<int>(next() % static_cast<std::uint64_t>(ml.size()))]);
        }
    }
    std::vector<int> perm(static_cast<std::size_t>(half));
    for (int j = 0; j < half; ++j) perm[j] = j;
    std::stable_sort(perm.begin(), perm.end(), [&](int x, int y) { return zeros[x] > zeros[y]; });

    std::vector<std::int8_t> row8(static_cast<std::size_t>(hl));
    for (std::size_t r = 0; r < static_cast<std::size_t>(n.inputs); ++r) {
        std::int8_t* row = n.ft_w8.data() + r * hl;
        for (int j = 0; j < half; ++j) { row8[j] = row[perm[j]]; row8[half + j] = row[half + perm[j]]; }
        std::memcpy(row, row8.data(), static_cast<std::size_t>(hl));
    }
    const std::vector<std::int16_t> b16(n.ft_b16.begin(), n.ft_b16.end());
    for (int j = 0; j < half; ++j) { n.ft_b16[j] = b16[perm[j]]; n.ft_b16[half + j] = b16[half + perm[j]]; }
    for (std::size_t r = 0; r < static_cast<std::size_t>(n.stacks) * L1N; ++r) {   // L1 inputs: [0, half) side to move, [half, hl) other
        std::int8_t* row = n.l1_dot.data() + r * hl;
        for (int j = 0; j < half; ++j) { row8[j] = row[perm[j]]; row8[half + j] = row[half + perm[j]]; }
        std::memcpy(row, row8.data(), static_cast<std::size_t>(hl));
    }
    const int nch = hl / 4;
    n.l1_sp.assign(static_cast<std::size_t>(n.stacks) * nch * L1N * 4, 0);
    for (int s = 0; s < n.stacks; ++s)
        for (int k = 0; k < nch; ++k)
            for (int o = 0; o < L1N; ++o)
                for (int t = 0; t < 4; ++t)
                    n.l1_sp[((static_cast<std::size_t>(s) * nch + k) * L1N + o) * 4 + t] =
                        n.l1_dot[(static_cast<std::size_t>(s) * L1N + o) * hl + 4 * k + t];
}

Context& tl_context() {
    thread_local Context c;
    return c;
}

bool load_stream4(std::istream& f) {
    char magic[4];
    f.read(magic, 4);
    if (!f) return false;
    const bool quant = std::memcmp(magic, "SCNQ", 4) == 0;
    if (!quant && std::memcmp(magic, "SCNF", 4) != 0) return false;
    std::uint32_t d[12];
    f.read(reinterpret_cast<char*>(d), sizeof(d));
    if (!f) return false;
    // major 4, format (the layer stack, 1 to 4), hl, king buckets 16, blocks 3, l1 32, l2 32, stacks,
    // keys 192, threats, pawn pairs, passed (96, or 0 without passed-pawn features)
    const std::uint32_t hl = d[2], stacks = d[7];
    if (d[0] != 4 || d[1] < 1 || d[1] > 4 || d[3] != KB4 || d[4] != BLOCKS4 || d[5] != L1N || d[6] != L2N
        || d[8] != KEYS4 || d[9] != THREAT_DIMS || d[10] != PP_DIMS || (d[11] != PASSED_DIMS4 && d[11] != 0))
        return false;
    if (hl < 64 || hl > static_cast<std::uint32_t>(MAX_HL) || hl % 64 != 0 || stacks < 1 || stacks > KEYS4) return false;
    std::uint8_t map[32], table[KEYS4];
    f.read(reinterpret_cast<char*>(map), sizeof(map));
    f.read(reinterpret_cast<char*>(table), sizeof(table));
    if (!f || std::memcmp(map, kBuckets4.data(), sizeof(map)) != 0) return false;
    Net4 n;
    n.quant = quant;
    n.format = static_cast<int>(d[1]);
    n.passed = d[11] != 0;
    n.inputs = n.passed ? INPUTS4 : PASSED_BASE4;
    n.hl = static_cast<int>(hl);
    n.stacks = static_cast<int>(stacks);
    for (int k = 0; k < KEYS4; ++k) {
        if (table[k] >= stacks) return false;
        n.stack[k] = table[k];
    }
    const std::size_t S = stacks, H = hl, NW = static_cast<std::size_t>(n.inputs) * H;
    const std::size_t L2IN = n.format == 2 ? L1N : 64, L3IN = n.format == 2 ? L2N : 128;   // L2 and L3 inputs
    std::vector<float> l1w, l2w, l1s;
    bool ok;
    if (quant) {
        ok = read_arr4<std::int8_t>(f, n.ft_w8, NW) && read_arr4<std::int16_t>(f, n.ft_b16, H)
          && read_arr4<std::int8_t>(f, n.l1_dot, S * L1N * H) && read_arr4<float>(f, l1s, S * L1N);
    } else {
        std::vector<float> ftw, ftb;
        ok = read_arr4<float>(f, ftw, NW) && read_arr4<float>(f, ftb, H) && read_arr4<float>(f, l1w, S * L1N * H);
        if (ok) {   // fixed point; |w| < 512 keeps w x 2^22 in int32
            for (float x : ftw) ok = ok && std::isfinite(x) && std::fabs(x) < 512.0f;
            for (float x : ftb) ok = ok && std::isfinite(x) && std::fabs(x) < 512.0f;
            ok = ok && all_finite(l1w);
        }
        if (ok) {
            n.ft_wfx.resize(NW);
            for (std::size_t i = 0; i < NW; ++i) n.ft_wfx[i] = static_cast<std::int32_t>(std::lround(double(ftw[i]) * FX_S));
            n.ft_bfx.resize(H);
            for (std::size_t i = 0; i < H; ++i) n.ft_bfx[i] = static_cast<std::int32_t>(std::lround(double(ftb[i]) * FX_S));
        }
    }
    ok = ok && read_arr4<float>(f, n.l1_b, S * L1N) && read_arr4<float>(f, l2w, S * L2N * L2IN)
       && read_arr4<float>(f, n.l2_b, S * L2N) && read_arr4<float>(f, n.l3_w, S * L3IN) && read_arr4<float>(f, n.l3_b, S);
    if (!ok || f.peek() != std::char_traits<char>::eof()) return false;   // truncated, or bytes after the last array
    if (!all_finite(n.l1_b) || !all_finite(l2w) || !all_finite(n.l2_b) || !all_finite_w(n.l3_w) || !all_finite(n.l3_b)) return false;
    // L2 input-major: [stack][i][o]
    n.l2_wt.resize(S * L2IN * L2N);
    for (std::size_t s = 0; s < S; ++s)
        for (int o = 0; o < L2N; ++o)
            for (std::size_t i = 0; i < L2IN; ++i) n.l2_wt[(s * L2IN + i) * L2N + o] = l2w[(s * L2N + o) * L2IN + i];
    build_tables();
    if (quant) {
        n.l1_deq.resize(S * L1N);
        for (std::size_t j = 0; j < S * L1N; ++j) {
            if (!std::isfinite(l1s[j]) || !(l1s[j] > 0.0f)) return false;
            n.l1_deq[j] = float(QA) * l1s[j];
        }
        permute4(n, tl_context());
    } else {   // L1 input-major: [stack][i][o]
        n.l1_wf.resize(S * H * L1N);
        for (std::size_t s = 0; s < S; ++s)
            for (int o = 0; o < L1N; ++o)
                for (std::size_t i = 0; i < H; ++i) n.l1_wf[(s * H + i) * L1N + o] = l1w[(s * L1N + o) * H + i];
    }
#if SC_NNUE_PROBES
    g_verify = std::getenv("SCNNUE_VERIFY") != nullptr;
    g_trace4 = std::getenv("SCNNUE_TRACE") != nullptr;
    if (g_verify) std::fprintf(stderr, "[nnue] SCNNUE_VERIFY on\n");
#endif
    n.loaded = true;
    g4 = std::move(n);
    ++g_net_gen;
    eval_cache_clear();
    return true;
}

}  // namespace

// ---- eval cache (as nnue.cpp): the raw eval by position, one atomic word per entry ----------------
std::uint64_t g_evc_boot4[1 << 16];
std::uint64_t* g_evc4 = g_evc_boot4;
std::size_t g_evc_mask4 = (1 << 16) - 1;

Context* context_new() { return new Context(); }
void context_free(Context* c) { delete c; }

bool load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return f && load_stream4(f);
}
bool load(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    return f && load_stream4(f);
}
bool load_memory(const void* data, std::size_t size) {
    if (data == nullptr || size == 0) return false;
    struct membuf : std::streambuf {
        membuf(const char* b, std::size_t n) {
            char* c = const_cast<char*>(b);
            setg(c, c, c + n);
        }
    } buf(static_cast<const char*>(data), size);
    std::istream f(&buf);
    return load_stream4(f);
}
bool loaded() noexcept { return g4.loaded; }

Value evaluate(Context& cx, const Board& board) {
    // An entry: the key's top 48 bits and the eval (|eval| <= 15000) in one word (see nnue.cpp).
    const std::uint64_t key = board.hash();
    std::uint64_t* const slot = &g_evc4[key & g_evc_mask4];
    const std::uint64_t e = __atomic_load_n(slot, __ATOMIC_RELAXED);
    if (!g_trace4 && (e >> 16) == (key >> 16)) return static_cast<Value>(static_cast<std::int16_t>(e & 0xFFFF));
    const Value v = g4.quant ? eval_q4<false>(cx, board) : eval_f4<false>(cx, board);
    __atomic_store_n(slot, (key & ~std::uint64_t(0xFFFF)) | static_cast<std::uint16_t>(v), __ATOMIC_RELAXED);
    return v;
}

Value evaluate_pass(Context& cx, const Board& board) {
    return g4.quant ? eval_q4<true>(cx, board) : eval_f4<true>(cx, board);
}

void prefetch_eval(std::uint64_t key) { __builtin_prefetch(&g_evc4[key & g_evc_mask4], 1, 3); }

void eval_cache_resize(int threads) {
    int bits = SC_EVC_BITS;
    while ((1 << (bits - SC_EVC_BITS)) < threads) ++bits;
    std::uint64_t* p = nullptr;
#if defined(_WIN32) && SC_EVC_LARGE
    p = static_cast<std::uint64_t*>(sc_nnue_large_alloc((std::size_t(1) << bits) * sizeof(std::uint64_t)));   // zeroed
#endif
    if (!p) p = static_cast<std::uint64_t*>(std::calloc(std::size_t(1) << bits, sizeof(std::uint64_t)));
    if (!p) return;   // keep the table there is
    if (g_evc4 != g_evc_boot4) {
#if defined(_WIN32) && SC_EVC_LARGE
        if (!sc_nnue_large_free(g_evc4))
#endif
            std::free(g_evc4);
    }
    g_evc4 = p;
    g_evc_mask4 = (std::size_t(1) << bits) - 1;
}

void eval_cache_clear() { std::memset(g_evc4, 0, (g_evc_mask4 + 1) * sizeof(std::uint64_t)); }

void acc_reset(Context& cx, const Board& board) {
    if (!g4.loaded) { cx.ply = -1; return; }
    if (cx.bb.empty()) { cx.bb.resize(ACC_STACK4); cx.pend.resize(ACC_STACK4); cx.done.resize(ACC_STACK4); }
    cx.bb[0] = BB4(board);
    cx.done[0] = 1;
    if (g4.quant) {
        if (cx.stack.empty()) cx.stack.resize(ACC_STACK4);
        refresh_q4(cx, cx.stack[0], cx.bb[0]);
    } else {
        if (cx.stack_fx.empty()) cx.stack_fx.resize(ACC_STACK4);
        refresh_fx4(cx, cx.stack_fx[0], cx.bb[0]);
    }
    cx.ply = 0;
}

void acc_make(Context& cx, const Board& before, Move m) { acc_make_lazy4(cx, before, m); }

void acc_unmake(Context& cx) {
    if (cx.ply > 0) cx.ply--;
}

void acc_clear(Context& cx) { cx.ply = -1; }

void acc_make_null(Context& cx) {
    if (cx.ply < 0 || cx.ply + 1 >= ACC_STACK4) { cx.ply = -1; return; }
    cx.pend[cx.ply + 1].kind = Pend4::kNull;   // the same accumulators, copied when read
    cx.pend[cx.ply + 1].start = false;
    cx.done[cx.ply + 1] = 0;
    cx.bb[cx.ply + 1] = cx.bb[cx.ply];   // the same men; only the side to move changes
    cx.ply++;
}

void acc_unmake_null(Context& cx) {
    if (cx.ply > 0) cx.ply--;
}

// Context-free forms: the calling thread's own context (UCI debug commands, tools).
Value evaluate(const Board& board) { return evaluate(tl_context(), board); }
Value evaluate_pass(const Board& board) { return evaluate_pass(tl_context(), board); }
void acc_reset(const Board& board) { acc_reset(tl_context(), board); }
void acc_make(const Board& before, Move m) { acc_make(tl_context(), before, m); }
void acc_unmake() { acc_unmake(tl_context()); }
void acc_clear() { acc_clear(tl_context()); }
void acc_make_null() { acc_make_null(tl_context()); }
void acc_unmake_null() { acc_unmake_null(tl_context()); }

}  // namespace engine::nnue

#endif  // SC_V4
