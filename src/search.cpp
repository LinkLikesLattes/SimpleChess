// -----------------------------------------------------------------------------
// search.cpp
//
// Lazy SMP pool + the per-worker alpha-beta search. Layout of Worker::negamax(),
// top to bottom:
//
//   1. horizon dispatch to qsearch, draw checks, mate-distance pruning
//   2. TT probe (+ cutoff at non-PV nodes)
//   3. static evaluation, `improving` flag
//   4. whole-node pruning: IIR, razoring, reverse futility, null move, ProbCut
//   5. move loop: per-move pruning (LMP / futility / SEE), singular extensions,
//      PVS with late move reductions, alpha/beta bookkeeping, PV tracking
//   6. history/killer updates on a cutoff, TT store
//
// Every technique is a self-contained block with its margins defined in the
// "tunables" section below. All pruning is gated on
// `best > VALUE_MATED_IN_MAX_PLY`, which guarantees the first move of every
// node is searched in full — no node can "prune itself to death".
//
// Threading contract: the shared stop flag lives in the pool; after every
// recursive call, check it before using the returned score — a stopped search
// returns meaningless values that must never reach the TT, history tables, or
// best_move_. The TT itself is shared and unlocked (see search.hpp banner).
// -----------------------------------------------------------------------------

#include "search.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <string_view>
#include <cmath>
#include <iostream>
#include <random>
#include <sstream>
#include <thread>

#include "movepick.hpp"
#include "nnue.hpp"
#include "see.hpp"
#include "syzygy.hpp"
#include "tune.hpp"
#include "io.hpp"
#include "wdl.hpp"

// ZA: the TT-prefetch key from the inexact zobristAfter<false>. Kept on x86 (i7-9700 +0.36%); on the
// M1 Max it measured +0.07% over 3 sessions (below the keep line), so other arches keep the exact key.
#ifndef SC_NPS_ZA
#if defined(__x86_64__) || defined(_M_X64)
#define SC_NPS_ZA 1
#else
#define SC_NPS_ZA 0
#endif
#endif

// GCL: givesCheck for a searched move only when the LMR branch, its one reader after the move, will run; the first
// move of a node and every move at depth 1 skip it. The value read is the same, so results are identical. x86 only:
// on NEON it stayed under the 0.5% bar on every path (play +0.26% ab_nps, +0.34% gameab; label -0.21% at 10 workers).
#ifndef SC_GC_LMR
#if defined(__x86_64__) || defined(_M_X64)
#define SC_GC_LMR 1
#else
#define SC_GC_LMR 0
#endif
#endif

namespace engine {

// Root-move noise for self-play data generation. When > 0, each root move gets a
// small random +-cp bonus (reseeded implicitly as the per-thread RNG advances),
// so the engine picks among near-equal moves and repeated games diverge. Mate
// scores are never perturbed. Off (0) by default — normal play is unaffected.
namespace {
std::atomic<int>              g_root_noise{0};
std::atomic<bool>             g_show_wdl{false};     // UCI_ShowWDL: display only (setoption may arrive mid-search)
std::atomic<bool>             g_cp_norm{true};       // NormalizeScore (only with kCpNorm): reported cp = normalized_cp
bool                          g_gen_silent = false;  // set before gengame's searches (single UCI thread)
thread_local std::mt19937_64  t_noise_rng{std::random_device{}()};
thread_local std::uint64_t    t_noise_seed{0};   // fixed per search (set in think())

// Deterministic per (search seed, move) offset in [-noise, +noise]. Fixed across
// a search's deepening iterations, so it does not drift through the aspiration
// window; varies per search so repeated games diverge.
[[nodiscard]] int root_noise_offset(Move m, int noise) {
    std::uint64_t h = t_noise_seed ^ (0x9E3779B97F4A7C15ULL * (m.move() + 1ULL));
    h ^= h >> 30; h *= 0xBF58476D1CE4E5B9ULL; h ^= h >> 27;
    return static_cast<int>(h % (2ULL * noise + 1ULL)) - noise;
}

// ---- Pass-eval tension ----
// P = our static score if we had to pass (nnue::evaluate_pass: the same accumulator read with the
// perspectives swapped), T = raw eval - P: ~tempo in quiet positions, large when either side has a
// threat, negative when passing beats moving (zugzwang-like). tn = the excess over the quiet
// baseline PassTau, capped at PassCap, scales the correction-history update (PassCorrW, the 3.2.0
// change; dev-notes/PASSEVAL.md records the plug points that were tested and dropped). Runtime-settable
// through UCI (masters below); each worker snapshots them once per iteration into Worker::pass_.
struct PassParamInfo { const char* name; int def, lo, hi; };
constexpr PassParamInfo kPassParams[] = {
    {"PassMinDepth",  SC_PASS_MINDEPTH,  1,    20},   // compute T at main-search nodes with depth >= this (1 = every node: cost cliff)
    {"PassTau",       SC_PASS_TAU,       -200, 500},  // quiet baseline subtracted from T (diagnostic: P50 of T)
    {"PassCap",       SC_PASS_CAP,       1,    3000}, // cap on tn (diagnostic: P99 of T); >= 1 keeps std::clamp well-formed
    {"PassCorrW",     SC_PASS_CORRW,     0,    64},   // corrhist update bonus *= 1 + tn * PassCorrW / 4096  (0 = off)
};
enum PassIdx { PASS_MIN_DEPTH, PASS_TAU, PASS_CAP, PASS_CORR_W, PASS_N };
static_assert(sizeof(kPassParams) / sizeof(kPassParams[0]) == PASS_N, "kPassParams/PassIdx out of sync");
static_assert(PASS_N == 4, "Worker::pass_ is sized for 4 tunables");
std::atomic<int> g_pass[PASS_N];   // UCI-settable masters; workers snapshot them per iteration
const bool g_pass_init = [] { for (int i = 0; i < PASS_N; ++i) g_pass[i].store(kPassParams[i].def); return true; }();
}  // namespace

bool set_pass_param(std::string_view name, int value) {
    for (int i = 0; i < PASS_N; ++i) {
        const std::string_view n = kPassParams[i].name;
        if (n.size() == name.size() &&
            std::equal(n.begin(), n.end(), name.begin(), [](char a, char b) {
                return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b));
            })) {
            g_pass[i].store(std::clamp(value, kPassParams[i].lo, kPassParams[i].hi), std::memory_order_relaxed);
            return true;
        }
    }
    return false;
}

void pass_param_options(std::ostream& out) {
    // Development knobs, not user options: advertised only in SC_PASS_UCI_OPTIONS tuning builds.
    // setoption accepts them regardless (see set_pass_param), so the match tooling can drive them.
    if constexpr (SC_PASS_UCI_OPTIONS)
        for (const auto& p : kPassParams)
            out << "option name " << p.name << " type spin default " << p.def
                << " min " << p.lo << " max " << p.hi << "\n";
    else
        (void)out;
}

void set_root_noise(int cp) { g_root_noise.store(cp < 0 ? 0 : cp, std::memory_order_relaxed); }

void set_show_wdl(bool on) { g_show_wdl.store(on, std::memory_order_relaxed); }
void set_cp_norm(bool on) { g_cp_norm.store(on, std::memory_order_relaxed); }

// Set on the UCI thread before gengame/revgame's searches; the workers observe it through
// start()'s hand-off (thread creation, or the persistent pool's mutex). Those callers stop and
// join any running search first, so the flag never changes while a search is live.
void set_gen_silent(bool silent) { g_gen_silent = silent; }

namespace {

// Static-eval correction history: learn the running gap between the raw static
// eval and the score search returns, bucketed by pawn structure, and fold it
// into the eval that drives pruning.

// Bucket a position by its pawn skeleton; the [side to move] split is applied by
// the caller. splitmix-finalized so near-identical skeletons still scatter.
[[nodiscard]] inline int pawn_corr_index(const Board& board) {
    std::uint64_t h = board.pieces(PieceType::PAWN, Color::WHITE).getBits();
    h ^= 0x9E3779B97F4A7C15ULL * (board.pieces(PieceType::PAWN, Color::BLACK).getBits() + 1ULL);
    h ^= h >> 30; h *= 0xBF58476D1CE4E5B9ULL; h ^= h >> 27;
    h *= 0x94D049BB133111EBULL; h ^= h >> 31;
    return static_cast<int>(h & (CORR_SIZE - 1));
}

// ---- Tunables ----------------------------------------------------------------
// Margins are in centipawns unless noted. SC_PARAM (tune.hpp) makes each a
// constexpr in a normal build and a UCI spin option in an SC_TUNE build, which is
// what the SPSA driver (tools/tune/spsa.py) plays; the range is the option's.
// kX[S], S the search mode: [0] normal play, given here; [1] SolverMode, solver_params.hpp; [2] DeepAnalysisMode,
// deep_params.hpp. S is the template argument of the search functions, so the choice costs nothing at run time.

// Root sweep: through this depth every legal root move is a PV line of its own (full window, no root reduction),
// so a move that only a full search shows to be winning is in the hash and the root order before the search
// narrows to the requested lines. Only those are reported. The threads share the moves out. 0 = off (normal play).
// The first is for a search on the clock; one without can afford the deeper sweep: 3-7 s at 8 threads, once.
SC_PARAM(kRootSweepDepth,    0,    0,    40)
SC_PARAM(kRootSweepInfinite, 0,    0,    40)
// SolverMode, `go infinite` (Worker::solve_infinite): a move takes over from the published line at a lower depth only
// by more than kSweepMargin; the time given to the other root moves in round r is kRoundMs * 2^r, r at most kRoundCap.
constexpr Value        kSweepMargin = 30;
constexpr std::int64_t kRoundMs     = 1000;
constexpr int          kRoundCap    = 6;
SC_PARAM(kIIRMinDepth,       4,    2,    10)     // reduce when no TT move at/above this depth
SC_PARAM(kRazorMaxDepth,     2,    1,    8)      // razoring applies at depth <= this
SC_PARAM(kRazorMargin,       295,  50,   800)    // per-depth margin below alpha
SC_PARAM(kRFPMaxDepth,       8,    3,    16)     // reverse futility max depth
SC_PARAM6(kRFPMargin, 90, 90, 90, 90, 90, 90, 20, 200)   // per-depth margin above beta (gated)
SC_PARAM(kRFPImproving,      71,   0,    200)    // margin given back when improving
SC_PARAM(kNMPMinDepth,       2,    1,    8)      // null move minimum depth
SC_PARAM6(kNMPBase, 3, 3, 3, 3, 3, 3, 1, 8)            // null move reduction: base (gated) ...
SC_PARAM(kNMPDepthDiv,       3,    2,    10)     // ... + depth / this ...
SC_PARAM(kNMPEvalDiv,        204,  50,   600)    // ... + min(3, (eval - beta) / this)
// Zugzwang (SolverMode): no null move with at most this many legal moves; from the verify depth on, a null-move
// cutoff must be confirmed by a search without null moves near the root of that search. 0 = off, both.
SC_PARAM(kNMPFewMoves,       0,    0,    64)
SC_PARAM(kNMPVerifyDepth,    0,    0,    64)
// A walled-in queen (walled_queens()) takes this many centipawns off its side's static eval (SolverMode). 0 = off.
SC_PARAM(kWalledQueen,       0,    0,    2500)
SC_PARAM(kProbCutMinDepth,   5,    3,    10)
SC_PARAM(kProbCutMargin,     197,  50,   500)    // beta + margin must be beaten by a capture
SC_PARAM(kSingularMinDepth,  7,    4,    14)     // >= 4 keeps depth - 1 + extension >= 1
SC_PARAM(kSingularBetaMul,   38,   4,    96)     // singular beta = tt value - depth * this / 16
SC_PARAM(kLmpBase,           7,    0,    12)     // quiet budget (base + d * d * mul / 16) / (2 - improving)
SC_PARAM6(kLmpMul, 19, 19, 19, 19, 19, 19, 4, 40)      // (gated)
SC_PARAM(kFutilityMaxDepth,  10,   3,    16)     // futility pruning of quiets
SC_PARAM(kFutilityBase,      103,  0,    300)
SC_PARAM6(kFutilityPerDepth, 116, 116, 116, 116, 116, 116, 30, 300)   // (gated)
SC_PARAM(kSeeGateMaxDepth,   8,    3,    14)     // SEE pruning applies at depth <= this
SC_PARAM(kSeeQuietMargin,    58,   10,   200)    // quiets must not lose more than this * depth
constexpr int kSeeNever = 10000;                 // a kSeeQuietMargin of this or more: quiets are not pruned by SEE
SC_PARAM(kSeeCaptureMargin,  173,  30,   400)    // captures likewise
SC_PARAM(kQsFutilityMargin,  194,  50,   500)    // qsearch delta-pruning cushion
SC_PARAM(kAspirationDelta,   15,   5,    80)     // initial aspiration half-window
// Late move reductions, in 1/1024 ply: the table is base/100 + log(d) log(m) / (div/100),
// then the per-move terms below are added and the sum truncated to whole plies.
SC_PARAM(kLmrBase,           70,   -50,  250)
SC_PARAM(kLmrDiv,            232,  120,  500)
SC_PARAM6(kLmrGate, 0, 0, 0, 0, 0, 0, -1024, 1024)     // LMR offset per gate cell, 1/1024 ply (gated)
SC_PARAM(kLmrNotImproving,   1046, 0,    3072)
SC_PARAM(kLmrCutNode,        1803, 0,    4096)
SC_PARAM(kLmrPvNode,         1050, 0,    3072)
SC_PARAM(kLmrGivesCheck,     965 , 0,    3072)
SC_PARAM(kLmrTactical,       1188, 0,    3072)   // captures and promotions
SC_PARAM(kLmrHistDiv,        6800, 2048, 32768)  // quiets: minus clamp(ordering score / this, -2, 2) plies
// History bonus min(mul * depth - sub, max); the malus is the bonus * scale / 1024.
SC_PARAM(kHistBonusMul,      189,  32,   400)
SC_PARAM(kHistBonusSub,      76,   0,    400)
SC_PARAM(kHistBonusMax,      1575, 400,  4000)
SC_PARAM(kHistMalusScale,    1162, 256,  2048)
// Correction-history step: (search - static) * depth * this / 1024, with / without a best move.
SC_PARAM(kCorrUpdBest,       99,   16,   320)
SC_PARAM(kCorrUpdNoBest,     146,  16,   480)

// ---- Effort-based time scaling (v1.4) ----
// In a clock game, an obvious move does not deserve the whole budget. The
// measure of "obvious" is where the search spent its nodes: `root_cost_`
// records what each root move consumed, and when the best move's share of that
// total is high the alternatives refuted themselves cheaply.
//
// This replaces a score-gap test (v0.6-v1.3), which could not work: non-best
// root moves are searched with a null window, so their fail-soft value is a
// bound that hugs alpha rather than a real score. The measured gap sat at 0cp
// for the median iteration and cleared 100cp about once in 2500, and then only
// where the alternatives hung a piece or more.
//
// Above kEffortOnsetPct the soft budget is trimmed linearly, reaching
// kEffortMaxCutPct at a share of 100%. Stability is still required, so eval
// noise on one iteration cannot cut the think short.
// Equal-position depth cap (v1.6.1): stop deepening a real-game search past this
// depth once the score is within kGameCapMargin of 0 and the best move has held
// for kGameCapStable iterations. Clock games only (use_clock gate).
// SC_GAME_DEPTH_CAP: the cap's depth, 0 = no cap (candidate A1: the rule predates the net and was never tested
// at long controls with it).
#ifndef SC_GAME_DEPTH_CAP
#define SC_GAME_DEPTH_CAP 30
#endif
constexpr Depth kGameDepthCap   = SC_GAME_DEPTH_CAP;
constexpr Value kGameCapMargin  = 75;   // "roughly equal" band (cp)
constexpr int   kGameCapStable  = 3;

constexpr Depth kEffortMinDepth  = 12;
constexpr int   kEffortStable    = 4;
constexpr int   kEffortOnsetPct  = 95;  // no trim at or below this share
constexpr int   kEffortMaxCutPct = 60;  // strongest trim, at a 100% share

// ---- Adaptive search width (v0.7) ----
// Rather than a binary mode switch, width adapts *continuously* to position
// character: when several root moves score close together the tree should be
// wide, and when one clearly dominates it should be deep. Concretely, shrink
// LMR reductions (widening the tree) in unclear positions and grow them on
// decisive mainlines. The main worker recomputes a width in [0, SC_BREADTH]
// after each iteration as the product of two fading signals —
//     gap closeness   (1 at best==2nd best root move .. 0 at >= 80cp apart)
//   x score closeness (1 at 0.00 .. 0 at |score| >= 200cp: decisive = narrow)
// — and every worker scales its pruning by it: LMR reductions shrink by
// width/256, LMP move budgets and futility margins grow by width/256. A width
// of 128 is "one full ply" of widening; 0 prunes bit-identically to v0.6.
// SC_BREADTH (the ceiling, i.e. the aggressiveness) is the sweepable knob.
#ifndef SC_BREADTH
#define SC_BREADTH 57  // max width; 0 disables. Sweep winner: 32..160 tested, peak at 64
#endif
SC_PARAM(kBreadthMax,        SC_BREADTH, 0, 192)
SC_PARAM(kBreadthGapRange,   77,   20,   200)    // gap signal fades to 0 here (cp)
SC_PARAM(kBreadthScoreRange, 205,  50,   500)    // score signal fades to 0 here (cp)
// The old third factor (middlegame-ness, "endings = deep") was DROPPED in 3.2:
// it forced width to 0 from ~Q+R each side on, so every endgame ran the
// narrowest tree — the strongest engines carry no material term in their
// reductions at all. See dev-notes/campaigns/search-3.2.
constexpr Depth kBreadthMinDepth   = 6;    // trust the root gap only from this iteration on

// Late-move-reduction table in 1/1024 ply, indexed [depth][move number]; log-shaped.
// Built at startup, and rebuilt when a tuning build changes kLmrBase or kLmrDiv.
using LmrTable = std::array<std::array<std::int16_t, 64>, 64>;
[[nodiscard]] LmrTable build_lmr(int S) {
    LmrTable t{};
    for (int d = 1; d < 64; ++d)
        for (int m = 1; m < 64; ++m)
            t[d][m] = static_cast<std::int16_t>(
                1024.0 * (kLmrBase[S] / 100.0 + std::log(d) * std::log(m) / (kLmrDiv[S] / 100.0)));
    return t;
}
#if SC_TUNE
LmrTable kLmr[3] = {build_lmr(0), build_lmr(1), build_lmr(2)};
const bool kLmr_hooked = (tune::on_change([] { for (const int S : {0, 1, 2}) kLmr[S] = build_lmr(S); }), true);
#else
const LmrTable kLmr[3] = {build_lmr(0), build_lmr(1), build_lmr(2)};   // [search mode]
#endif

// The gate cell of a node (SC_PARAM6): 2 x material band + eval band, from the men on the board and the node's
// static eval (VALUE_NONE in check: band 0).
constexpr int kGateEvalCp = 100;
[[nodiscard]] inline int gate_cell(const Board& board, Value static_eval) noexcept {
    const int men   = board.occ().count();
    const int mband = men >= 24 ? 2 : (men >= 12 ? 1 : 0);
    const int eband = static_eval != VALUE_NONE && (static_eval >= kGateEvalCp || static_eval <= -kGateEvalCp);
    return 2 * mband + eband;
}

// Convert a TT-stored mate or tablebase score (distance counted from the stored node) back to the
// root-relative form the search uses at `ply`. `r50c` is the position's halfmove clock: a result the
// 50-move rule voids before it can be reached is downgraded (see search.hpp): the stored value alone
// gives the distance from this node -- to the mate, or to the zeroing position whose probe gave the
// TB result -- so the result is unreachable when that distance exceeds 100 - r50c.
[[nodiscard]] Value tt_value_from(std::int16_t stored, int ply, int r50c) noexcept {
    Value v = stored;
    if (v >= VALUE_TB_WIN_IN_MAX_PLY) {
        const int dist = v >= VALUE_MATE_IN_MAX_PLY ? VALUE_MATE - v : VALUE_TB - v;
        if (dist > 100 - r50c) return VALUE_TB_WIN_IN_MAX_PLY - 1;
        return v - ply;
    }
    if (v <= VALUE_TB_LOSS_IN_MAX_PLY) {
        const int dist = v <= VALUE_MATED_IN_MAX_PLY ? VALUE_MATE + v : VALUE_TB + v;
        if (dist > 100 - r50c) return VALUE_TB_LOSS_IN_MAX_PLY + 1;
        return v + ply;
    }
    return v;
}

// Repetition draw. A position that already occurred inside the search tree (at or after the root) is
// a draw on its first recurrence: the side that could have deviated chose to repeat, so
// the cycle can be forced. A position whose earlier occurrences are only in the game history
// before the root still needs a genuine threefold (two prior occurrences): a single pre-root
// repeat is not a forced draw, the winning side just declines it, and scoring it 0.00 made a
// losing engine shuffle toward a "draw" it couldn't hold. The in-tree scan stops at a null move:
// a cycle through a pass is not a repetition, and no position before the pass can count.
[[nodiscard]] bool is_repetition_draw(const Board& board, const Stack* ss) noexcept {
    const Key key   = board.hash();
    const int limit = std::min(ss->ply, static_cast<int>(board.halfMoveClock()));
    for (int k = 1; k <= limit; ++k) {
        if ((ss - k)->current_move == Move(Move::NULL_MOVE)) return false;
        if (k % 2 == 0 && (ss - k)->key == key) return true;
    }
    // RD: the library rescans distances 2, 4, .. up to clock + 1 and needs two matches. With the
    // clock below the ply that window lies in the tree, where the loop above found none at the even
    // distances up to the clock: at most one match is left (distance clock + 1), so it is false.
    if (static_cast<int>(board.halfMoveClock()) < ss->ply) return false;
    return board.isRepetition(2);
}

// The child's TT key after `m`, for the prefetch only. ZA (x86): the library's inexact
// zobristAfter<false> (no en-passant / castling-rights terms) -- on the moves where it differs the
// prefetch fetches another cluster, which cannot change any result.
[[nodiscard]] Key child_key(const Board& board, Move m) noexcept { return board.zobristAfter<!SC_NPS_ZA>(m); }

// A node whose halfmove clock has reached 100 is a 50-move draw, unless the move that reached it
// gave checkmate: mate takes precedence over the 50-move rule, so that node is mated.
[[nodiscard]] Value fifty_move_value(const Board& board, int ply) noexcept {
    if (board.inCheck() && !chess::movegen::anylegalmoves(board)) return mated_in(ply);
    return VALUE_DRAW;
}

[[nodiscard]] bool bound_covers(Bound b, Value v, Value threshold) noexcept {
    // Does bound `b` on value `v` prove v >= / <= threshold as appropriate?
    return static_cast<int>(b) &
           static_cast<int>(v >= threshold ? Bound::LOWER : Bound::UPPER);
}

// Is c's queen on sq shut in for good? Every square it can reach costs it (a pawn, a minor, a rook or an unopposed
// king takes back), and of its own men only blocked pawns stand next to it on its lines, so none can step aside. The
// network still counts such a queen as a whole one.
[[nodiscard]] bool walled_in(const Board& board, chess::Square sq, Color c) {
    using at          = chess::attacks;
    const Color    e  = ~c;
    const Bitboard us = board.us(c), all = board.occ();
    const Bitboard reach = at::queen(sq, all);
    // Own men on its lines: pawns with a man in front and nothing to take.
    Bitboard own = reach & us;
    if (!(own & ~board.pieces(PieceType::PAWN, c)).empty()) return false;
    const int up = c == Color::WHITE ? 8 : -8;
    while (!own.empty()) {
        const chess::Square p(static_cast<int>(own.pop()));
        if (!(all & Bitboard::fromSquare(chess::Square(p.index() + up)))) return false;
        if (!(at::pawn(c, p) & board.us(e)).empty()) return false;
    }
    const Bitboard empty = all ^ Bitboard::fromSquare(sq);   // the board once the queen has left
    const Bitboard diag = board.pieces(PieceType::BISHOP, e), line = board.pieces(PieceType::ROOK, e);
    Bitboard       to   = reach & ~us;
    if ((to & (board.pieces(PieceType::ROOK, e) | board.pieces(PieceType::QUEEN, e))).empty() == false) return false;
    while (!to.empty()) {
        const chess::Square t(static_cast<int>(to.pop()));
        if (!(at::pawn(c, t) & board.pieces(PieceType::PAWN, e)).empty()) continue;
        if (!(at::knight(t) & board.pieces(PieceType::KNIGHT, e)).empty()) continue;
        if (!(at::bishop(t, empty) & diag).empty()) continue;
        if (!(at::rook(t, empty) & line).empty()) continue;
        if ((at::king(t) & board.pieces(PieceType::KING, e)).empty()) return false;
        // Only the king guards it: it may take there unless one of c's other men covers the square.
        const Bitboard cover = (at::pawn(e, t) & board.pieces(PieceType::PAWN, c)) |
                               (at::knight(t) & board.pieces(PieceType::KNIGHT, c)) |
                               (at::king(t) & board.pieces(PieceType::KING, c)) |
                               (at::bishop(t, empty) & board.pieces(PieceType::BISHOP, c)) |
                               (at::rook(t, empty) & board.pieces(PieceType::ROOK, c));
        if (!cover.empty()) return false;
    }
    return true;
}

// Walled-in queens, the opponent's minus our own (side to move's view).
[[nodiscard]] int walled_queens(const Board& board) {
    int n = 0;
    for (const Color c : {Color(Color::WHITE), Color(Color::BLACK)}) {
        Bitboard q = board.pieces(PieceType::QUEEN, c);
        while (!q.empty())
            if (walled_in(board, chess::Square(static_cast<int>(q.pop())), c)) n += c == board.sideToMove() ? -1 : 1;
    }
    return n;
}

[[nodiscard]] bool few_legal_moves(const Board& board, int limit) {
    if (limit == 0) return false;
    chess::Movelist moves;
    chess::movegen::legalmoves(moves, board);
    return static_cast<int>(moves.size()) <= limit;
}

[[nodiscard]] bool has_non_pawn_material(const Board& board, Color stm) noexcept {
    return !(board.pieces(PieceType::KNIGHT, stm) | board.pieces(PieceType::BISHOP, stm) |
             board.pieces(PieceType::ROOK, stm) | board.pieces(PieceType::QUEEN, stm))
                .empty();
}

[[nodiscard]] bool is_quiet(const Board& board, Move m) noexcept {
    return !board.isCapture(m) && m.typeOf() != Move::PROMOTION;
}

}  // namespace

// ---- Pool lifecycle -------------------------------------------------------------

Search::~Search() {
    stop();
    wait();
#if SC_SEARCH_POOL
    pool_shutdown();
#endif
}

void Search::set_threads(int n) {
    stop();
    wait();
#if SC_SEARCH_POOL
    pool_shutdown();  // retire the old pool before resizing
#endif

    n = std::clamp(n, 1, kMaxThreads);
    workers_.clear();
    workers_.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) workers_.push_back(std::make_unique<Worker>(*this, i));
    nnue::eval_cache_resize(n);
#if SC_SEARCH_POOL
    pool_spawn();     // one long-lived thread per worker, parked on the start CV
#endif
}

void Search::start(const Board& root, const SearchLimits& limits) {
    stop();
    wait();

    root_       = root;
    limits_     = limits;
    // Game ply (0-based plies from the start), so the time manager can spend
    // less early and more in the middlegame.
    const int game_ply = 2 * (static_cast<int>(root.fullMoveNumber()) - 1) +
                         (root.sideToMove() == Color::BLACK ? 1 : 0);
    budget_     = compute_budget(limits, root.sideToMove(), game_ply);
    start_time_.store(now(), std::memory_order_relaxed);  // published by the release stores below

    sweep_.reset();
    for (auto& w : workers_) w->new_search();
    tt_.new_search();
    syzygy::reset_hits();

    width_.store(0, std::memory_order_relaxed);  // every search opens at full depth-focus
    pondering_.store(limits.ponder, std::memory_order_release);  // search free until ponderhit
    stop_.store(false, std::memory_order_release);
#if SC_STOP_D1
    stop_req_.store(false, std::memory_order_release);
#endif
    searching_.store(true, std::memory_order_release);

#if !SC_SEARCH_POOL
    threads_.reserve(workers_.size());   // pre-F1: one fresh std::thread per worker per `go`
    for (auto& w : workers_)
        threads_.push_back(std::make_unique<SearchThread>([worker = w.get()] { worker->think(); }));
#else
    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        pool_active_ = static_cast<int>(workers_.size());
        std::fill(pool_go_.begin(), pool_go_.end(), static_cast<char>(1));
    }
    pool_start_cv_.notify_all();   // release the parked pool; wait() blocks on completion
#endif
}

#if SC_STOP_D1
void Search::stop() { stop_req_.store(true, std::memory_order_release); }
#else
void Search::stop() { stop_.store(true, std::memory_order_release); }
#endif

void Search::ponderhit() {
    // Pondering ran on the opponent's clock (free). The engine's own clock only
    // starts now, so reset the reference point: the move budget is measured from
    // ponderhit, giving a full allocation of clean, completed iterations (the
    // warm TT from pondering carries over, so it starts deep). Set the time
    // before clearing the flag (release; readers load the flag with acquire) so
    // a racing should_stop() never sees the old one. A ponderhit that arrives
    // when no ponder search is running changes nothing: resetting a normal
    // search's clock would make it overspend.
    if (!pondering_.load(std::memory_order_acquire)) return;
    start_time_.store(now(), std::memory_order_relaxed);
    pondering_.store(false, std::memory_order_release);
}

void Search::wait() {
#if !SC_SEARCH_POOL
    for (auto& t : threads_) t->join();
    threads_.clear();
#else
    std::unique_lock<std::mutex> lk(pool_mu_);
    pool_done_cv_.wait(lk, [this] { return pool_active_ == 0; });
#endif
}

#if SC_GEN_INLINE
void Search::run(const Board& root, const SearchLimits& limits) {
    if (workers_.size() != 1) {
        start(root, limits);
        wait();
        return;
    }
    stop();
    wait();
    // start()'s setup, then the one worker's think() on this thread.
    root_   = root;
    limits_ = limits;
    const int game_ply = 2 * (static_cast<int>(root.fullMoveNumber()) - 1) +
                         (root.sideToMove() == Color::BLACK ? 1 : 0);
    budget_ = compute_budget(limits, root.sideToMove(), game_ply);
    start_time_.store(now(), std::memory_order_relaxed);
    sweep_.reset();
    workers_[0]->new_search();
    tt_.new_search();
    syzygy::reset_hits();
    width_.store(0, std::memory_order_relaxed);
    pondering_.store(limits.ponder, std::memory_order_release);
    stop_.store(false, std::memory_order_release);
#if SC_STOP_D1
    stop_req_.store(false, std::memory_order_release);
#endif
    searching_.store(true, std::memory_order_release);
    workers_[0]->think();
}
#endif

void Search::pool_spawn() {
    pool_quit_   = false;
    pool_active_ = 0;
    pool_go_.assign(workers_.size(), static_cast<char>(0));
    threads_.reserve(workers_.size());
    for (std::size_t i = 0; i < workers_.size(); ++i)
        threads_.push_back(std::make_unique<SearchThread>([this, i] { pool_loop(static_cast<int>(i)); }));
}

void Search::pool_shutdown() noexcept {
    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        pool_quit_ = true;
    }
    pool_start_cv_.notify_all();
    for (auto& th : threads_) th->join();
    threads_.clear();
}

void Search::pool_loop(int id) {
    const std::size_t k = static_cast<std::size_t>(id);
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(pool_mu_);
            pool_start_cv_.wait(lk, [this, k] { return pool_go_[k] != 0 || pool_quit_; });
            if (pool_quit_) return;
            pool_go_[k] = 0;
        }
        workers_[k]->think();
        {
            std::lock_guard<std::mutex> lk(pool_mu_);
            if (--pool_active_ == 0) pool_done_cv_.notify_all();
        }
    }
}

void Search::set_mode(SearchMode mode) {
    stop();
    wait();
    mode_ = mode;
}

void Search::new_game() {
    stop();
    wait();
    for (auto& w : workers_) w->history_.clear();
    nnue::eval_cache_clear();
}

std::uint64_t Search::total_nodes() const {
    std::uint64_t n = 0;
    for (const auto& w : workers_) n += w->nodes_.load(std::memory_order_relaxed);
    return n;
}

// ---- Worker lifecycle -------------------------------------------------------------

void Worker::new_search() {
    nodes_.store(0, std::memory_order_relaxed);
    seldepth_    = 0;
    completed_   = 0;
    best_move_   = Move(Move::NO_MOVE);
    ponder_move_ = Move(Move::NO_MOVE);
    root_second_ = -VALUE_INFINITE;
    root_n_      = 0;
    pv_idx_       = 0;
    multipv_      = 1;
    only_         = Move(Move::NO_MOVE);
    null_min_ply_ = 0;
    pv_len_.fill(0);
}

bool Worker::should_stop() {
    if (pool_.stop_.load(std::memory_order_relaxed)) return true;

    // Always let the first iteration finish so we can return a real move.
    if (completed_ < 1) return false;

    if ((nodes_.load(std::memory_order_relaxed) & 1023) == 0) return poll_limits();
    return false;
}

// The checks themselves; also run by a main worker that waits instead of searching (root sweep).
bool Worker::poll_limits() {
    // Only the main worker enforces the shared limits; helpers run until
    // it raises the stop flag.
    if (id_ != 0) return false;
#if SC_STOP_D1
    if (pool_.stop_req_.load(std::memory_order_relaxed)) {
        pool_.stop_.store(true, std::memory_order_relaxed);
        return true;
    }
#endif

    if (pool_.limits_.nodes && pool_.total_nodes() >= pool_.limits_.nodes) {
        pool_.stop_.store(true, std::memory_order_relaxed);
        return true;
    }
    if (pool_.budget_.use_clock && !pool_.pondering_.load(std::memory_order_acquire) &&
        elapsed_ms(pool_.start_time_.load(std::memory_order_relaxed)) >= pool_.budget_.hard_ms) {
        pool_.stop_.store(true, std::memory_order_relaxed);
        return true;
    }
    // The end of a timed part of solve_infinite().
    if (const std::int64_t cut = pool_.sweep_.cut_ms.load(std::memory_order_relaxed);
        cut > 0 && elapsed_ms(pool_.start_time_.load(std::memory_order_relaxed)) >= cut) {
        pool_.stop_.store(true, std::memory_order_relaxed);
        return true;
    }
    return false;
}

// ---- Quiescence ----------------------------------------------------------------

template <int S>
Value Worker::qsearch(Board& board, Stack* ss, Value alpha, Value beta) {
    const bool pv_node = beta - alpha > 1;

    pv_len_[ss->ply] = 0;

    if (should_stop()) return VALUE_ZERO;

    ss->key = board.hash();
    if (is_repetition_draw(board, ss) || board.isInsufficientMaterial()) return VALUE_DRAW;
    if (board.isHalfMoveDraw()) return fifty_move_value(board, ss->ply);

    const bool in_check = board.inCheck();
    if (ss->ply >= MAX_PLY) return in_check ? VALUE_DRAW : nnue::evaluate(*nn_, board);

    // N1 (NPS 3.6): only this worker writes its counter, so a relaxed load + store is the same
    // count without an atomic read-modify-write per node; readers still see a relaxed value.
    nodes_.store(nodes_.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
    seldepth_ = std::max(seldepth_, ss->ply);

    (ss + 1)->ply = ss->ply + 1;

    // TT probe: qsearch entries are stored at depth 0, so any hit qualifies.
    const Key     key   = board.hash();
    const TTProbe probe = pool_.tt_.probe(key);
    Move          tt_move  = Move(Move::NO_MOVE);
    Value         tt_value = VALUE_NONE;
    Value         tt_eval  = VALUE_NONE;
    Bound         tt_bound = Bound::NONE;
    if (probe.hit) {
        tt_move  = Move(probe.entry->move16);
        tt_value = tt_value_from(probe.entry->value, ss->ply, static_cast<int>(board.halfMoveClock()));
        tt_eval  = probe.entry->eval;
        tt_bound = probe.entry->bound();

        if (!pv_node && bound_covers(tt_bound, tt_value, beta)) return tt_value;
    }

    // Stand pat: when not in check the side to move may simply decline to
    // continue the tactical sequence.
    Value best, raw_eval = VALUE_NONE, futility_base = -VALUE_INFINITE;
    if (in_check) {
        best = -VALUE_INFINITE;
    } else {
        if (probe.hit && tt_eval != VALUE_NONE) {
            raw_eval = tt_eval;  // reuse the stored static eval as-is (already damped when written)
        } else {
            raw_eval = nnue::evaluate(*nn_, board);
            if (S && kWalledQueen[S]) raw_eval += walled_queens(board) * kWalledQueen[S];
            raw_eval -= raw_eval * static_cast<int>(board.halfMoveClock()) / 199;   // 50-move damping
        }
        best     = raw_eval;
        // A TT value with the right bound is a tighter estimate than raw eval.
        if (probe.hit && tt_value != VALUE_NONE && bound_covers(tt_bound, tt_value, best))
            best = tt_value;

        if (best >= beta) return best;
        if (best > alpha) alpha = best;

        futility_base = best + kQsFutilityMargin[S];
    }
    ss->static_eval = raw_eval;

    OrderingContext ctx;
    ctx.tt_move     = tt_move;
    ctx.stm         = static_cast<int>(board.sideToMove());
    ctx.prev1_piece = (ss - 1)->moved_piece;
    ctx.prev1_to    = (ss - 1)->moved_to;
    ctx.prev2_piece = (ss - 2)->moved_piece;
    ctx.prev2_to    = (ss - 2)->moved_to;

    MovePicker picker(board, history_, ctx, /*captures_only=*/!in_check);

    Move best_move  = Move(Move::NO_MOVE);
    int  move_count = 0;
    Move m;
    while ((m = picker.next(false)) != Move(Move::NO_MOVE)) {
        ++move_count;

        if (best > VALUE_MATED_IN_MAX_PLY) {
            if (!in_check) {
                // Delta pruning: even capturing this victim for free can't
                // reach alpha, so don't bother searching it.
                if (m.typeOf() != Move::PROMOTION &&
                    futility_base + see::value(board.getCapturing<PieceType>(m)) <= alpha) {
                    best = std::max(best,
                                    futility_base + see::value(board.getCapturing<PieceType>(m)));
                    continue;
                }
                // Losing captures are almost never the refutation at the horizon.
                // The picker already evaluated see_ge(m, 0) for the captures it scored; only the
                // TT move / promotions (verdict 0) still pay for the SEE here.
#if defined(__ARM_NEON)
                if (!see::see_ge(board, m, 0)) continue;   // pre-E3: SEE recomputed here
#else
                {
                    const int ks = picker.last_see();
                    if (ks < 0 || (ks == 0 && !see::see_ge(board, m, 0))) continue;
                }
#endif
            } else if (move_count > 2 && is_quiet(board, m)) {
                // Cap the quiet-evasion explosion once a non-mating line exists.
                break;
            }
        }

        ss->current_move = m;
        ss->moved_piece  = static_cast<int>(board.at(m.from()));
        ss->moved_to     = m.to().index();

        // D3: prefetch the child's TT cluster BEFORE the NNUE update so the accumulator
        // work hides the miss (issued after makeMove it led the probe by only a few ns).
        // child_key() is the child's key (inexact on en-passant / castling-rights moves:
        // ZA); a prefetch cannot change any result.
        const Key ck = child_key(board, m);
        pool_.tt_.prefetch(ck);
        nnue::prefetch_eval(ck);   // the same for its eval-cache slot
        nnue::acc_make(*nn_, board, m);
        board.makeMove(m);
        const Value score = -qsearch<S>(board, ss + 1, -beta, -alpha);
        board.unmakeMove(m);
        nnue::acc_unmake(*nn_);

        if (pool_.stop_.load(std::memory_order_relaxed)) return VALUE_ZERO;

        if (score > best) {
            best = score;
            if (score > alpha) {
                best_move = m;
                if (score >= beta) break;
                alpha = score;
            }
        }
    }

    if (in_check && move_count == 0) return mated_in(ss->ply);

    pool_.tt_.store(key, best, raw_eval, best >= beta ? Bound::LOWER : Bound::UPPER, 0,
                    best_move, ss->ply, pv_node);
    return best;
}

// ---- Main search ----------------------------------------------------------------

template <int S>
Value Worker::negamax(Board& board, Stack* ss, Depth depth, Value alpha, Value beta,
                      bool cut_node) {
    const bool pv_node = beta - alpha > 1;
    const bool root    = ss->ply == 0;

    pv_len_[ss->ply] = 0;

    if (depth <= 0) return qsearch<S>(board, ss, alpha, beta);

    if (should_stop()) return VALUE_ZERO;

    ss->key = board.hash();
    if (!root) {
        if (is_repetition_draw(board, ss) || board.isInsufficientMaterial()) return VALUE_DRAW;
        if (board.isHalfMoveDraw()) return fifty_move_value(board, ss->ply);
        if (ss->ply >= MAX_PLY) return board.inCheck() ? VALUE_DRAW : nnue::evaluate(*nn_, board);

        // Mate distance pruning: the window can't contain mates longer than
        // one we've already proven from the root.
        alpha = std::max(alpha, mated_in(ss->ply));
        beta  = std::min(beta, mate_in(ss->ply + 1));
        if (alpha >= beta) return alpha;
    }

    // N1 (NPS 3.6): only this worker writes its counter, so a relaxed load + store is the same
    // count without an atomic read-modify-write per node; readers still see a relaxed value.
    nodes_.store(nodes_.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
    seldepth_ = std::max(seldepth_, ss->ply);

    const bool in_check = board.inCheck();
    const Move excluded = ss->excluded;

    (ss + 1)->ply        = ss->ply + 1;
    (ss + 1)->excluded   = Move(Move::NO_MOVE);
    (ss + 2)->killers[0] = (ss + 2)->killers[1] = Move(Move::NO_MOVE);

    // ---- Transposition table ----
    // In a singular verification search the stored entry describes the node
    // *with* the excluded move available, so it must not be consulted at all.
    const Key     key   = board.hash();
    const TTProbe probe = (excluded != Move(Move::NO_MOVE)) ? TTProbe{} : pool_.tt_.probe(key);

    Move  tt_move  = Move(Move::NO_MOVE);
    Value tt_value = VALUE_NONE;
    Value tt_eval  = VALUE_NONE;
    Depth tt_depth = 0;
    Bound tt_bound = Bound::NONE;
    if (probe.hit) {
        tt_move  = Move(probe.entry->move16);
        tt_value = tt_value_from(probe.entry->value, ss->ply, static_cast<int>(board.halfMoveClock()));
        tt_eval  = probe.entry->eval;
        tt_depth = probe.entry->depth;
        tt_bound = probe.entry->bound();

        if (!pv_node && tt_depth >= depth && bound_covers(tt_bound, tt_value, beta))
            return tt_value;
    }

    // ---- Syzygy tablebase probe ----
    // A small, quiet node (few enough men, no castling rights, halfmove clock 0)
    // has an exact WDL verdict; a hit is a cutoff. Entirely inert unless tables
    // are loaded (probe_limit() == 0 disables the gate). Skipped in check and in a
    // singular verification search. The score is not cached in the TT: it is
    // ply-encoded for this node, and re-probing on a transposition is cheap.
    if constexpr (SC_SYZYGY) {
        // E5: with no tables probe_limit() is 0, so test it FIRST and skip the popcount
        // and the probe-depth read on every node (pure operands, identical outcome).
        const int tb_limit = syzygy::probe_limit();
        if (tb_limit > 0 && !root && !in_check && excluded == Move(Move::NO_MOVE) &&
            depth >= syzygy::probe_depth() &&
            static_cast<int>(board.occ().count()) <= tb_limit) {
            if (const std::optional<Value> tb = syzygy::probe_wdl(board, ss->ply); tb)
                return *tb;
        }
    }

    // ---- Static evaluation ----
    const int stm      = static_cast<int>(board.sideToMove());
    // E9a: both readers of corr_idx (the eval correction below and the tail update)
    // sit behind !in_check, so skip the splitmix hash on in-check nodes.
#if defined(__ARM_NEON)
    const int corr_idx = pawn_corr_index(board);   // pre-E9a: hashed on in-check nodes too
#else
    const int corr_idx = in_check ? 0 : pawn_corr_index(board);
#endif
    Value raw_eval = VALUE_NONE;  // pure static eval — this is what goes into the TT
    Value eval     = VALUE_NONE;  // corrected + possibly TT-sharpened — drives pruning
    if (!in_check) {
        if (probe.hit && tt_eval != VALUE_NONE) {
            raw_eval = tt_eval;  // reuse the stored static eval as-is (already damped when written)
        } else {
            raw_eval = nnue::evaluate(*nn_, board);
            if (S && kWalledQueen[S]) raw_eval += walled_queens(board) * kWalledQueen[S];
            raw_eval -= raw_eval * static_cast<int>(board.halfMoveClock()) / 199;   // 50-move damping
        }
        // Fold in the learned per-pawn-structure correction. The corrected value
        // is what `improving` and the pruning heuristics see, and what the update
        // at the node's tail measures its residual against — a feedback loop that
        // self-limits as the bias is absorbed. The raw eval still goes to the TT,
        // so a later probe re-derives the correction from the current tables.
        const int corr = history_.corr_pawn[stm][corr_idx] / CORR_GRAIN;
        eval = static_cast<Value>(std::clamp(raw_eval + corr, -(VALUE_MATE_IN_MAX_PLY - 1),
                                             VALUE_MATE_IN_MAX_PLY - 1));
        ss->static_eval = eval;
        if (probe.hit && tt_value != VALUE_NONE && bound_covers(tt_bound, tt_value, eval))
            eval = tt_value;
    } else {
        ss->static_eval = VALUE_NONE;
    }
    // Razoring's qsearch and the singular verification search run on this same stack slot;
    // both put this value back afterwards.
    const Value eval_slot = ss->static_eval;
    const int   cell      = gate_cell(board, eval_slot);   // SPSA 4 gates: material band x eval band

    // Is the static eval better than two plies ago? Loosens pruning when our
    // position is trending up, tightens it when trending down.
    const bool improving = !in_check && (ss - 2)->static_eval != VALUE_NONE &&
                           ss->static_eval > (ss - 2)->static_eval;

    // ---- Pass-eval tension ----
    // T = raw static eval minus our static eval if we had to pass. Net-internal on purpose:
    // raw_eval (fresh, or the TT's stored raw eval of this same position), not the corrected
    // eval; never in check (the passed position would be illegal). tn = excess over the quiet
    // baseline, capped. Costs pairwise + L1 + body (no accumulator work), so it is computed LAZILY,
    // at most once per node, by the correction-history update that reads it. Gate: the node's
    // depth >= PassMinDepth.
    Value tension      = VALUE_NONE;
    int   tn           = 0;
    bool  tension_done = false;
    auto need_tension = [&]() {
        if (tension_done) return;
        tension_done = true;
        if (in_check || depth < pass_[PASS_MIN_DEPTH]) return;
        tension = raw_eval - nnue::evaluate_pass(*nn_, board);
        tn      = std::clamp<int>(tension - pass_[PASS_TAU], 0, pass_[PASS_CAP]);
    };

    // ---- Internal iterative reduction ----
    // No TT move at a node that matters means the previous search of this node
    // was shallow or absent; a reduced search will populate one cheaply.
    if (!in_check && depth >= kIIRMinDepth[S] && tt_move == Move(Move::NO_MOVE) && !(S && root) &&
        (pv_node || cut_node))
        --depth;

    if (!pv_node && !in_check && excluded == Move(Move::NO_MOVE)) {
        // ---- Razoring ----
        // Hopelessly below alpha at low depth: verify with qsearch and give up.
        if (depth <= kRazorMaxDepth[S] && eval + kRazorMargin[S] * depth < alpha) {
            // qsearch runs on this node's own stack slot and overwrites static_eval
            // with its raw eval; restore the corrected one the rest of the node reads.
            const Value v = qsearch<S>(board, ss, alpha - 1, alpha);
            ss->static_eval = eval_slot;
            if (pool_.stop_.load(std::memory_order_relaxed)) return VALUE_ZERO;
            if (v < alpha && !is_mate_score(v)) return v;
        }

        // ---- Reverse futility pruning (static null move) ----
        // So far above beta that a real search is a formality.
        if (depth <= kRFPMaxDepth[S] && !is_mate_score(eval) &&
            eval - kRFPMargin[S][cell] * depth + kRFPImproving[S] * improving >= beta)
            return (eval + beta) / 2;

        // ---- Null move pruning ----
        // Hand the opponent a free move; if we still beat beta the position is
        // almost certainly a cutoff. Disabled without non-pawn material
        // (zugzwang) and never twice in a row.
        if (depth >= kNMPMinDepth[S] && eval >= beta &&
            (ss - 1)->current_move != Move(Move::NULL_MOVE) &&
            has_non_pawn_material(board, board.sideToMove()) &&
            (!S || (ss->ply >= null_min_ply_ && !few_legal_moves(board, kNMPFewMoves[S])))) {
            const Depth R = kNMPBase[S][cell] + depth / kNMPDepthDiv[S] + std::min(3, (eval - beta) / kNMPEvalDiv[S]);

            ss->current_move = Move(Move::NULL_MOVE);
            ss->moved_piece  = 12;
            ss->moved_to     = 0;

            pool_.tt_.prefetch(board.zobristAfter(Move(Move::NULL_MOVE)));  // D3b: null child
            nnue::acc_make_null(*nn_);
            board.makeNullMove();
            const Value v = -negamax<S>(board, ss + 1, depth - R, -beta, -beta + 1, !cut_node);
            board.unmakeNullMove();
            nnue::acc_unmake_null(*nn_);

            if (pool_.stop_.load(std::memory_order_relaxed)) return VALUE_ZERO;
            // Never return unproven mate scores from a null search.
            if (v >= beta) {
                const Value cut = is_mate_score(v) ? beta : v;
                if (!S || kNMPVerifyDepth[S] == 0 || depth < kNMPVerifyDepth[S] || null_min_ply_ > 0) return cut;
                const Depth vd = std::max<Depth>(1, depth - R);
                null_min_ply_  = ss->ply + std::max(1, 3 * vd / 4);
                const Value u  = negamax<S>(board, ss, vd, beta - 1, beta, false);
                null_min_ply_  = 0;
                ss->static_eval = eval_slot;  // the verification search reuses this slot
                if (pool_.stop_.load(std::memory_order_relaxed)) return VALUE_ZERO;
                if (u >= beta) return cut;
            }
        }

        // ---- ProbCut ----
        // If a good capture beats beta by a wide margin at reduced depth, the
        // full-depth search will almost certainly beat beta too.
        const Value probcut_beta = beta + kProbCutMargin[S];
        if (depth >= kProbCutMinDepth[S] && !is_mate_score(beta) &&
            !(probe.hit && tt_depth >= depth - 3 && tt_value < probcut_beta)) {
            OrderingContext pc_ctx;
            pc_ctx.tt_move = tt_move;
            pc_ctx.stm     = static_cast<int>(board.sideToMove());

            MovePicker pc_picker(board, history_, pc_ctx, /*captures_only=*/true);
            Move       pm;
            while ((pm = pc_picker.next(true)) != Move(Move::NO_MOVE)) {
                // Only captures that win enough material to plausibly clear the bar.
                if (!see::see_ge(board, pm, probcut_beta - ss->static_eval)) continue;

                ss->current_move = pm;
                ss->moved_piece  = static_cast<int>(board.at(pm.from()));
                ss->moved_to     = pm.to().index();

                pool_.tt_.prefetch(child_key(board, pm));
                nnue::acc_make(*nn_, board, pm);
                board.makeMove(pm);
                Value v = -qsearch<S>(board, ss + 1, -probcut_beta, -probcut_beta + 1);
                if (v >= probcut_beta && !pool_.stop_.load(std::memory_order_relaxed))
                    v = -negamax<S>(board, ss + 1, depth - 4, -probcut_beta, -probcut_beta + 1,
                                 !cut_node);
                board.unmakeMove(pm);
                nnue::acc_unmake(*nn_);

                if (pool_.stop_.load(std::memory_order_relaxed)) return VALUE_ZERO;
                if (v >= probcut_beta) {
                    pool_.tt_.store(key, v, raw_eval, Bound::LOWER, depth - 3, pm, ss->ply, pv_node);
                    return v;
                }
            }
        }
    }

    // ---- Move loop ----
    OrderingContext ctx;
    ctx.tt_move     = tt_move;
    // MultiPV: search the current PV line's move first. Line 0 keeps the TT-probe
    // move, so the default search orders exactly as before.
    if (root && (S || pv_idx_ > 0))
        ctx.tt_move = S && only_ != Move(Move::NO_MOVE) ? only_ : root_moves_[static_cast<std::size_t>(pv_idx_)].move;
    ctx.killer0     = ss->killers[0];
    ctx.killer1     = ss->killers[1];
    ctx.stm         = static_cast<int>(board.sideToMove());
    ctx.prev1_piece = (ss - 1)->moved_piece;
    ctx.prev1_to    = (ss - 1)->moved_to;
    ctx.prev2_piece = (ss - 2)->moved_piece;
    ctx.prev2_to    = (ss - 2)->moved_to;
    if (ctx.prev1_piece < 12) ctx.counter = history_.counter[ctx.prev1_piece][ctx.prev1_to];

    MovePicker picker(board, history_, ctx, /*captures_only=*/false);

    Value best        = -VALUE_INFINITE;
    Move  best_move   = Move(Move::NO_MOVE);
    int   move_count  = 0;
    bool  skip_quiets = false;

    // MultiPV: only the first line resets these -- a later line's root search must not
    // wipe line 0's second-best and effort shares, which the time manager reads afterwards.
    if (root && pv_idx_ == 0) root_second_ = -VALUE_INFINITE;  // reset per-iteration 2nd-best tracker
    if (root && pv_idx_ == 0) root_n_      = 0;                // reset per-iteration effort tracker

    // Moves actually searched, for history maluses after a cutoff.
    Move tried_quiets[64];
    Move tried_caps[32];
    int  n_quiets = 0, n_caps = 0;

    // Per-move pruning bounds: they depend only on depth, improving and width_, which stay fixed
    // across this node's move loop, so they are computed once. (2 - improving) is 1 or 2: the
    // halving is the same integer division, without a runtime idiv per quiet move.
    int lmp_limit = kLmpBase[S] + kLmpMul[S][cell] * depth * depth / 16;
    if (!improving) lmp_limit /= 2;
    lmp_limit += lmp_limit * width_ / 256;
    int fut_margin = kFutilityBase[S] + kFutilityPerDepth[S][cell] * depth;
    fut_margin += fut_margin * width_ / 256;

    Move m;
    while ((m = picker.next(skip_quiets)) != Move(Move::NO_MOVE)) {
        if (m == excluded) continue;

        // MultiPV: at the root skip the PV lines already found this iteration, before
        // they can count toward move_count.
        if (root && pv_idx_ > 0 && !(S && only_ != Move(Move::NO_MOVE))) {
            bool searched = false;
            for (int k = 0; k < pv_idx_; ++k)
                if (root_moves_[static_cast<std::size_t>(k)].move == m) { searched = true; break; }
            if (searched) continue;
        }
        if (S && root && only_ != Move(Move::NO_MOVE) && m != only_) continue;   // a line of the root sweep
        // `go searchmoves`: the root searches only the listed moves.
        if (root && root_restricted_ &&
            std::find(root_moves_.begin(), root_moves_.end(), m) == root_moves_.end())
            continue;

        const bool quiet       = is_quiet(board, m);
        const bool capture     = board.isCapture(m);
        // E4: givesCheck is a magic-lookup predicate computed for EVERY move here, but only
        // quiets read it before pruning (futility) and only surviving moves read it at LMR.
        // Memoise it and evaluate it lazily, so moves pruned by LMP/SEE never pay for it.
        int  gives_check_memo = -1;
        auto gives_check      = [&]() -> bool {
            if (gives_check_memo < 0)
                gives_check_memo = (board.givesCheck(m) != chess::CheckType::NO_CHECK) ? 1 : 0;
            return gives_check_memo != 0;
        };

        ++move_count;

        // ---- Per-move pruning (only once a real best exists) ----
        if (!root && best > VALUE_MATED_IN_MAX_PLY) {
            if (quiet) {
                // Late move pruning: past this move count, quiets are noise.
                // Width admits proportionally more quiets before cutting off.
                if (move_count >= lmp_limit) skip_quiets = true;

                // Futility: static eval so far below alpha that a quiet move
                // has no realistic chance of raising it. Width demands a
                // proportionally deeper deficit before giving up on quiets.
                if (!in_check && depth <= kFutilityMaxDepth[S] &&
                    ss->static_eval + fut_margin <= alpha && !gives_check())
                    skip_quiets = true;

                if (skip_quiets) continue;

                // SEE: skip quiets that lose material badly (walking into a pawn).
                if (depth <= kSeeGateMaxDepth[S] && kSeeQuietMargin[S] < kSeeNever &&
                    !see::see_ge(board, m, -kSeeQuietMargin[S] * depth))
                    continue;
            } else {
                // SEE: skip clearly losing captures at shallow depth.
                // A capture the picker classified good (see_ge(m, 0) held) trivially passes any
                // threshold <= 0 -- see_ge is monotone in the threshold -- so only bad or
                // unclassified captures pay for this SEE.
#if defined(__ARM_NEON)
                if (depth <= kSeeGateMaxDepth[S] &&
#else
                if (depth <= kSeeGateMaxDepth[S] && picker.last_see() <= 0 &&
#endif
                    !see::see_ge(board, m, -kSeeCaptureMargin[S] * depth))
                    continue;
            }
        }

        // ---- Singular extension ----
        // If the TT move is far better than everything else (proved by a
        // reduced search that excludes it), extend it; if even the rest of the
        // moves beat beta, the node is a multicut fail-high.
        Depth extension = 0;
        if (!root && depth >= kSingularMinDepth[S] && m == tt_move &&
            excluded == Move(Move::NO_MOVE) && probe.hit && !is_mate_score(tt_value) &&
            (static_cast<int>(tt_bound) & static_cast<int>(Bound::LOWER)) &&
            tt_depth >= depth - 3) {
            const Value sing_beta  = tt_value - kSingularBetaMul[S] * depth / 16;
            const Depth sing_depth = (depth - 1) / 2;

            ss->excluded  = m;
            const Value v = negamax<S>(board, ss, sing_depth, sing_beta - 1, sing_beta, cut_node);
            ss->excluded  = Move(Move::NO_MOVE);
            ss->static_eval = eval_slot;  // the verification search reuses this slot

            if (pool_.stop_.load(std::memory_order_relaxed)) return VALUE_ZERO;

            if (v < sing_beta) extension = 1;         // truly singular: look deeper
            else if (sing_beta >= beta) return sing_beta;  // multicut
            else if (tt_value >= beta) extension = -2;     // negative extension
            else if (cut_node) extension = -1;
        }

        const Depth new_depth = depth - 1 + extension;

        ss->current_move = m;
        ss->moved_piece  = static_cast<int>(board.at(m.from()));
        ss->moved_to     = m.to().index();

        const std::uint64_t nodes_before =
            root ? nodes_.load(std::memory_order_relaxed) : 0;

        // Resolve givesCheck on the PARENT position for every move that is actually
        // searched (the LMR term below runs after makeMove and must not re-query).
#if SC_GC_LMR
        const bool gives_check_now = depth >= 2 && move_count > 1 + (root ? 1 : 0) && gives_check();
#else
        const bool gives_check_now = gives_check();
#endif
        // D3: prefetch the child's TT cluster BEFORE the NNUE update so the accumulator
        // work hides the miss (issued after makeMove it led the probe by only a few ns).
        // child_key() is the child's key (inexact on en-passant / castling-rights moves:
        // ZA); a prefetch cannot change any result.
        const Key ck = child_key(board, m);
        pool_.tt_.prefetch(ck);
        nnue::prefetch_eval(ck);   // the same for its eval-cache slot
        nnue::acc_make(*nn_, board, m);
        board.makeMove(m);

        // ---- PVS + late move reductions ----
        Value score = -VALUE_INFINITE;

        if (depth >= 2 && move_count > 1 + (root ? 1 : 0)) {
            // In 1/1024 ply until the truncation to whole plies below.
            int r = kLmr[S][std::min<int>(depth, 63)][std::min(move_count, 63)] + kLmrGate[S][cell];
            r += kLmrNotImproving[S] * !improving;
            r += kLmrCutNode[S] * cut_node;
            r -= kLmrPvNode[S] * pv_node;
            r -= kLmrGivesCheck[S] * gives_check_now;
            if (!quiet)
                r -= kLmrTactical[S];  // reduce tactical moves less
            else
                r -= 1024 * std::clamp(picker.last_score() / kLmrHistDiv[S], -2, 2);  // history-informed

            // Whole plies. Truncation toward zero differs from floor only for a negative sum,
            // and any r <= 0 searches at new_depth (the clamp below), so it cannot matter.
            r /= 1024;

            // Adaptive width: shrink positive reductions in proportion to the
            // current width (continuous widening; never scales extensions,
            // only reductions).
            if (r > 0) r = r * (256 - width_) / 256;

            const Depth d = std::clamp<Depth>(new_depth - r, 1, new_depth);

            score = -negamax<S>(board, ss + 1, d, -alpha - 1, -alpha, true);
            if (score > alpha && d < new_depth)
                score = -negamax<S>(board, ss + 1, new_depth, -alpha - 1, -alpha, !cut_node);
        } else if (!pv_node || move_count > 1) {
            score = -negamax<S>(board, ss + 1, new_depth, -alpha - 1, -alpha, !cut_node);
        }

        // Full-window search: first move of a PV node, or a scout fail-high
        // that needs an exact score.
        if (pv_node && (move_count == 1 || (score > alpha && (root || score < beta))))
            score = -negamax<S>(board, ss + 1, new_depth, -beta, -alpha, false);

        board.unmakeMove(m);
        nnue::acc_unmake(*nn_);

        if (pool_.stop_.load(std::memory_order_relaxed)) return VALUE_ZERO;

        // Self-play data-gen: perturb this root move's score by a small per-move
        // bonus (fixed for this search) so near-equal moves get chosen sometimes.
        if (root) {
            const int rn = g_root_noise.load(std::memory_order_relaxed);
            if (rn > 0 && std::abs(score) < VALUE_MATE_IN_MAX_PLY)
                score += root_noise_offset(m, rn);
        }

        if (quiet && n_quiets < 64)
            tried_quiets[n_quiets++] = m;
        else if (capture && n_caps < 32)
            tried_caps[n_caps++] = m;

        // Charge this move's subtree to it, for the time manager's effort share.
        // MultiPV: line 0 only (the time manager reads line 0's shares).
        if (root && pv_idx_ == 0 && root_n_ < MAX_MOVES) {
            root_mv_[root_n_]   = m;
            root_cost_[root_n_] = nodes_.load(std::memory_order_relaxed) - nodes_before;
            ++root_n_;
        }

        // Track the best score among non-best root moves (fail-soft, so it's a
        // true upper bound on each): when a new best appears the old best is
        // demoted to second; otherwise this move itself is a second candidate.
        // MultiPV: line 0 only -- the time manager and the width read it, and a
        // later line's "second best" is meaningless to them.
        if (root && pv_idx_ == 0) {
            if (score > best) {
                if (best > root_second_) root_second_ = best;
            } else if (score > root_second_) {
                root_second_ = score;
            }
        }

        // MultiPV bookkeeping, separate from the search's own
        // best/alpha/pv_ state: the new best of this line records its score (clipped to
        // the bound it hit, flagged inexact) and PV; every other root move drops to
        // -VALUE_INFINITE so the stable sort in think() moves only the PV to the front.
        if (root) {
            auto it = std::find(root_moves_.begin(), root_moves_.end(), m);
            if (it != root_moves_.end()) {
                RootMove& rm = *it;
                if (move_count == 1 || score > alpha) {
                    rm.score = rm.uci_score = score;
                    rm.unset_inexact();
                    if (score >= beta) {
                        rm.inexact_lower = true;
                        rm.uci_score     = beta;
                    } else if (score <= alpha) {
                        rm.inexact_upper = true;
                        rm.uci_score     = alpha;
                    }
                    rm.pv[0] = m;
                    std::copy(pv_[ss->ply + 1].begin(),
                              pv_[ss->ply + 1].begin() + pv_len_[ss->ply + 1],
                              rm.pv.begin() + 1);
                    rm.pv_len = pv_len_[ss->ply + 1] + 1;
                } else {
                    rm.score = -VALUE_INFINITE;
                }
            }
        }

        if (score > best) {
            best = score;

            if (score > alpha) {
                best_move = m;

                if (pv_node) {
                    // Record the PV: this move followed by the child's PV.
                    pv_[ss->ply][0] = m;
                    std::copy(pv_[ss->ply + 1].begin(),
                              pv_[ss->ply + 1].begin() + pv_len_[ss->ply + 1],
                              pv_[ss->ply].begin() + 1);
                    pv_len_[ss->ply] = pv_len_[ss->ply + 1] + 1;
                }

                if (root && pv_idx_ == 0) best_move_ = m;

                if (score >= beta) break;  // fail-high
                alpha = score;
            }
        }
    }

    // ---- Terminal positions ----
    if (move_count == 0) {
        // With an excluded move this means the TT move was the only legal move:
        // report a fail-low so the exclusion search sees it as singular.
        best = (excluded != Move(Move::NO_MOVE)) ? alpha
               : in_check                        ? mated_in(ss->ply)
                                                 : VALUE_DRAW;
    } else if (best >= beta) {
        update_stats<S>(board, ss, best_move, depth, tried_quiets, n_quiets, tried_caps, n_caps);
    }

    if (excluded == Move(Move::NO_MOVE)) {
        const Bound bound = best >= beta                             ? Bound::LOWER
                            : (pv_node && best_move != Move(Move::NO_MOVE)) ? Bound::EXACT
                                                                            : Bound::UPPER;
        // MultiPV: a non-first PV line must not overwrite the root entry, which holds the
        // true best.
        if (!(root && pv_idx_ > 0))
            pool_.tt_.store(key, best, raw_eval, bound, depth, best_move, ss->ply, pv_node);

        {
            // Teach the pawn-structure bucket the gap between the corrected static
            // eval and the score search actually returned — but only from quiet,
            // non-mate outcomes whose direction the node's bound agrees with, so
            // tactics and material swings can't pollute a positional correction.
            const bool have_best = best_move != Move(Move::NO_MOVE);
            const bool best_cap  = have_best && board.isCapture(best_move);
            if (!in_check && !best_cap && ss->static_eval != VALUE_NONE &&
                !is_mate_score(best) && (best > ss->static_eval) == have_best) {
                int bonus = std::clamp((best - ss->static_eval) * depth *
                                           (have_best ? kCorrUpdBest[S] : kCorrUpdNoBest[S]) / 1024,
                                       -HISTORY_MAX / 4, HISTORY_MAX / 4);
                // Weight the update by how LEARNABLE this node's residual is, not by how large
                // it is. Correction history can only absorb the part of R = search - static that
                // is consistent among positions sharing the key; the rest is noise it averages
                // away. F2 (tools/verify/passeval_learnability.py) measured exactly that on F1's
                // 19,529 rows, as the intraclass correlation of R within pawn-structure keys:
                // it RISES with tension, 0.5456 -> 0.6004 from the lowest to the highest T
                // quintile, while mean |R| rises 117 -> 222. So high-tension residuals are both
                // bigger AND more systematically tied to the key, and deserve a larger step.
                //
                // This is the only plug point in the campaign whose direction comes from a
                // measurement of its OWN mechanism rather than from a general tension statistic;
                // E5 failed twice by borrowing the move-stability table for a question about
                // scores, so the distinction is load-bearing.
                //
                // T is needed only at nodes that actually reach this update, which is why the
                // query sits here rather than at the node head, and only at depth >=
                // PassMinDepth -- deep nodes carry the most reliable labels anyway.
                const int w = pass_[PASS_CORR_W];
                if (w > 0) {
                    need_tension();
                    if (tension != VALUE_NONE)
                        bonus = std::clamp(static_cast<int>(
                                    static_cast<std::int64_t>(bonus) * (256 + tn * w / 16) / 256),
                                -HISTORY_MAX / 4, HISTORY_MAX / 4);
                }
                history_update(history_.corr_pawn[stm][corr_idx], bonus);
            }
        }
    }

    return best;
}

// ---- History bookkeeping ----------------------------------------------------------

template <int S>
void Worker::update_stats(const Board& board, Stack* ss, Move best_move, Depth depth,
                          const Move* quiets, int quiet_count, const Move* captures,
                          int capture_count) {
    const int bonus = std::min(kHistBonusMul[S] * depth - kHistBonusSub[S], kHistBonusMax[S]);
    const int malus = bonus * kHistMalusScale[S] / 1024;
    const int stm   = static_cast<int>(board.sideToMove());

    // E6: the two continuation rows are fixed for this node; resolve them once instead
    // of per bumped quiet (same entries updated in the same order).
    std::int16_t (*cont_rows[2])[64] = {nullptr, nullptr};
    for (int off = 1; off <= 2; ++off) {
        const Stack* prev = ss - off;
        if (prev->moved_piece < 12)
            cont_rows[off - 1] = history_.cont->v[prev->moved_piece][prev->moved_to];
    }

    // Bump one quiet move's butterfly + continuation entries by `b`.
    auto bump_quiet = [&](Move m, int b) {
        history_update(history_.main[stm][m.from().index()][m.to().index()], b);
        const int piece = static_cast<int>(board.at(m.from()));
        for (int k = 0; k < 2; ++k)
            if (cont_rows[k]) history_update(cont_rows[k][piece][m.to().index()], b);
    };

    auto bump_capture = [&](Move m, int b) {
        const int moved  = static_cast<int>(board.at(m.from()));
        const int victim = static_cast<int>(board.getCapturing<PieceType>(m));
        history_update(history_.capture[moved][m.to().index()][victim], b);
    };

    if (is_quiet(board, best_move)) {
        // Killers: promote to first slot, shifting the previous killer down.
        if (ss->killers[0] != best_move) {
            ss->killers[1] = ss->killers[0];
            ss->killers[0] = best_move;
        }
        // Countermove: refutation of whatever the opponent just played.
        if ((ss - 1)->moved_piece < 12)
            history_.counter[(ss - 1)->moved_piece][(ss - 1)->moved_to] = best_move;

        bump_quiet(best_move, bonus);
        for (int i = 0; i < quiet_count; ++i)
            if (quiets[i] != best_move) bump_quiet(quiets[i], -malus);
    } else if (board.isCapture(best_move)) {
        bump_capture(best_move, bonus);
    }

    // Captures that were tried before the cutoff move get a malus either way.
    for (int i = 0; i < capture_count; ++i)
        if (captures[i] != best_move) bump_capture(captures[i], -malus);
}

// ---- Iterative deepening ----------------------------------------------------------

Value Worker::search_root(Board& board, Stack* ss, Depth depth, Value alpha, Value beta) {
    switch (pool_.mode_) {
        case kModeSolver: return negamax<kModeSolver>(board, ss, depth, alpha, beta, false);
        case kModeDeep:   return negamax<kModeDeep>(board, ss, depth, alpha, beta, false);
        default:          return negamax<kModeNormal>(board, ss, depth, alpha, beta, false);
    }
}

void Worker::think() {
    const bool main_worker = (id_ == 0);

    const int S = pool_.mode_;  // which set of search constants
    Board board = pool_.root_;  // search mutates via make/unmake, so work on a copy

    // While pondering, the bestmove is held until ponderhit or stop: the GUI expects it only
    // then, never while we're searching on its clock. `go infinite` is held the same way until
    // `stop`: a trivial position can run the loop out to MAX_PLY in milliseconds, and infinite
    // analysis must never answer unasked.
    const auto hold_bestmove = [this] {
        while ((pool_.pondering_.load(std::memory_order_acquire) || pool_.limits_.infinite) &&
               !pool_.stop_.load(std::memory_order_acquire)
#if SC_STOP_D1
               && !pool_.stop_req_.load(std::memory_order_acquire)
#endif
               )
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
    };

    Movelist root_moves;
    chess::movegen::legalmoves(root_moves, board);
    // `go searchmoves`: search only the listed moves (the UCI parser keeps legal ones only).
    root_restricted_ = false;
    if (const auto& only = pool_.limits_.searchmoves; !only.empty()) {
        Movelist kept;
        for (const auto& m : root_moves)
            if (std::find(only.begin(), only.end(), m) != only.end()) kept.add(m);
        if (!kept.empty() && kept.size() < root_moves.size()) {
            root_moves       = kept;
            root_restricted_ = true;
        }
    }

    if (root_moves.empty()) {
        // Mated or stalemated root: the protocol still expects a bestmove line.
        if (main_worker) {
            hold_bestmove();
            if (!g_gen_silent) sync_cout << "bestmove 0000" << sync_endl;
            best_move_ = Move(Move::NO_MOVE);  // signal terminal position to gengame
            pool_.stop_.store(true, std::memory_order_release);
            pool_.searching_.store(false, std::memory_order_release);
        }
        return;
    }
    best_move_ = root_moves[0];  // guaranteed fallback

    // Fresh root-noise seed per search: fixed offsets within this search's
    // deepening, different across searches so repeated self-play games diverge.
    t_noise_seed = t_noise_rng();

    // The +8 pads (ss-2) history probes at the root and (ss+2) killer clears at
    // the tips; slot 4 is ply 0.
    std::vector<Stack> stack(MAX_PLY + 8);
    Stack*             ss = stack.data() + 4;

    const Depth max_depth =
        (pool_.limits_.depth > 0) ? std::min<Depth>(pool_.limits_.depth, MAX_PLY - 1)
                                  : MAX_PLY - 1;

    // MultiPV (3.3): one RootMove per legal move, in
    // generation order; the effective line count is clamped to the legal-move count.
    root_moves_.clear();
    root_moves_.reserve(root_moves.size());
    for (const auto& rm : root_moves) root_moves_.emplace_back(rm);
    multipv_ = std::clamp<int>(pool_.limits_.multipv, 1, static_cast<int>(root_moves_.size()));

    Value prev_score = VALUE_NONE;  // line 0's score at the last completed iteration
    Move  prev_best  = Move(Move::NO_MOVE);
    int   stable     = 0;  // consecutive completed iterations with the same best move

    // ---- Root sweep (SolverMode) ----
    // Every root move is searched on its own, full window, a ply deeper each round. The workers draw (depth, move)
    // tasks from one queue in the pool, so no two search the same one, and share the results.
    auto&       sw      = pool_.sweep_;
    const int   n_root  = static_cast<int>(root_moves_.size());
    const Depth sweep_to =
        n_root > 1 ? std::min<Depth>(max_depth, pool_.budget_.use_clock ? kRootSweepDepth[S] : kRootSweepInfinite[S]) : 0;
    if (sweep_to > 0) {
        std::lock_guard<std::mutex> lk(sw.mu);
        if (sw.moves.empty()) {   // the first worker here fills the table; every worker has the same order
            sw.moves = root_moves_;
            sw.depth.assign(root_moves_.size(), 0);
        }
    }
    // Search the next task of at most `limit` plies. 1: done, 0: none left, -1: stopped.
    const auto sweep_task = [&](Depth limit) -> int {
        int t = sw.next.load(std::memory_order_relaxed);
        do {
            if (t >= limit * n_root) return 0;
        } while (!sw.next.compare_exchange_weak(t, t + 1, std::memory_order_relaxed));
        const std::size_t i  = static_cast<std::size_t>(t % n_root);
        const Depth       sd = t / n_root + 1;
        Move              m;
        Value             centre;
        {
            std::lock_guard<std::mutex> lk(sw.mu);
            m      = sw.moves[i].move;
            centre = sw.depth[i] > 0 ? sw.moves[i].score : -VALUE_INFINITE;
        }
        RootMove got = root_moves_[0];
        if (!search_alone(board, ss, m, sd, centre, got)) return -1;
        std::lock_guard<std::mutex> lk(sw.mu);
        if (sd > sw.depth[i]) {
            sw.moves[i] = got;
            sw.depth[i] = sd;
        }
        return 1;
    };
    // The line now in front becomes the result so far.
    const auto adopt_front = [&](Depth depth) {
        best_move_ = root_moves_[0].move;
        prev_score = root_moves_[0].score;
        if (!main_worker) return;
        ponder_move_ = (root_moves_[0].pv_len >= 2) ? root_moves_[0].pv[1] : Move(Move::NO_MOVE);
        report_multipv(depth);
    };

    // DeepAnalysisMode: a fixed time per move, as a GUI's game analysis gives it, is searched the same way.
    const bool rounds = n_root > 1 && ((S && pool_.limits_.infinite) || (S == kModeDeep && pool_.limits_.movetime > 0));
    if (rounds) prev_score = solve_infinite(board, ss, max_depth);

    for (Depth d = 1; !rounds && d <= max_depth; ++d) {
        if (S && d == 2 && sweep_to >= 2) {   // after depth 1, so there is always a move to play
            Depth loaded = 1;
            while (!pool_.stop_.load(std::memory_order_relaxed) && loaded < sweep_to) {
                const int did = sweep_task(sweep_to);
                if (did < 0) break;
                if (did == 0) {   // the last tasks are with other workers
                    if (main_worker && poll_limits()) break;
                    std::this_thread::sleep_for(std::chrono::microseconds(200));
                }
                std::lock_guard<std::mutex> lk(sw.mu);
                const Depth all = *std::min_element(sw.depth.begin(), sw.depth.end());
                if (all <= loaded) continue;
                loaded      = std::min(all, sweep_to);
                root_moves_ = sw.moves;
                std::stable_sort(root_moves_.begin(), root_moves_.end());
                completed_ = loaded;
                adopt_front(loaded);
            }
            if (loaded < sweep_to) break;   // stopped
            d = sweep_to;
            continue;
        }
        // Lazy SMP depth staggering: odd-numbered helpers skip even depths, so
        // half the pool runs ahead and seeds the shared TT from above while
        // the rest (and the main worker) fill it in order.
        if (!main_worker && (id_ & 1) && (d & 1) == 0 && d < max_depth) continue;

        nnue::acc_reset(*nn_, board);  // fresh incremental base accumulator at the root

        width_    = pool_.width_.load(std::memory_order_relaxed);  // stable per iteration
        // One consistent pass-eval tunable set per iteration (see kPassParams).
        for (int i = 0; i < PASS_N; ++i) pass_[i] = g_pass[i].load(std::memory_order_relaxed);

        // Save the last iteration's scores and PVs before the first line is searched and
        // every non-PV score is reset to -VALUE_INFINITE.
        for (std::size_t i = 0; i < root_moves_.size(); ++i) {
            RootMove& rm        = root_moves_[i];
            rm.prev_score       = rm.score;
            rm.prev_pv          = rm.pv;
            rm.prev_pv_len      = rm.pv_len;
            rm.prev_score_exact = static_cast<int>(i) < multipv_;
        }

        // ---- MultiPV loop: one full root search per PV line ----
        bool stopped = false;
        for (pv_idx_ = 0; pv_idx_ < multipv_; ++pv_idx_) {
            seldepth_ = 0;  // per line

            // ---- Aspiration windows ----
            // Search a narrow window around THIS line's previous score, widening
            // geometrically on failure. Small windows produce far more cutoffs. At
            // MultiPV 1 the centre is exactly the old prev_score: line 0's score after
            // the sort is the returned fail-soft best.
            const Value centre = root_moves_[static_cast<std::size_t>(pv_idx_)].prev_score;
            Value delta = kAspirationDelta[S];
            Value alpha = -VALUE_INFINITE, beta = VALUE_INFINITE;
            if (d >= 4 && centre != -VALUE_INFINITE) {
                alpha = std::max<Value>(centre - delta, -VALUE_INFINITE);
                beta  = std::min<Value>(centre + delta, VALUE_INFINITE);
            }

            Value v;
            while (true) {
                v = search_root(board, ss, d, alpha, beta);
                // Bring this line's best to the front of the unsearched tail. Stable, so
                // every other root move keeps its order.
                std::stable_sort(root_moves_.begin() + pv_idx_, root_moves_.end());
                if (pool_.stop_.load(std::memory_order_relaxed)) break;

                if (v <= alpha) {  // fail-low: drop alpha, pull beta toward it
                    beta  = (alpha + beta) / 2;
                    alpha = std::max<Value>(v - delta, -VALUE_INFINITE);
                } else if (v >= beta) {  // fail-high: raise beta
                    beta = std::min<Value>(v + delta, VALUE_INFINITE);
                } else {
                    break;
                }
                delta += delta / 2;
            }
            // This line's selective depth: its maximum, taken at the end of its search
            // (freezing it when the PV move is recorded would under-report).
            root_moves_[static_cast<std::size_t>(pv_idx_)].seldepth = seldepth_;

            if (pool_.stop_.load(std::memory_order_relaxed)) {
                stopped = true;
                if (pv_idx_ > 0) {
                    // An aborted search must not spoil a completed earlier line: never let it
                    // overtake a proven-loss pv_idx_-1, and never trust an exact loss from an
                    // aborted search.
                    RootMove& cur  = root_moves_[static_cast<std::size_t>(pv_idx_)];
                    RootMove& prev = root_moves_[static_cast<std::size_t>(pv_idx_ - 1)];
                    auto is_loss = [](Value s) noexcept {
                        return s != -VALUE_INFINITE && s <= VALUE_TB_LOSS_IN_MAX_PLY;
                    };
                    auto exact_loss = [&](const RootMove& r) { return is_loss(r.score) && !r.is_inexact(); };
                    if ((is_loss(prev.score) && cur < prev) || exact_loss(cur)) {
                        if (cur.prev_score != -VALUE_INFINITE && cur.prev_score_exact &&
                            cur.prev_score <= prev.score) {
                            // The exact previous score is safe to show; it cannot overtake prev.
                            cur.score = cur.uci_score = cur.prev_score;
                            cur.prev_score = -VALUE_INFINITE;
                            cur.pv         = cur.prev_pv;
                            cur.pv_len     = cur.prev_pv_len;
                            cur.unset_inexact();
                        } else {
                            // Cap to the best possible and mark the score inexact.
                            if (is_loss(prev.score)) {
                                cur.score = cur.uci_score = prev.score;
                                cur.prev_score    = -VALUE_INFINITE;
                                cur.pv_len        = 1;
                                cur.inexact_upper = true;
                            } else {
                                cur.inexact_upper = false;
                            }
                            cur.inexact_lower = !cur.inexact_upper;
                        }
                    }
                    for (int i = pv_idx_ + 1; i < multipv_; ++i) {
                        RootMove& r = root_moves_[static_cast<std::size_t>(i)];
                        if (exact_loss(r)) r.inexact_lower = true;
                    }
                }
                break;
            }

            // Sort the lines searched so far.
            std::stable_sort(root_moves_.begin(), root_moves_.begin() + pv_idx_ + 1);
        }
        if (stopped) break;

        completed_ = d;
        // The iteration's score is line 0's: what time management, the width, gengame and
        // the effort trim read (at MultiPV 1 exactly the returned fail-soft best). The mate
        // stop is judged on the LAST line so a proven mate on line 0 does not cut the other
        // lines short; at MultiPV 1 that is line 0.
        const Value score      = root_moves_[0].score;
        const Value stop_score = root_moves_[static_cast<std::size_t>(multipv_ - 1)].score;
        prev_score             = score;
        // The move to play is the sorted top line.
        // At MultiPV 1 this is the move line 0 just found, so nothing changes; at MultiPV > 1
        // a later line, searched with its own full window, can out-score line 0 (line 0 may
        // have dropped that move on a reduced null-window fail-low), and the sort has it.
        best_move_ = root_moves_[0].move;

        if (!main_worker) continue;  // helpers never report or manage time

        report_multipv(d);

        // The 2nd move of line 0's PV is the reply we expect; offer it as the ponder
        // move so the GUI can search it on the opponent's clock. (pv_[0] holds the LAST
        // line's PV once the loop has run, so it can no longer serve here.)
        ponder_move_ = (root_moves_[0].pv_len >= 2) ? root_moves_[0].pv[1] : Move(Move::NO_MOVE);

        // Best-move stability across completed iterations (for the only-move exit).
        stable    = (best_move_ == prev_best) ? stable + 1 : 0;
        prev_best = best_move_;

        // ---- Search width for the next iteration ----
        if (kBreadthMax[S] > 0) {
            int width = 0;
            if (d >= kBreadthMinDepth && !is_mate_score(score) &&
                root_second_ > -VALUE_INFINITE) {
                const int wg = std::max<Value>(0, kBreadthGapRange[S] -
                                                      std::max<Value>(0, score - root_second_));
                const int ws = std::max<Value>(0, kBreadthScoreRange[S] - std::abs(score));
                width        = kBreadthMax[S] * wg * ws /
                        (kBreadthGapRange[S] * kBreadthScoreRange[S]);
            }
            const int old = pool_.width_.load(std::memory_order_relaxed);
            if (width != old) {
                pool_.width_.store(width, std::memory_order_relaxed);
                // Log only meaningful shifts, not every wobble.
                if (!g_gen_silent && ((width == 0) != (old == 0) || std::abs(width - old) >= 32))
                    sync_cout << "info string search width " << width << "/" << kBreadthMax[S]
                              << sync_endl;
            }
        }

        // ---- Between-iteration stop conditions (main worker only) ----
#if SC_STOP_D1
        if (pool_.stop_req_.load(std::memory_order_acquire)) break;   // a `stop` that waited for depth 1
#endif
        if (pool_.limits_.nodes && pool_.total_nodes() >= pool_.limits_.nodes) break;
        // `go mate N`: done once the best line mates within N moves.
        if (pool_.limits_.mate > 0 && score >= VALUE_MATE_IN_MAX_PLY &&
            VALUE_MATE - score <= 2 * pool_.limits_.mate - 1)
            break;

        // Convergence stops — active even while pondering. Once a mate is proven
        // or only one move is legal, deeper search is pointless. Firing these
        // during a ponder search is essential: otherwise a mate found on the
        // opponent's clock spins the iteration counter to absurd depths (each
        // iteration a trivial TT hit), and the post-ponderhit search then can't
        // finish a single (now enormous) iteration within budget — so it runs
        // the full clock and reports no PV. Gated on use_clock, so fixed-depth
        // and analysis (go infinite / go depth) searches are unaffected.
        if (pool_.budget_.use_clock) {
            if (root_moves.size() == 1 && d >= 6) {
                break;                                       // forced move: nothing to choose
            } else if (is_mate_score(stop_score)) {
                // Stop only once the mate is proven SHORTEST at this depth. A mate
                // whose distance still exceeds the searched depth is a TT-injected long
                // mate from an earlier search: breaking on it plays a "mates eventually"
                // move and abandons the rest of the budget instead of deepening to the
                // quickest mate. Requiring d >= distance still caps ponder spins (it
                // fires the moment the mate is genuinely proven, not on a stale TT hit).
                // MultiPV: judged on the LAST line (see stop_score above).
                const int mate_plies = (stop_score > 0) ? (VALUE_MATE - stop_score)
                                                        : (VALUE_MATE + stop_score);
                if (d >= mate_plies) break;                  // shortest mate proven: play it
            }
        }

        // Time-based stops: only when the clock is actually ours (not pondering).
        if (pool_.budget_.use_clock && !pool_.pondering_.load(std::memory_order_acquire)) {
            // Trim the soft budget when the best move is obvious. Only for a
            // real game clock, not a fixed `movetime` (there is no clock to
            // save, so we honor the full think).
            std::int64_t soft = pool_.budget_.soft_ms;
            if (pool_.limits_.movetime == 0 && d >= kEffortMinDepth &&
                stable >= kEffortStable && !is_mate_score(score) && root_n_ > 1) {
                std::uint64_t total = 0, best_cost = 0;
                for (int i = 0; i < root_n_; ++i) {
                    total += root_cost_[i];
                    if (root_mv_[i] == best_move_) best_cost = root_cost_[i];
                }
                if (total > 0) {
                    const int share = static_cast<int>(100 * best_cost / total);
                    if (share > kEffortOnsetPct) {
                        const int cut = kEffortMaxCutPct * (share - kEffortOnsetPct) /
                                        (100 - kEffortOnsetPct);
                        soft = soft * (100 - cut) / 100;
                    }
                }
            }

            if (elapsed_ms(pool_.start_time_.load(std::memory_order_relaxed)) >= soft) break;

            // Equal-position depth cap (v1.6.1): in a real game, don't spend
            // clock searching past kGameDepthCap once the position is roughly
            // balanced and the best move has settled — deeper search there
            // essentially never changes the move. Never applies to fixed
            // movetime/depth or analysis (use_clock is false for those), so it
            // can't affect depth-limited tests.
            if (!S && kGameDepthCap > 0 && d >= kGameDepthCap && stable >= kGameCapStable &&
                std::abs(score) <= kGameCapMargin)
                break;
        }
    }

    if (main_worker) {
        root_score_ = prev_score;  // final completed-iteration score (stm-relative), for gengame
        // The ID loop can end on its own (a proven mate, MAX_PLY) while pondering or in
        // `go infinite`: hold the bestmove until ponderhit / stop.
        hold_bestmove();

        // A time-cut search can leave the ponder move (pv[0][1]) out of sync with
        // best_move_ — a stale 2nd move from a line we no longer play, which is
        // then illegal after best_move_. Only announce it if it is genuinely a
        // legal reply. `board` is back at the root here (make/unmake is balanced).
        if (ponder_move_ != Move(Move::NO_MOVE) && best_move_ != Move(Move::NO_MOVE)) {
            Board after = board;
            after.makeMove(best_move_);
            Movelist replies;
            chess::movegen::legalmoves(replies, after);
            bool legal = false;
            for (const auto& r : replies)
                if (r == ponder_move_) { legal = true; break; }
            if (!legal) ponder_move_ = Move(Move::NO_MOVE);
        }

        if (!g_gen_silent) {
            const bool c960 = pool_.root_.chess960();  // castling spelling follows the root's mode
            std::string line = "bestmove " + chess::uci::moveToUci(best_move_, c960);
            if (ponder_move_ != Move(Move::NO_MOVE))
                line += " ponder " + chess::uci::moveToUci(ponder_move_, c960);
            sync_cout << line << sync_endl;
        }

        pool_.stop_.store(true, std::memory_order_release);
        pool_.searching_.store(false, std::memory_order_release);
    }
}

// ---- SolverMode: root moves one at a time ---------------------------------------

// Search root move m alone to depth sd, full window, aspirated around `centre`. False: stopped, `got` untouched.
bool Worker::search_alone(Board& board, Stack* ss, Move m, Depth sd, Value centre, RootMove& got) {
    nnue::acc_reset(*nn_, board);
    width_ = pool_.width_.load(std::memory_order_relaxed);
    for (int k = 0; k < PASS_N; ++k) pass_[k] = g_pass[k].load(std::memory_order_relaxed);
    const auto     it   = std::find(root_moves_.begin(), root_moves_.end(), m);
    const RootMove keep = *it;
    only_               = m;
    pv_idx_             = 1;   // not line 0: the root's hash entry, effort shares and best move stay as they are
    seldepth_           = 0;
    Value delta = kAspirationDelta[pool_.mode_], alpha = -VALUE_INFINITE, beta = VALUE_INFINITE;
    if (sd >= 4 && centre != -VALUE_INFINITE) {
        alpha = std::max<Value>(centre - delta, -VALUE_INFINITE);
        beta  = std::min<Value>(centre + delta, VALUE_INFINITE);
    }
    while (true) {
        const Value v = search_root(board, ss, sd, alpha, beta);
        if (pool_.stop_.load(std::memory_order_relaxed)) break;
        if (v <= alpha) {
            beta  = (alpha + beta) / 2;
            alpha = std::max<Value>(v - delta, -VALUE_INFINITE);
        } else if (v >= beta) {
            beta = std::min<Value>(v + delta, VALUE_INFINITE);
        } else {
            break;
        }
        delta += delta / 2;
    }
    const bool done = !pool_.stop_.load(std::memory_order_relaxed);
    if (done) {
        got          = *it;
        got.seldepth = seldepth_;
    }
    *it     = keep;
    pv_idx_ = 0;
    only_   = Move(Move::NO_MOVE);
    return done;
}

// `go infinite` with SolverMode or DeepAnalysisMode on, and the latter's `go movetime`. The search starts over in rounds, hash and histories kept, each round about twice
// as long as the last: a move that a deep search left behind is seen afresh from depth 1 with the hash full. A round:
//   sweep   every root move alone to kRootSweepInfinite, the workers sharing the (depth, move) tasks;
//   others  all workers together on one move at a time, from depth 1: half of the time for the three moves that leave
//           the fewest replies, 30% for the best three behind the published lines, the rest for all of them in turn;
//   lines   the normal search of the requested lines, for as long as `others` took.
// What the GUI sees never goes back: a line is published when it is as deep as the last one, or clearly better.
// The parts end by the stop flag, exactly as a search does; turn() is where the workers meet and the main worker,
// alone, tells a real stop from the end of a part and sets up the next. Returns the published score.
Value Worker::solve_infinite(Board& board, Stack* ss, Depth max_depth) {
    const bool  main_worker = (id_ == 0);
    auto&       sw          = pool_.sweep_;
    const int   n_root      = static_cast<int>(root_moves_.size());
    const Depth sweep_to    = std::min<Depth>(max_depth, kRootSweepInfinite[pool_.mode_]);
    const auto  ms          = [this] { return elapsed_ms(pool_.start_time_.load(std::memory_order_relaxed)); };
    const auto  stopped     = [this] { return pool_.stop_.load(std::memory_order_relaxed); };
    const auto  raise       = [this] { pool_.stop_.store(true, std::memory_order_relaxed); };
    const auto  won         = [](const RootMove& r) { return r.score >= VALUE_MATE_IN_MAX_PLY; };

    std::vector<RootMove> pub;   // main worker: the lines as last published
    Depth                 pub_depth = 0;
    const auto publish = [&](Depth d) {
        pub          = root_moves_;
        pub_depth    = d;
        best_move_   = pub[0].move;
        ponder_move_ = (pub[0].pv_len >= 2) ? pub[0].pv[1] : Move(Move::NO_MOVE);
        report_multipv(d);
    };

    const auto turn = [&](auto&& prepare) -> bool {
        if (main_worker) raise();
        sw.sync(static_cast<int>(pool_.workers_.size()));
        if (main_worker) {
            sw.cut_ms.store(0, std::memory_order_relaxed);
#if SC_STOP_D1
            if (pool_.stop_req_.load(std::memory_order_acquire)) sw.quit = true;
#endif
            if (pool_.limits_.nodes && pool_.total_nodes() >= pool_.limits_.nodes) sw.quit = true;
            if (pool_.budget_.use_clock && !pool_.pondering_.load(std::memory_order_acquire) && ms() >= pool_.budget_.hard_ms)
                sw.quit = true;
            if (!sw.quit) {
                prepare();
                pool_.stop_.store(false, std::memory_order_release);
            }
        }
        sw.sync(static_cast<int>(pool_.workers_.size()));
        return !sw.quit;
    };

    // One iteration of the requested lines. False: stopped, root_moves_ as it was.
    const auto iterate = [&](Depth d) -> bool {
        const std::vector<RootMove> before = root_moves_;
        nnue::acc_reset(*nn_, board);
        width_ = pool_.width_.load(std::memory_order_relaxed);
        for (int k = 0; k < PASS_N; ++k) pass_[k] = g_pass[k].load(std::memory_order_relaxed);
        for (std::size_t i = 0; i < root_moves_.size(); ++i) {
            RootMove& rm        = root_moves_[i];
            rm.prev_score       = rm.score;
            rm.prev_pv          = rm.pv;
            rm.prev_pv_len      = rm.pv_len;
            rm.prev_score_exact = static_cast<int>(i) < multipv_;
        }
        for (pv_idx_ = 0; pv_idx_ < multipv_; ++pv_idx_) {
            seldepth_          = 0;
            const auto  tail   = root_moves_.begin() + pv_idx_;
            const Value centre = tail->prev_score;
            Value       delta  = kAspirationDelta[pool_.mode_], alpha = -VALUE_INFINITE, beta = VALUE_INFINITE;
            if (d >= 4 && centre != -VALUE_INFINITE) {
                alpha = std::max<Value>(centre - delta, -VALUE_INFINITE);
                beta  = std::min<Value>(centre + delta, VALUE_INFINITE);
            }
            while (true) {
                const Value v = search_root(board, ss, d, alpha, beta);
                std::stable_sort(tail, root_moves_.end());
                if (stopped()) {
                    root_moves_ = before;
                    pv_idx_     = 0;
                    return false;
                }
                if (v <= alpha) {
                    beta  = (alpha + beta) / 2;
                    alpha = std::max<Value>(v - delta, -VALUE_INFINITE);
                } else if (v >= beta) {
                    beta = std::min<Value>(v + delta, VALUE_INFINITE);
                } else {
                    break;
                }
                delta += delta / 2;
            }
            tail->seldepth = seldepth_;
            std::stable_sort(root_moves_.begin(), tail + 1);
        }
        pv_idx_ = 0;
        return true;
    };

    // Depth 1 first, so there is always a move to play; no stop is taken before it.
    if (iterate(1) && main_worker) publish(1);
    completed_ = 1;

    std::int64_t round_t0 = 0;
    const auto   new_round = [&] {
        round_t0 = ms();
        if (sw.round > 0) {   // what a new `go` does
            pool_.tt_.new_search();
            pool_.width_.store(0, std::memory_order_relaxed);
        }
        sw.moves = pub;
        for (RootMove& rm : sw.moves) rm.score = -VALUE_INFINITE;
        sw.depth.assign(sw.moves.size(), 0);
        sw.win = false;
        sw.next.store(0, std::memory_order_relaxed);
    };
    const auto store = [&](const RootMove& got, Depth sd) {
        std::lock_guard<std::mutex> lk(sw.mu);
        const auto i = static_cast<std::size_t>(std::find(sw.moves.begin(), sw.moves.end(), got.move) - sw.moves.begin());
        if (won(sw.moves[i]) ? got.score > sw.moves[i].score : (sd > sw.depth[i] || won(got))) {
            sw.moves[i] = got;
            sw.depth[i] = sd;
        }
    };

    for (bool go = turn(new_round); go; go = turn(new_round)) {
        // ---- sweep ----
        Depth loaded = 0;
        while (!stopped()) {
            int t = sw.next.load(std::memory_order_relaxed);
            while (t < sweep_to * n_root && !sw.next.compare_exchange_weak(t, t + 1, std::memory_order_relaxed)) {}
            const bool task = t < sweep_to * n_root;
            if (task) {
                const std::size_t i  = static_cast<std::size_t>(t % n_root);
                const Depth       sd = t / n_root + 1;
                RootMove          got = root_moves_[0];
                Move              m;
                Value             centre;
                {
                    std::lock_guard<std::mutex> lk(sw.mu);
                    m      = sw.moves[i].move;
                    centre = sw.moves[i].score;
                }
                if (!search_alone(board, ss, m, sd, centre, got)) break;
                store(got, sd);
            } else if (!main_worker) {
                break;
            } else if (poll_limits()) {
                break;
            }
            if (!main_worker) continue;
            Depth all;
            {
                std::lock_guard<std::mutex> lk(sw.mu);
                all = *std::min_element(sw.depth.begin(), sw.depth.end());
                if (all > loaded && sw.round == 0) {
                    root_moves_ = sw.moves;
                    std::stable_sort(root_moves_.begin(), root_moves_.end());
                }
            }
            if (all > loaded && sw.round == 0) publish(all);
            loaded = std::max(loaded, all);
            if (loaded >= sweep_to) break;
            if (!task) std::this_thread::sleep_for(std::chrono::microseconds(200));
        }

        // ---- others ----
        std::int64_t budget = 0;
        const auto   plan   = [&] {
            budget = std::max(kRoundMs << std::min(sw.round, kRoundCap), ms() - round_t0);
            std::vector<RootMove> rest;
            for (const RootMove& rm : sw.moves) {
                sw.win = sw.win || won(rm);
                if (std::find(pub.begin(), pub.begin() + multipv_, rm.move) == pub.begin() + multipv_) rest.push_back(rm);
            }
            std::stable_sort(rest.begin(), rest.end(), [](const RootMove& a, const RootMove& b) { return a.score > b.score; });
            sw.slots.clear();
            if (sw.win || won(pub[0])) return;
            // A move that leaves few replies can win by force from a score that looks lost, and shows it only deep down:
            // the three with the fewest get the largest shares, then the three with the best scores, then all.
            std::vector<std::pair<int, Move>> forcing;
            for (const RootMove& rm : rest) {
                Board           after = board;
                chess::Movelist replies;
                after.makeMove(rm.move);
                chess::movegen::legalmoves(replies, after);
                forcing.emplace_back(static_cast<int>(replies.size()), rm.move);
            }
            std::stable_sort(forcing.begin(), forcing.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            const auto give = [&](Move m, std::int64_t t) {
                for (auto& slot : sw.slots)
                    if (slot.first == m) {
                        slot.second += t;
                        return;
                    }
                sw.slots.emplace_back(m, t);
            };
            constexpr int few[3] = {22, 16, 12}, best[3] = {16, 9, 5};   // percent of the budget
            for (std::size_t k = 0; k < rest.size() && k < 3; ++k) give(forcing[k].second, budget * few[k] / 100);
            for (std::size_t k = 0; k < rest.size() && k < 3; ++k) give(rest[k].move, budget * best[k] / 100);
            for (const RootMove& rm : rest)
                give(rm.move, std::max<std::int64_t>(5, budget / 5 / static_cast<std::int64_t>(rest.size())));
        };
        if (!turn(plan)) break;
        bool quit = false;
        for (std::size_t k = 0; k < sw.slots.size() && !sw.win; ++k) {
            const auto [m, slot_ms] = sw.slots[k];
            if (!turn([&, t = slot_ms] { sw.cut_ms.store(ms() + t, std::memory_order_relaxed); })) {
                quit = true;
                break;
            }
            RootMove got    = root_moves_[0];
            Value    centre = -VALUE_INFINITE;
            for (Depth sd = 1; sd <= max_depth; ++sd) {
                if (!main_worker && (id_ & 1) && (sd & 1) == 0) continue;
                if (!search_alone(board, ss, m, sd, centre, got)) break;
                centre = got.score;
                store(got, sd);
                if (won(got)) {
                    raise();
                    break;
                }
            }
            if (!turn([&] {
                    for (const RootMove& rm : sw.moves) sw.win = sw.win || won(rm);
                })) {
                quit = true;
                break;
            }
        }
        if (quit) break;

        // ---- lines ----
        if (!turn([&] {
                // In front: the published best, or the move whose result here beats it.
                std::vector<RootMove> order = sw.moves;
                std::stable_sort(order.begin(), order.end(), [](const RootMove& a, const RootMove& b) { return a.score > b.score; });
                const bool better = won(pub[0]) ? order[0].score > pub[0].score : order[0].score > pub[0].score + kSweepMargin;
                if (!better) {
                    const auto it = std::find(order.begin(), order.end(), pub[0].move);
                    *it           = pub[0];
                    std::rotate(order.begin(), it, it + 1);
                } else if (won(order[0])) {
                    const auto at = std::find(sw.moves.begin(), sw.moves.end(), order[0].move) - sw.moves.begin();
                    root_moves_   = order;
                    publish(std::max(sw.depth[static_cast<std::size_t>(at)], Depth{1}));
                }
                sw.order = order;
                if (!won(order[0])) sw.cut_ms.store(ms() + budget, std::memory_order_relaxed);
            }))
            break;
        root_moves_ = sw.order;
        bool ended  = true;
        for (Depth d = std::min<Depth>(sweep_to + 1, max_depth); d <= max_depth; ++d) {
            if (!main_worker && (id_ & 1) && (d & 1) == 0 && d < max_depth) continue;
            if (!iterate(d)) {
                ended = false;
                break;
            }
            if (!main_worker) continue;
            const RootMove& top = root_moves_[0];
            if (d >= pub_depth || (won(pub[0]) ? top.score > pub[0].score : (won(top) || top.score > pub[0].score + kSweepMargin)))
                publish(d);
            if (won(top)) sw.cut_ms.store(0, std::memory_order_relaxed);   // nothing left to look for elsewhere
            int width = 0;
            if (kBreadthMax[pool_.mode_] > 0 && !is_mate_score(top.score) && root_second_ > -VALUE_INFINITE) {
                const int wg = std::max<Value>(0, kBreadthGapRange[pool_.mode_] - std::max<Value>(0, top.score - root_second_));
                const int wl = std::max<Value>(0, kBreadthScoreRange[pool_.mode_] - std::abs(top.score));
                width        = kBreadthMax[pool_.mode_] * wg * wl / (kBreadthGapRange[pool_.mode_] * kBreadthScoreRange[pool_.mode_]);
            }
            pool_.width_.store(width, std::memory_order_relaxed);
        }
        // Searched out: nothing changes any more, wait for `stop` with the published line.
        if (!turn([&] {
                ++sw.round;
                if (ended) sw.done = true;
            }))
            break;
        if (sw.done) break;
    }
    if (!main_worker) return VALUE_ZERO;
    root_moves_ = pub;
    completed_  = pub_depth;
    best_move_  = pub[0].move;
    return pub[0].score;
}

// ---- Reporting ----------------------------------------------------------------

// One `info` line per PV line. A line not reached this iteration
// (score == -VALUE_INFINITE) is shown at depth-1 from its previous score and PV; a line
// whose search stopped on an aspiration bound carries lowerbound/upperbound.
void Worker::report_multipv(Depth depth) {
    if (g_gen_silent) return;  // gengame: suppress per-iteration info lines
    const std::int64_t  ms    = std::max<std::int64_t>(1, elapsed_ms(pool_.start_time_.load(std::memory_order_relaxed)));
    const std::uint64_t nodes = pool_.total_nodes();
    const std::uint64_t nps   = nodes * 1000ULL / static_cast<std::uint64_t>(ms);
    const bool          c960  = pool_.root_.chess960();
    const int           rn    = g_root_noise.load(std::memory_order_relaxed);
    // Read once per report so every line of it agrees; the chances and the normalized cp use the root's
    // material.
    const bool          show_wdl = g_show_wdl.load(std::memory_order_relaxed);
    const bool          cp_norm  = kCpNorm && g_cp_norm.load(std::memory_order_relaxed);
    const int           root_mat = (show_wdl || cp_norm) ? wdl_material(pool_.root_) : 0;

    for (int i = 0; i < multipv_; ++i) {
        const RootMove& rm       = root_moves_[static_cast<std::size_t>(i)];
        const bool      use_prev = (rm.score == -VALUE_INFINITE);
        if (depth == 1 && use_prev && i > 0) continue;

        const Depth d = use_prev ? std::max<Depth>(1, depth - 1) : depth;
        Value       v = use_prev ? rm.prev_score : rm.uci_score;
        if (v == -VALUE_INFINITE) v = VALUE_ZERO;

        std::ostringstream ss;
        ss << "info depth " << d << " seldepth " << rm.seldepth << " multipv " << (i + 1) << " score ";

        Value shown = v;   // the value the score token reports (win/draw/loss is computed from it)
        if (is_mate_score(v)) {
            // UCI wants distance in moves; positive when we deliver the mate.
            const int plies      = (v > 0) ? (VALUE_MATE - v) : (VALUE_MATE + v);
            const int mate_moves = (v > 0) ? (plies + 1) / 2 : -((plies + 1) / 2);
            ss << "mate " << mate_moves;
        } else {
            // Remove this line's root-noise bonus so the reported score (the self-play
            // training label) is the move's true eval, not the noisy one.
            const Value clean = (rn > 0) ? v - root_noise_offset(rm.move, rn) : v;
            ss << "cp " << (cp_norm ? normalized_cp(clean, root_mat) : clean);
            shown = clean;
        }

        // Previous-iteration scores are exact whatever their flags say.
        if (!use_prev) {
            if (rm.inexact_lower)      ss << " lowerbound";
            else if (rm.inexact_upper) ss << " upperbound";
        }

        // After the bound tag: a GUI parser may read a bound only directly after the score value.
        if (show_wdl) {
            const WdlPermille p = wdl_from_value(shown, root_mat);
            ss << " wdl " << p.win << ' ' << p.draw << ' ' << p.loss;
        }

        ss << " nodes " << nodes << " nps " << nps << " time " << ms << " tbhits "
           << syzygy::hits() << " hashfull " << pool_.tt_.hashfull();

        const auto& pv  = use_prev ? rm.prev_pv : rm.pv;
        const int   len = use_prev ? rm.prev_pv_len : rm.pv_len;
        if (len > 0) {
            ss << " pv";
            for (int k = 0; k < len; ++k) ss << ' ' << chess::uci::moveToUci(pv[k], c960);
        }

        sync_cout << ss.str() << sync_endl;
    }
}

}  // namespace engine
