#pragma once

// -----------------------------------------------------------------------------
// search.hpp
//
// Alpha-beta searcher with Lazy SMP multithreading (v0.5).
//
// Parallelism model (the modern top-engine approach): all threads search the
// same root position and communicate only through the shared transposition
// table. There is no explicit work splitting — helpers desynchronize through
// TT hits and (for odd-numbered helpers) by skipping even depths so they run
// ahead and seed the table from above. Per-thread state (history heuristics,
// killers, PV, node counts) lives in a Worker; the main worker (id 0) owns
// time management, `info` output, and the final `bestmove`. Helpers are
// silent.
//
// TT races are deliberately tolerated (no locks): entries may tear under
// concurrent writes, but every TT move is only ever used after matching it
// against generated legal moves, so a torn entry can at worst cost a bad
// ordering hint or a wrong-depth cutoff — noise, not crashes.
//
// Search techniques (per worker) are unchanged from v0.3/v0.4:
//   iterative deepening + aspiration windows, PVS, TT cutoffs, IIR, razoring,
//   reverse futility, null move, ProbCut, singular extensions, LMR/LMP,
//   futility + SEE pruning, quiescence with TT/SEE/delta, full history stack.
// -----------------------------------------------------------------------------

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <iosfwd>
#include <thread>
#include <utility>
#include <vector>
#include <condition_variable>
#include <functional>
#include <mutex>
#if !defined(_WIN32)
#include <pthread.h>
#endif

#include "history.hpp"
#include "nnue.hpp"
#include "timeman.hpp"
#include "tt.hpp"

// Build-time overridable UCI defaults. The native build keeps the originals; the
// The Windows/CCRL release build sets Hash 256 / Threads 1 via these defines.
// SC_DEFAULT_HASH is in MB.
#ifndef SC_DEFAULT_HASH
#define SC_DEFAULT_HASH 4096
#endif
#ifndef SC_DEFAULT_THREADS
#define SC_DEFAULT_THREADS 8
#endif
// Pass-eval tension (dev-notes/NOVELTY_CANDIDATES.md #1; campaign record dev-notes/PASSEVAL.md): the
// correction-history update weighted by tension (PassCorrW 16, PassMinDepth 6, PassTau 45, PassCap 1151 --
// constants from the phase-controlled F1 diagnostic, +3.5 Elo [-1.7,+8.7] LOS 90.4% over 6000 games at
// 10+0.1, the 3.2.0 change). The other plug points were tested and dropped (3.7 removed their code).
// The Pass* tunables are development knobs, not user options: they are never advertised in
// the `uci` option list unless a tuning build sets SC_PASS_UCI_OPTIONS=1. setoption still
// accepts them silently either way, so the match tooling can drive them (--set PassX=...).
#ifndef SC_PASS_UCI_OPTIONS
#define SC_PASS_UCI_OPTIONS 0
#endif
// Compile-time defaults of the tunables (each experiment builds with ITS values as defaults so the
// PGO profile and the played configuration agree; UCI setoption only serves alternates).
#ifndef SC_PASS_MINDEPTH
#define SC_PASS_MINDEPTH 6
#endif
#ifndef SC_PASS_TAU
#define SC_PASS_TAU 45
#endif
#ifndef SC_PASS_CAP
#define SC_PASS_CAP 1151
#endif
#ifndef SC_PASS_CORRW
#define SC_PASS_CORRW 16
#endif
// Search behaviours that were build switches until 3.7 (always on since they shipped):
//  - 50-move damping (3.3): a freshly computed static eval is scaled toward zero by the halfmove clock,
//    eval -= eval * clock / 199, never a TT-reused one (already damped). +4 Elo [-2,+10], LOS 89%.
//  - 50-move mate reclassification (3.3): a TT mate or tablebase result whose distance from the probing
//    node exceeds 100 - clock is unreachable and becomes a high non-mate score (tt_value_from).
//  - 3.5 bug-hunt fixes (+11 Elo [+3,+19] together): razoring's qsearch and the singular verification
//    search restore the node's corrected static eval (S6); a position repeated inside the tree is a draw
//    on its first recurrence, pre-root history still needs a threefold, the scan stops at a null move
//    (S7); qsearch also generates non-capturing queen promotions (M1, movepick.cpp).
#include "types.hpp"

namespace engine {

class Search;

// Which set of search constants is in use, and with it how the root is searched: the index S of kX[S] (tune.hpp).
enum SearchMode : int { kModeNormal = 0, kModeSolver = 1, kModeDeep = 2 };

// One long-lived search thread per worker, parked between searches (x86, and any build that asks for it);
// otherwise a fresh thread per `go`.
#ifndef SC_SEARCH_POOL
#if defined(__ARM_NEON)
#define SC_SEARCH_POOL 0
#else
#define SC_SEARCH_POOL 1
#endif
#endif

// A `stop` that landed before depth 1 had completed answered with the first generated move, not a
// searched one. With SC_STOP_D1 a stop is a request: the main worker raises the stop flag only once depth 1
// is complete (where it polls its node counter, and between iterations).
#ifndef SC_STOP_D1
#define SC_STOP_D1 1
#endif

// gengame/revgame with one worker search on the calling thread instead of handing each position to the pool thread
// and waiting for it. The same worker runs the same search, so the result is the same. On everywhere (C4: x86
// labelling +0.5 to +3.0%; NEON label build, 10 workers at depth 7, +5.1%).
#ifndef SC_GEN_INLINE
#define SC_GEN_INLINE 1
#endif

// A search thread with a stack large enough for the deepest line (MAX_PLY plies of negamax and
// qsearch frames, a few KB each). std::thread cannot set a stack size, and a secondary thread gets
// only 512 KB on macOS -- a search line past ~150 plies overflowed it (SIGBUS). POSIX threads are
// created with kStackBytes; on Windows a new thread already takes the executable's stack reserve.
class SearchThread {
   public:
    static constexpr std::size_t kStackBytes = 16u << 20;  // reserved, committed only as touched

    explicit SearchThread(std::function<void()> fn) : fn_(std::move(fn)) {
#if !defined(_WIN32)
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr, kStackBytes);
        native_ = pthread_create(&tid_, &attr, &SearchThread::entry, this) == 0;
        pthread_attr_destroy(&attr);
        if (native_) return;
#endif
        thread_ = std::thread([this] { fn_(); });  // Windows, or pthread_create failed
    }
    SearchThread(const SearchThread&)            = delete;
    SearchThread& operator=(const SearchThread&) = delete;
    ~SearchThread() { join(); }

    void join() {
#if !defined(_WIN32)
        if (native_) { pthread_join(tid_, nullptr); native_ = false; return; }
#endif
        if (thread_.joinable()) thread_.join();
    }

   private:
#if !defined(_WIN32)
    static void* entry(void* self) {
        static_cast<SearchThread*>(self)->fn_();
        return nullptr;
    }
    pthread_t tid_{};
    bool      native_ = false;
#endif
    std::function<void()> fn_;
    std::thread           thread_;
};

// Set the root-move noise magnitude in centipawns (0 = off, normal play). Used
// by the self-play data generator to diversify games; see search.cpp.
void set_root_noise(int cp);

// UCI_ShowWDL: add "wdl W D L" (win/draw/loss per mille for the side to move, from the model in
// wdl.hpp) to every scored info line. Display only; takes effect from the next report.
void set_show_wdl(bool on);
void set_cp_norm(bool on);   // NormalizeScore: off = raw internal cp (tools that read scores as data)

// Silence all UCI output (info/bestmove) from the search. Used by the in-engine
// game generator (`gengame`) so its many per-ply searches don't spam stdout.
void set_gen_silent(bool silent);

// Pass-eval tunables (see kPassParams). set_pass_param returns false for an unknown
// name (case-insensitive) and clamps to the tunable's range; pass_param_options prints the
// `option name ...` lines only in SC_PASS_UCI_OPTIONS tuning builds (they are not user options).
bool set_pass_param(std::string_view name, int value);
void pass_param_options(std::ostream& out);

// Per-ply search state, addressed relative to the current node (ss-1 == parent).
// The array lives in Worker::think(); a few slots of margin on both sides make
// (ss-2) and (ss+2) accesses safe at the extremes.
struct Stack {
    Move  killers[2]   = {Move(Move::NO_MOVE), Move(Move::NO_MOVE)};
    Move  current_move = Move(Move::NO_MOVE);  // move that was made at this ply
    Move  excluded     = Move(Move::NO_MOVE);  // move excluded by singular search
    int   moved_piece  = 12;                   // Piece index of current_move (12 == none/null)
    int   moved_to     = 0;                    // destination square of current_move
    Value static_eval  = VALUE_NONE;           // static eval at this node (NONE in check)
    int   ply          = 0;
    Key   key          = 0;                    // position key at this node (repetition scan)
};

// One legal root move and what the current search knows about it (MultiPV, 3.3).
// `score` is -VALUE_INFINITE for every root move except the PV
// line(s) found so far this iteration, so a STABLE descending sort moves only the new PV to
// the front and keeps every other move's order. `uci_score` is what the info line prints:
// the fail-soft score clipped to the aspiration bound it hit, with the matching inexact_*
// flag set so the line can be tagged lowerbound/upperbound.
struct RootMove {
    explicit RootMove(Move m) : move(m) { pv[0] = m; pv_len = 1; }
    bool operator==(Move m) const noexcept { return move == m; }
    // Sort descending: better score first, ties by the previous iteration's score.
    bool operator<(const RootMove& o) const noexcept {
        return o.score != score ? o.score < score : o.prev_score < prev_score;
    }
    [[nodiscard]] bool is_inexact() const noexcept { return inexact_lower || inexact_upper; }
    void unset_inexact() noexcept { inexact_lower = inexact_upper = false; }

    Move  move;
    Value score            = -VALUE_INFINITE;
    Value prev_score       = -VALUE_INFINITE;
    Value uci_score        = -VALUE_INFINITE;
    bool  inexact_lower    = false;
    bool  inexact_upper    = false;
    bool  prev_score_exact = false;
    int   seldepth         = 0;
    std::array<Move, MAX_PLY + 1> pv{};
    int                            pv_len = 0;
    std::array<Move, MAX_PLY + 1> prev_pv{};
    int                            prev_pv_len = 0;
};

// One search thread's private world. Everything mutable during a search lives
// here except the shared TT and the pool's control flags.
class Worker {
   public:
    Worker(Search& pool, int id) : pool_(pool), id_(id) {}

    // Thread entry point: iterative deepening with aspiration windows.
    void think();

    // Reset per-search state; called by the pool before launching threads.
    void new_search();

   private:
    friend class Search;

    // S: the SearchMode, which set of search constants.
    template <int S>
    Value negamax(Board& board, Stack* ss, Depth depth, Value alpha, Value beta, bool cut_node);
    template <int S>
    Value qsearch(Board& board, Stack* ss, Value alpha, Value beta);
    template <int S>
    void  update_stats(const Board& board, Stack* ss, Move best_move, Depth depth,
                       const Move* quiets, int quiet_count, const Move* captures,
                       int capture_count);

    // Poll the shared stop flag; the main worker additionally enforces the
    // node and hard-time limits for everyone.
    [[nodiscard]] bool should_stop();
    bool               poll_limits();
    Value search_root(Board& board, Stack* ss, Depth depth, Value alpha, Value beta);   // negamax<mode> at the root
    // SolverMode, DeepAnalysisMode (search.cpp)
    bool  search_alone(Board& board, Stack* ss, Move m, Depth sd, Value centre, RootMove& got);
    Value solve_infinite(Board& board, Stack* ss, Depth max_depth);

    // Emit the UCI `info` lines for a completed iteration, one per PV line (main worker only).
    void report_multipv(Depth depth);

    Search& pool_;
    int     id_;

    History history_;

    // This worker's NNUE accumulator stacks (passed to every nnue call: no thread-local lookups).
    nnue::ContextPtr nn_{nnue::context_new()};

    // Relaxed atomic: each worker only writes its own counter (its own cache
    // line); readers (limit checks, info lines) sum across workers.
    std::atomic<std::uint64_t> nodes_{0};

    int   seldepth_  = 0;
    Depth completed_ = 0;  // deepest fully-completed iteration
    Move  best_move_ = Move(Move::NO_MOVE);
    Value root_score_ = VALUE_NONE;            // final ID score (stm-relative); for gengame
    Move  ponder_move_ = Move(Move::NO_MOVE);  // 2nd PV move (expected reply), for `bestmove ... ponder`

    // Best fail-soft score among all *non-best* root moves of the current
    // iteration (VALUE_NONE == not yet set / only one root move). The gap
    // best - second drives the "only move" early exit and the breadth-mode
    // trigger in think().
    Value root_second_ = -VALUE_INFINITE;

    // Nodes each root move consumed during the current iteration. The best
    // move's share of the total measures how *obvious* it is: when the
    // alternatives refute themselves cheaply the share approaches 1. This is
    // the signal the time manager uses; a score gap cannot serve, because
    // non-best root moves are searched with a null window and return a bound
    // that hugs alpha, carrying no information about how far behind they are.
    std::array<Move, MAX_MOVES>          root_mv_{};
    std::array<std::uint64_t, MAX_MOVES> root_cost_{};
    int                                  root_n_ = 0;

    // MultiPV (3.3): one RootMove per legal root move, kept
    // sorted so the PV lines found this iteration lead; pv_idx_ is the line being
    // searched and multipv_ the effective line count, min(MultiPV, #legal). At MultiPV 1
    // every pv_idx_ gate in the search is inert and the node sequence is unchanged.
    std::vector<RootMove> root_moves_;
    int                   pv_idx_  = 0;
    int                   multipv_ = 1;
    int                   null_min_ply_ = 0;                // no null move above this ply (its verification search)
    Move                  only_    = Move(Move::NO_MOVE);   // a sweep line: the root searches this move alone
    bool                  root_restricted_ = false;  // `go searchmoves` narrowed the root

    // Snapshot of the pool's search width, taken once per ID iteration so the
    // widening is stable within an iteration.
    int width_ = 0;

    // Pass-eval: per-iteration snapshot of the tunables (plain ints in the hot path, one
    // consistent set per iteration, like width_).
    std::array<int, 4> pass_{};

    // Triangular PV table: pv_[ply] holds the PV starting at that ply.
    std::array<std::array<Move, MAX_PLY + 1>, MAX_PLY + 1> pv_{};
    std::array<int, MAX_PLY + 1>                           pv_len_{};
};

// The search pool / public facade. UCI talks to this; it fans a `go` out to
// `Threads` workers and joins them again on stop/quit.
class Search {
   public:
    explicit Search(TranspositionTable& tt) : tt_(tt) { set_threads(kDefaultThreads); }
    ~Search();

    Search(const Search&)            = delete;
    Search& operator=(const Search&) = delete;

    static constexpr int kDefaultThreads = SC_DEFAULT_THREADS;
    static constexpr int kMaxThreads     = 64;

    // Resize the worker pool (joins any running search first).
    void set_threads(int n);

    // Launch an asynchronous search of `root` under `limits` on all workers.
    void start(const Board& root, const SearchLimits& limits);

    // Ask the running search to stop as soon as possible (non-blocking).
    void stop();

    // The pondered move was actually played: stop searching on "free" time and
    // begin enforcing the clock budget (measured from the ponder search's start,
    // so the time already spent counts toward this move). Non-blocking.
    void ponderhit();

    // Block until every worker thread has finished.
    void wait();

#if SC_GEN_INLINE
    // Search `root` and return when it is done: with one worker on the calling thread, else start() + wait().
    void run(const Board& root, const SearchLimits& limits);
#endif

    // SolverMode, DeepAnalysisMode (UCI). Joins any running search.
    void set_mode(SearchMode mode);
    [[nodiscard]] SearchMode mode() const noexcept { return mode_; }

    // Reset game-specific state (all workers' histories). Called on `ucinewgame`.
    void new_game();

    [[nodiscard]] bool searching() const noexcept { return searching_.load(std::memory_order_acquire); }

    // In-engine game generator accessors: the main worker's result after wait().
    // best_move == NO_MOVE means the searched position was checkmate/stalemate.
    [[nodiscard]] Move  gen_best_move()  const { return workers_[0]->best_move_; }
    [[nodiscard]] Value gen_root_score() const { return workers_[0]->root_score_; }

   private:
    friend class Worker;

    // Sum of all workers' node counters (approximate while searching).
    [[nodiscard]] std::uint64_t total_nodes() const;

    TranspositionTable& tt_;

    std::vector<std::unique_ptr<Worker>> workers_;
    std::vector<std::unique_ptr<SearchThread>> threads_;
    // F1: threads_ holds a PERSISTENT pool (spawned in set_threads, joined on shutdown)
    // instead of per-go threads. start() signals the pool; wait() blocks on completion.
    // Avoids creating threads and first-touching each worker's ~1 MB thread_local
    // accumulator stack on every `go`. Search results are unchanged (acc_reset +
    // new_search re-initialise all per-search state at the root), so it is bit-identical.
    std::mutex               pool_mu_;
    std::condition_variable  pool_start_cv_;
    std::condition_variable  pool_done_cv_;
    std::vector<char>        pool_go_;        // per-worker start flag (char, not vector<bool>)
    int                      pool_active_ = 0;// workers still in think()
    bool                     pool_quit_   = false;
    void pool_loop(int id);
    void pool_spawn();
    void pool_shutdown() noexcept;

    std::atomic<bool> stop_{true};        // true == search should unwind now
#if SC_STOP_D1
    std::atomic<bool> stop_req_{false};   // a `stop` waiting for depth 1; the main worker raises stop_
#endif
    std::atomic<bool> searching_{false};  // true between start() and bestmove
    std::atomic<bool> pondering_{false};  // true while searching on the opponent's clock
                                          // (go ponder); time limits are not enforced
                                          // until ponderhit() clears it

    // Adaptive search width (v0.7): a continuous 0..~160 fixed-point value
    // (128 ~= one full ply of LMR widening) set by the main worker between
    // iterations from root-position character (see search.cpp banner); read by
    // every worker at its next iteration. 0 == prune exactly like v0.6.
    std::atomic<int> width_{0};

    SearchMode   mode_ = kModeNormal;     // written only while no search runs
    // SolverMode's work on single root moves: the queue of (depth, move) tasks and each move's result, and what the
    // rounds of Worker::solve_infinite() share (written by the main worker alone, between two sync() calls).
    struct RootSweep {
        std::mutex            mu;      // guards moves and depth
        std::vector<RootMove> moves;
        std::vector<Depth>    depth;
        std::atomic<int>      next{0};

        std::vector<std::pair<Move, std::int64_t>> slots;   // the moves to search one by one, and for how many ms
        std::vector<RootMove>     order;                     // the root order the lines are searched from
        int                       round = 0;
        bool                      win = false, quit = false, done = false;
        std::atomic<std::int64_t> cut_ms{0};                 // the current part ends here (0: no limit)

        std::mutex              sync_mu;
        std::condition_variable sync_cv;
        int                     waiting = 0;
        std::uint64_t           met     = 0;
        // Every worker waits here until all n have come.
        void sync(int n) {
            std::unique_lock<std::mutex> lk(sync_mu);
            const std::uint64_t          at = met;
            if (++waiting == n) {
                waiting = 0;
                ++met;
                sync_cv.notify_all();
            } else {
                sync_cv.wait(lk, [&] { return met != at; });
            }
        }
        void reset() {
            moves.clear();
            depth.clear();
            slots.clear();
            order.clear();
            next.store(0, std::memory_order_relaxed);
            round = 0;
            win = quit = done = false;
            cut_ms.store(0, std::memory_order_relaxed);
            waiting = 0;
        }
    } sweep_;
    Board        root_;
    SearchLimits limits_;
    TimeBudget   budget_;
    // Written by the UCI thread at start and at ponderhit while the main worker reads it.
    std::atomic<TimePoint> start_time_{};
};

}  // namespace engine
