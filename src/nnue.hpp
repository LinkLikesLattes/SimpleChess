#pragma once

// -----------------------------------------------------------------------------
// nnue.hpp
//
// NNUE evaluation: the engine's only evaluation, in side-to-move-relative
// centipawns. Inputs are king-bucketed (10 buckets, horizontally mirrored)
// piece-square features plus piece-threat and pawn-pair features; the feature
// transformer feeds a pairwise-activated hidden layer and three small layers
// selected by one of 8 material output buckets. The playing net is the int8
// ".scn5" format; the trainer's float export ".scn4" also loads (it drives the
// self-play labeler). The search keeps the feature-transformer accumulator
// incrementally (acc_make / acc_unmake below); outside a search, evaluate()
// recomputes it from the board.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>

#include "types.hpp"

// SC_V4 = 1: the SCNNUEv4 network (src/nnue_v4.cpp; nets SCNNUEv4-<date>.scnnue, float .scnnuefl) in place of
// the one described above. Default: on from engine major 4 (the VERSION file), so a 4.x build cannot load a
// 3.x net or the reverse; `make V4=1` / `make V4=0` choose explicitly. The interface below is the same for both.
#ifndef SC_V4
#if defined(SC_NET_MAJOR) && SC_NET_MAJOR >= 4
#define SC_V4 1
#else
#define SC_V4 0
#endif
#endif

namespace engine::nnue {

// Load a .scn5 network from disk. Returns true on success and false on failure.
// On failure the engine keeps the previously loaded net, if any. There is no
// hand-crafted-eval fallback in 3.0.0: startup aborts if no net can be loaded at
// all, so once running, a net is always present.
bool load(const std::string& path);
// The same by path: on Windows the file is opened by its wide name, so a folder named outside the ANSI
// code page works.
bool load(const std::filesystem::path& path);

// Same loader over an in-memory image of a net file (the embedded net, embed_net.hpp).
bool load_memory(const void* data, std::size_t size);

// True once a network is loaded and evaluate() will use it.
[[nodiscard]] bool loaded() noexcept;

// Static evaluation in centipawns from the side-to-move's POV. Precondition:
// loaded() is true.
[[nodiscard]] Value evaluate(const Board& board);

// Static eval of the position with the side to move flipped (the position after a pass),
// returned from the ORIGINAL side to move's point of view: "our score if we had to pass".
// Reads the same accumulator (and the same output bucket) as evaluate(); only the L1 input
// order and the sign differ, so it costs pairwise + L1 + body and no accumulator work.
// Precondition: loaded(), and the side to move is NOT in check (the flipped position would
// be illegal and the value meaningless). See dev-notes/NOVELTY_CANDIDATES.md #1.
[[nodiscard]] Value evaluate_pass(const Board& board);

// -----------------------------------------------------------------------------
// Per-thread incremental state. A search worker owns one Context and passes it to every
// call below (no thread-local lookups on the hot path). Each function also has a
// context-free form that uses the calling thread's own context (UCI debug commands).
// -----------------------------------------------------------------------------
struct Context;
[[nodiscard]] Context* context_new();
void context_free(Context* c);
struct ContextDeleter {
    void operator()(Context* c) const noexcept { context_free(c); }
};
using ContextPtr = std::unique_ptr<Context, ContextDeleter>;

[[nodiscard]] Value evaluate(Context& c, const Board& board);
[[nodiscard]] Value evaluate_pass(Context& c, const Board& board);
void prefetch_eval(std::uint64_t key);   // the eval cache's slot for a child position
void eval_cache_clear();                 // a new game or net: the next search starts with none
void eval_cache_resize(int threads);     // the size per thread (SC_EVC_BITS); no search may be running
void acc_reset(Context& c, const Board& board);
void acc_make(Context& c, const Board& before, Move m);
void acc_unmake(Context& c);
void acc_clear(Context& c);
void acc_make_null(Context& c);
void acc_unmake_null(Context& c);

// -----------------------------------------------------------------------------
// Incremental accumulator. The search maintains it around
// make/unmake so evaluate() reads a persisted BASE accumulator instead of
// rebuilding it from scratch every call. If these are never called, evaluate()
// transparently falls back to full recompute (correctness preserved), so the
// hooks can be added incrementally. Each search thread owns its own stack.
// -----------------------------------------------------------------------------

// Full refresh at `board`, resetting this thread's stack to ply 0. Call at the
// top of each search (root) before descending.
void acc_reset(const Board& board);

// Push an incremental update for move `m` about to be made on `before`. Call
// immediately BEFORE board.makeMove(m).
void acc_make(const Board& before, Move m);

// Pop the last pushed accumulator. Call immediately AFTER board.unmakeMove(m).
void acc_unmake();

// Drop this thread's incremental state: evaluate() recomputes from the board again. For callers
// outside the search (debug commands) that used acc_reset and must not leave a stale base behind.
void acc_clear();

// Null move: position unchanged, only side-to-move flips. Call around
// makeNullMove / unmakeNullMove.
void acc_make_null();
void acc_unmake_null();


}  // namespace engine::nnue
