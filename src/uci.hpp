#pragma once

// -----------------------------------------------------------------------------
// uci.hpp
//
// The UCI (Universal Chess Interface) front end. It owns the engine's persistent
// state — the transposition table, the current board, and the search worker —
// and translates the text protocol a GUI speaks into calls on those objects.
//
// The design keeps the main (reader) thread free of search work: `go` hands off
// to the Search worker thread, so `stop`, `isready`, and `quit` remain responsive
// while a search is in flight.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <filesystem>
#include <sstream>
#include <string>

#include "book.hpp"
#include "search.hpp"
#include "tt.hpp"
#include "types.hpp"
#include "version.hpp"  // kEngineName / kEngineAuthor / kEngineVersion

namespace engine {

// A `position` command that is the last one's text followed by more moves applies only those moves to the board,
// which still holds the last position: no full parse, no replay. The board, history included, ends as a full replay
// leaves it. Anything else replays in full. On everywhere (C2: x86 88 -> 41 us a command; NEON 74 -> 38 us).
#ifndef SC_POS_TAIL
#define SC_POS_TAIL 1
#endif

class UCI {
   public:
    // `exe_dir` anchors the default opening-book search (see try_load_default_book).
    explicit UCI(std::filesystem::path exe_dir);

    // Read commands from stdin until `quit` (or EOF). Blocks the calling thread.
    void loop();

   private:
    void handle_uci() const;
    void apply_mode();   // after a change of SolverMode or DeepAnalysisMode
    void handle_isready() const;
    void handle_newgame();
    void handle_setoption(std::istringstream& is);
    void handle_position(std::istringstream& is);
    void handle_go(std::istringstream& is);
    void handle_gengame(std::istringstream& is);  // in-engine self-play game generation
    void handle_revgame(std::istringstream& is);  // in-engine reverse-analysis labelling of one game
    void handle_perft(std::istringstream& is);    // debug: bulk-counted perft of the current position
    void handle_print() const;

    // Parse a FEN into `out` in the current mode: the plain FEN parser when UCI_Chess960 is
    // off (K/Q/k/q only, as before 3.2), the X-FEN parser when it is on (K/Q = the outermost
    // rook, A-H/a-h Shredder file letters, sets the board's chess960 flag). `out` is only
    // assigned on success; a FEN without both kings is rejected.
    bool set_fen(Board& out, std::string_view fen) const;

    void try_load_default_net();

    TranspositionTable tt_;
    Search             search_;
    Board              board_;
    Book               book_;
    std::filesystem::path exe_dir_;

    // Options (mirrors the `option` lines emitted on `uci`).
    std::size_t hash_mb_       = SC_DEFAULT_HASH;     // "Hash", in MB
    int         threads_       = SC_DEFAULT_THREADS;  // "Threads" — Lazy SMP worker count
    int         move_overhead_ = 30;    // "Move Overhead", in ms
    bool        ponder_        = false; // "Ponder"
    bool        own_book_      = false; // "OwnBook" — opt-in; no book ships or loads by default
    bool        solver_mode_   = false; // "SolverMode"
    bool        deep_mode_     = false; // "DeepAnalysisMode" — with both on, this one is the mode
    bool        chess960_      = false; // "UCI_Chess960" — read by the NEXT position/gengame
                                        // (lazy, as GUIs expect); never re-sets the current board
    int         multipv_       = 1;     // "MultiPV" — principal variations to report (analysis)

    // The en-passant square of the Polyglot book key: the square the last double pawn push passed over, or a FEN's
    // en-passant field as written, legal capture or not. board_ records it only when the capture is legal; the
    // Polyglot format hashes its file whenever a pawn of the side to move stands beside the pushed pawn.
    Square book_ep_ = Square::NO_SQ;

#if SC_POS_TAIL
    // The last `position` command that set board_: its text after "position" up to the last token the board reflects
    // (the FEN or startpos, "moves" if it was read, the moves applied), whether "moves" is in it, the moves applied and
    // the mode. Dropped by `ucinewgame`, which resets board_.
    std::string pos_text_;
    bool        pos_moves_ = false;
    int         pos_count_ = 0;
    bool        pos_960_   = false;
    bool        pos_valid_ = false;
#endif
};

}  // namespace engine
