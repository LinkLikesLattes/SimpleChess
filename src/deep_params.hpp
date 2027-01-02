// -----------------------------------------------------------------------------
// deep_params.hpp
//
// The search constants of DeepAnalysisMode (UCI option, off by default), for analysis at minutes per move: those of
// SolverMode (solver_params.hpp), except the ones named here: razoring, ProbCut, futility and SEE pruning of quiets
// are off. Reverse futility and late move pruning stay: without them the same depth takes 4 and 2 times the nodes, and
// 96 puzzles of hard.epd at 90 s, 1 thread, gave 55 solved with both off, 56 with only late move pruning off, 62 with
// both kept (SolverMode, which is tuned on those puzzles: 65).
// A tuning build has each constant as "Deep<Name>", so a rule can be put back for a test.
// -----------------------------------------------------------------------------
#pragma once

#include "solver_params.hpp"

namespace engine::deep {

using namespace ::engine::solver;   // a name declared below hides SolverMode's

inline constexpr Param kRootSweepInfinite{20, 0, 40};      // every root move alone to this depth first (SolverMode: 13)
inline constexpr Param kRazorMaxDepth{0, 0, 8};            // razoring: off
inline constexpr Param kProbCutMinDepth{1000, 3, 1000};    // ProbCut: off
inline constexpr Param kFutilityMaxDepth{0, 0, 16};        // futility pruning of quiets: off
inline constexpr Param kSeeQuietMargin{10000, 10, 10000};  // SEE pruning of quiets: off (kSeeNever, search.cpp)

}  // namespace engine::deep
