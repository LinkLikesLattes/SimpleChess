// -----------------------------------------------------------------------------
// solver_params.hpp
//
// The search constants of SolverMode (UCI option, off by default): one entry for every
// SC_PARAM / SC_PARAM6 of search.cpp, under the same name. Tuned on puzzles solved per
// second (tools/tune/spsa_solver.py), not on games, and written by tools/tune/bake.py --solver.
// lo and hi are the range of the "Solver<Name>" option of an SC_TUNE build; they are wider
// than normal play's, so a pruning rule can be tuned all the way off.
// -----------------------------------------------------------------------------
#pragma once

namespace engine::solver {

struct Param  { int v, lo, hi; };
struct Param6 { int v[6], lo, hi; };   // the gate cells of SC_PARAM6 (tune.hpp)

inline constexpr Param  kRootSweepDepth{10, 0, 40};
inline constexpr Param  kRootSweepInfinite{13, 0, 40};
inline constexpr Param  kIIRMinDepth{2, 2, 64};
inline constexpr Param  kRazorMaxDepth{0, 0, 8};
inline constexpr Param  kRazorMargin{311, 50, 1600};
inline constexpr Param  kRFPMaxDepth{7, 0, 16};
inline constexpr Param6 kRFPMargin{{70, 70, 70, 70, 70, 70}, 20, 400};
inline constexpr Param  kRFPImproving{82, 0, 200};
inline constexpr Param  kNMPMinDepth{2, 1, 64};
inline constexpr Param6 kNMPBase{{4, 4, 4, 4, 4, 4}, 1, 8};
inline constexpr Param  kNMPDepthDiv{7, 2, 16};
inline constexpr Param  kNMPEvalDiv{355, 50, 600};
inline constexpr Param  kNMPFewMoves{7, 0, 64};
inline constexpr Param  kNMPVerifyDepth{10, 0, 64};
inline constexpr Param  kWalledQueen{1200, 0, 2500};
inline constexpr Param  kProbCutMinDepth{5, 3, 64};
inline constexpr Param  kProbCutMargin{316, 50, 800};
inline constexpr Param  kSingularMinDepth{8, 4, 20};
inline constexpr Param  kSingularBetaMul{59, 4, 96};
inline constexpr Param  kLmpBase{7, 0, 64};
inline constexpr Param6 kLmpMul{{20, 20, 20, 20, 20, 20}, 4, 160};
inline constexpr Param  kFutilityMaxDepth{9, 0, 16};
inline constexpr Param  kFutilityBase{103, 0, 900};
inline constexpr Param6 kFutilityPerDepth{{146, 146, 146, 146, 146, 146}, 30, 600};
inline constexpr Param  kSeeGateMaxDepth{8, 0, 14};
inline constexpr Param  kSeeQuietMargin{50, 10, 600};
inline constexpr Param  kSeeCaptureMargin{185, 30, 900};
inline constexpr Param  kQsFutilityMargin{150, 50, 1500};
inline constexpr Param  kAspirationDelta{7, 5, 80};
inline constexpr Param  kLmrBase{70, -50, 250};
inline constexpr Param  kLmrDiv{310, 120, 900};
inline constexpr Param6 kLmrGate{{-81, -81, -81, -81, -81, -81}, -3072, 1024};
inline constexpr Param  kLmrNotImproving{1063, 0, 3072};
inline constexpr Param  kLmrCutNode{2061, 0, 4096};
inline constexpr Param  kLmrPvNode{972, 0, 3072};
inline constexpr Param  kLmrGivesCheck{1590, 0, 4096};
inline constexpr Param  kLmrTactical{1758, 0, 4096};
inline constexpr Param  kLmrHistDiv{6940, 2048, 32768};
inline constexpr Param  kHistBonusMul{189, 32, 400};
inline constexpr Param  kHistBonusSub{76, 0, 400};
inline constexpr Param  kHistBonusMax{1575, 400, 4000};
inline constexpr Param  kHistMalusScale{1162, 256, 2048};
inline constexpr Param  kCorrUpdBest{99, 16, 320};
inline constexpr Param  kCorrUpdNoBest{146, 16, 480};
inline constexpr Param  kBreadthMax{57, 0, 192};
inline constexpr Param  kBreadthGapRange{77, 20, 200};
inline constexpr Param  kBreadthScoreRange{205, 50, 500};

}  // namespace engine::solver
