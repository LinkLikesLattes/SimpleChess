#pragma once

// -----------------------------------------------------------------------------
// hce.hpp -- hand-crafted evaluation for the SC_HCE label build (see hce.cpp).
//
// Contract: evaluate() returns a score in centipawns from the perspective of the
// side to move (positive == good for the mover), symmetric under colour mirroring.
// Only defined when the build sets SC_HCE=1; playing builds never call it.
// -----------------------------------------------------------------------------

#include "types.hpp"

#ifndef SC_HCE
#define SC_HCE 0
#endif

namespace engine::hce {

[[nodiscard]] Value evaluate(const Board& board);

}  // namespace engine::hce
