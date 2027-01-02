// -----------------------------------------------------------------------------
// tune.hpp
//
// Search constants that SPSA tunes. A normal build (SC_TUNE=0) makes each one a
// constexpr int, so the generated code is what the literal would give. A tuning
// build (-DSC_TUNE=1) makes each a plain int registered under its name minus the
// leading 'k' (kRazorMargin -> RazorMargin): `uci` advertises it as a spin option
// and setoption changes it between searches, never during one. Both engines of a
// tuning match run the same binary, so the cost of reading the values from memory
// cancels out.
// -----------------------------------------------------------------------------
#pragma once

#include <ostream>
#include <string>
#include <string_view>

#include "deep_params.hpp"
#include "solver_params.hpp"

#ifndef SC_TUNE
#define SC_TUNE 0
#endif

namespace engine::tune {

// Register a tunable (tuning builds call this at static initialisation).
bool add(const char* name, int* value, int lo, int hi);

// Register a gated tunable: six cells (see SC_PARAM6), each under "<name>_m<b>e<e>".
bool add6(const char* name, int* values, int lo, int hi);

// Called after every successful set(), e.g. to rebuild a table derived from tunables.
void on_change(void (*fn)());

// Set a tunable by name (case-insensitive), clamped to its range. False for an
// unknown name, which in a normal build is every name.
bool set(std::string_view name, int value);

// The `option name ...` lines of the registered tunables (none in a normal build).
void options(std::ostream& out);

}  // namespace engine::tune

// Every constant is indexed by the search mode (SearchMode, search.hpp): [0] normal play, [1] SolverMode, the value of
// the same name in solver_params.hpp, [2] DeepAnalysisMode, deep_params.hpp. Search code is a template on the mode, so
// in a normal build all are constants. A tuning build registers [1] as "Solver<Name>" and [2] as "Deep<Name>".
#if SC_TUNE
#define SC_PARAM(var, def, lo_, hi_)                                                                     \
    int        var[3] = {def, ::engine::solver::var.v, ::engine::deep::var.v};                         \
    const bool var##_registered = ::engine::tune::add(&#var[1], &var[0], lo_, hi_) &&                    \
        ::engine::tune::add(("Solver" + std::string(&#var[1])).c_str(), &var[1], ::engine::solver::var.lo, ::engine::solver::var.hi) && \
        ::engine::tune::add(("Deep" + std::string(&#var[1])).c_str(), &var[2], ::engine::deep::var.lo, ::engine::deep::var.hi);
#else
#define SC_PARAM(var, def, lo_, hi_) constexpr int var[3] = {def, ::engine::solver::var.v, ::engine::deep::var.v};
#endif

// A gated constant (SPSA 4): one value per cell = 2 x material band + eval band, material band by the men on the
// board (0: 3-11, 1: 12-23, 2: 24-32), eval band by the node's static eval (0: |eval| < 100 cp or in check,
// 1: |eval| >= 100 cp). The six defaults are in cell order m0e0, m0e1, m1e0, m1e1, m2e0, m2e1; a tuning build
// advertises each cell as "<name>_m<b>e<e>" (kRFPMargin cell 3 -> RFPMargin_m1e1).
#define SC_CELLS6(p) {p.v[0], p.v[1], p.v[2], p.v[3], p.v[4], p.v[5]}
#if SC_TUNE
#define SC_PARAM6(var, d0, d1, d2, d3, d4, d5, lo_, hi_)                                                 \
    int        var[3][6] = {{d0, d1, d2, d3, d4, d5}, SC_CELLS6(::engine::solver::var), SC_CELLS6(::engine::deep::var)}; \
    const bool var##_registered = ::engine::tune::add6(&#var[1], var[0], lo_, hi_) &&                    \
        ::engine::tune::add6(("Solver" + std::string(&#var[1])).c_str(), var[1], ::engine::solver::var.lo, ::engine::solver::var.hi) && \
        ::engine::tune::add6(("Deep" + std::string(&#var[1])).c_str(), var[2], ::engine::deep::var.lo, ::engine::deep::var.hi);
#else
#define SC_PARAM6(var, d0, d1, d2, d3, d4, d5, lo_, hi_)                                                 \
    constexpr int var[3][6] = {{d0, d1, d2, d3, d4, d5}, SC_CELLS6(::engine::solver::var), SC_CELLS6(::engine::deep::var)};
#endif
