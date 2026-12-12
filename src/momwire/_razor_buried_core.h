// razor2p's BURIED fill in C++ (momwire#1512 step 3): the matrix of a deck
// with wires below a GN 0 / GN 2 ground, the same bits as
// `RazorSolver._assemble_Z_crossing` / `_assemble_Z_below_plane`. No Python.
//
// A built `Front` whose `buried` route is set (`_refuse_buried_geometry`)
// fills medium by medium, in `_assemble_Z_crossing`'s order:
//
//   1. the ABOVE medium on its own sub-geometry (`_medium_geometry`: its
//      segments, the bases it owns, each crossing tent's above wing as a half
//      tent whose other wing is a ghost at sigma = 0, T2 chopped at the node),
//      over the composing ground: `Z_a = D_a - (C2 img_a + Q_a)`;
//   2. `Z = 0; Z[rows_a, rows_a] += Z_a`;
//   3. the BELOW medium, folded window by window:
//      `Z[rows_b, rows_b] += D_b - (A_m img_b + Q_b)`;
//   4. per source radius, the forward cross block (below sources), then the
//      reversed one (above sources): `Z -= t`;
//   5. the node charges into the crossing tents' columns;
//   6. the loading on the full geometry.
//
// A wholly-buried deck is `_assemble_Z_below_plane` on the whole geometry.
//
// This header grows stage by stage (momwire#1512 B2-B5); `BuriedStages`
// reports how far a fill got, for the gates (`scripts/core_split/
// buried_z_compare.py`), which compare each stage's matrix with Python's.
#pragma once

#include "_razor_front_core.h"
#include "_razor_solve_core.h"

#include <memory>
#include <string>
#include <vector>

namespace mw {
namespace razor {

// One medium's own fill (`_medium_geometry`'s (geom, rows, chop)): a Front
// over the sub-geometry, prepared, and each sub-row's basis in the FULL
// geometry.
struct MediumPart {
    std::unique_ptr<Front> front;
    std::vector<int64_t> rows;
};

// `_medium_geometry(geom, side)` and `_assemble_Z_prepare(geom_side,
// chop=chop_side, loading=False)` over a built buried Front. `below` picks
// the side. The above side's front carries the composing ground.
MediumPart medium_part(const Front &f, bool below);

// The stages a buried fill reached, column-major (n_basis, n_basis) each, in
// `buried_z_compare.py`'s names. `reached` lists them in order; the last one
// reached is what the fill stopped at.
struct BuriedStages {
    std::vector<std::string> reached;
    std::vector<std::vector<cd>> z;
};

// Fill `f`'s buried matrix as far as this build serves it, recording each
// stage. Returns "" when the whole matrix (loading included) was filled into
// `out` (column-major, n_basis^2), else the name of the first stage not
// served.
std::string fill_buried(const Front &f, std::vector<cd> &out, BuriedStages *stages,
                        uintptr_t cancel_flag);

// A RESTRICTED buried fill (momwire#2351, the sector routes' rows): only the
// basis rows `zrow` keeps (`zrow[m]` the compact row of basis m, -1 where it
// is not kept; `zrow` has n_basis entries), into `out`, (m, n_basis) row-
// major and zeroed by the caller -- `RazorSolver._compute_Z_operator(rows=,
// compact=True)`'s layout. Every kept row is the dense fill's (`fill_buried`)
// row bit for bit, so Python's restricted fill's: each medium's own block is
// filled on the medium rows whose full row is kept (the dense windows cut to
// them, `SolveContext::fill_rows`) and added into the zero target above then
// below; the cross blocks and node charges come from the crossing table's
// restricted serve (`KeptRows`, `replay` as Python's `_table_replay_kw`)
// when `cheb` asks for it and the table serves, else -- when `direct` -- from
// the shipped cross blocks over the kept rows (`cross` then says why), or the
// fill stops with "cross-" + why; the loading last, when `loading` (False
// leaves it to the caller's `_load_in_place`).
//
// The shipped blocks' kept rows are the DENSE fill's; Python's own restricted
// cross blocks (the table off or not serving) are not those bit for bit on
// every deck (1.5e-15 of Z on test_razor_sector_2323's r3), so RazorSolver
// asks `direct` false and leaves those fills to its own route.
struct BuriedRows {
    const int64_t *zrow = nullptr;
    int64_t m = 0;
    bool cheb = true;
    bool replay = true;
    bool loading = true;
    bool direct = true;
    // The shipped cross blocks' near-interface levers, as the Python fill's
    // scopes set them (`_near_interface.levers_scope`), and the column
    // twin's L1 for the table route (`razor_crossing_cheb`'s).
    bool factored_columns = false, height_sheet_recal = false, crossing_sheet_retune = false;
    // Out: what took the cross terms ("table", "small", "declined", "off" --
    // the last three then took the shipped blocks; "none" on a deck with no
    // cross terms) and the below table's radius the remainder asked for.
    std::string cross;
    double below_r1 = 0.0;
};
// "" when `out` was filled, else why not: what is missing (the below table),
// or the table not serving the cross terms under `direct` false.
std::string fill_buried_rows(const Front &f, BuriedRows &r, cd *out, uintptr_t cancel_flag);

// Steps 4-5 alone on a built crossing Front, at wavenumber `k`, by the opt-in
// `crossing_cheb`'s table route (`crossing_blocks_cheb`): the cross blocks and
// the node charges added into `z` (column-major, n_basis^2). False, and `z`
// untouched, for a Front with no wire on each side or a deck that declines
// the table, or one under its size scope (`*small`, when given, then set).
// RazorSolver's route to the feature (`razor_crossing_cheb`).
// `kept` (momwire#2323): a restricted fill's rows (`crossing_blocks_cheb`).
struct KeptRows;
bool crossing_terms_cheb(const Front &f, double k, cd *z, uintptr_t cancel_flag, bool *small = nullptr,
                         const KeptRows *kept = nullptr);

}  // namespace razor
}  // namespace mw
