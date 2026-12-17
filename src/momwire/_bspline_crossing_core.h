// momwire#1517 step 4b-2: bs2's crossing serve in C++ (`_crossing_fill`'s
// `cross_complete_block_split` and `self_completions` over the B-spline
// basis, composed into Z as `compute_Z_operator_buried` composes them),
// Python-free. The pieces razor's crossing core has are shared through
// `_crossing_shared_inline.h`; the split's cluster partition, its direct
// groups and the self completions are here.
#pragma once

#include "_bspline_fill_core.h"
#include "_near_interface_eval.h"  // `ni_eval::ChebSize` (crossing_cheb's size scope)

#include <complex>
#include <cstdint>
#include <vector>

namespace mw {
namespace bspline {

// The stages a test hook reads back: the main sandwich (`_main_split`, c1
// folded), the cross block after the ends and the corner, and the self
// completions alone; each (n_basis, n_basis) C order.
struct CrossingStages {
    std::vector<cdouble> t_main, t_ab, completions;
};

// `compute_Z_operator_buried`'s crossing branch: on a one-radius deck the
// cross block `t` (above rows x below columns), `Z -= t; Z -= t.T`, then the
// self completions accumulated into Z; at a TWO-RADIUS node (`a_below` > 0,
// antennaknobs plan U5) the two blocks at their radii, `Z -= t_above; Z -=
// t_below.T`, and the two-radius completions, `a_wire` then the smaller
// radius (the axes'). `a_idx` / `b_idx` the above / below segments.
// `wire_radius` (the per-wire radii, two-radius nodes only) is
// `CrossingContext.wire_radius`: a below wire whose radius is not `a_below`
// keeps it for its line tests (momwire#2192, `below_line_groups`). `detached`
// (`CrossingContext.detached`, momwire#2354): the deck has no crossing node,
// so an above wire whose radius is not `a_above` keeps it too
// (`above_line_groups`); at a node every above row takes `a_above`. Throws
// FrontNotPorted for what is not ported (a far block the split factors by ACA).
void crossing_serve(std::vector<cdouble> &Z, const Geometry &g, const Basis &b, double a_wire,
                    const BuriedMedium &bm, double ground_z, double omega, double mu, double eps,
                    const std::vector<int64_t> &a_idx, const std::vector<int64_t> &b_idx,
                    const nec5::NumpyLinalg &np, CrossingStages *stages = nullptr,
                    double a_above = 0.0, double a_below = 0.0,
                    const std::vector<double> *wire_radius = nullptr, bool detached = false);

// The opt-in feature `crossing_cheb` (`ni_eval::Features::crossing_cheb`):
// `crossing_serve` whose memos take every fresh row from one crossing table
// for the fill (`ni_eval::CrossingCheb`, `Memo::cheb`) instead of the column
// twin and the sheets; the quadrature, the memo order and the contraction
// are the shipped serve's. Into Z at element (r, c) = r * ds0 + c * ds1, so
// a caller's matrix in either order is written in place. False, and Z
// untouched, when the deck declines the table (its extents, or the rows it
// asks, past a table's limits): the caller fills the shipped way.
// `crossing_serve` takes this route itself when the active features have
// it on. `cancel_flag` (an int32 the caller may set) aborts the table's twin
// calls with `ni_core::Aborted`. A serve under the size scope
// (`ni_eval::crossing_cheb_in_scope` over `cheb_size`) builds no table
// and returns false too, with `*small` (when given) set.
//
// A RESTRICTED fill (momwire#2320, the sector routes' `rows=`): `keep[r]`
// marks the basis rows the fill keeps and `zrow[r]` is row r's row of Z (-1
// off them), so Z may hold the kept rows alone. Every kept row is the square
// serve's row bit for bit, and only the kernel pairs a kept row reads are
// looked up and contracted; every pair the square serve asks still reaches
// the table's `preload`, because what the table builds, and so every value it
// returns, depends on what each call asks. Never keyed (`pair_reuse`'s class
// map): the caller declines that.
bool crossing_serve_cheb(cdouble *Z, int64_t ds0, int64_t ds1, const Geometry &g, const Basis &b, double a_wire,
                         const BuriedMedium &bm, double ground_z, double omega, double mu, double eps,
                         const std::vector<int64_t> &a_idx, const std::vector<int64_t> &b_idx,
                         const nec5::NumpyLinalg &np, CrossingStages *stages, double a_above, double a_below,
                         const std::vector<double> *wire_radius, uintptr_t cancel_flag, bool *small = nullptr,
                         const std::vector<char> *keep = nullptr, const int64_t *zrow = nullptr,
                         bool detached = false);

// `crossing_cheb`'s size measure for bs2's serve: the quadrature nodes
// `axis_of` lays on the above segments and on the below segments
// (`_crossing_fill.axis_data(ctx, a_idx)` and `(ctx, b_idx)` in Python),
// and those of each on segments with an end on the plane, counted without
// building either axis. Counted at the axes' own orders, without
// `Geometry::near_factor`'s raise (momwire#2354 follow-up), so the raise
// moves no deck between the table and the shipped route.
ni_eval::ChebSize cheb_size(const Geometry &g, const std::vector<int64_t> &a_idx, const std::vector<int64_t> &b_idx,
                            double ground_z, double a_wire);

// `_crossing_fill.near_plane_factor` over the geometry's segments, `below`
// per segment: the value for `Geometry::near_factor` (momwire#2354
// follow-up) on a deck with no crossing node; empty when nothing is raised.
std::vector<int64_t> near_plane_factor(const Geometry &g, const std::vector<char> &below, double ground_z);

// momwire#2237 step 1b: the two-radius pairs whose above block took the
// below block's main sandwich (one radius, every below wire at it), those
// that evaluated it again, and the rows the shared main's restricted memo
// held, summed over the process since the last reset
// (`_crossing_fill._ROUTES`' two_radius_main_shared / _twice).
struct TwoRadiusRoutes {
    int64_t main_shared, main_twice, rows_held;
};
TwoRadiusRoutes two_radius_routes();
void reset_two_radius_routes();
// momwire#2237 step 6, `pair_reuse`'s keyed cross family in the C++ crossing
// serve: the main sandwiches that keyed their triples and those that
// declined (`_keyed_pays`), the far blocks each route took (every
// `main_split`, keyed or not), and what the keyed tables did -- the
// counters of `_crossing_fill._ROUTES` and `_TRIPLE_KEY_STATS` (bar
// peak_classes), summed over the process since the last reset.
struct CrossTripleRoutes {
    int64_t keyed_main_splits = 0, keyed_declined = 0, far_aca_blocks = 0, far_dense_blocks = 0;
    int64_t calls = 0, asked = 0, distinct = 0, classes = 0, merged = 0, evaluated = 0;
    int64_t sample_rows = 0, sample_classes = 0;
};
CrossTripleRoutes cross_triple_routes();
void reset_cross_triple_routes();
// TEST-ONLY: false evaluates the main twice at one radius too (the path the
// bit-identity gate compares against); returns the previous setting.
bool set_share_two_radius_main(bool on);
// TEST-ONLY: false runs a `pair_reuse` fill without the keyed cross family
// (`_crossing_fill._KEYED_CROSS`); returns the previous setting.
bool set_keyed_cross(bool on);
// momwire#2380, the serve's bookkeeping, per process since the last reset:
// the split plans (a `main_split`'s geometry-only work, held per geometry)
// served from the store, recorded, stored, evicted and too large to hold;
// the fills that could not hold one (keyed, restricted, without the table,
// or with the store switched off); the plans and bytes the store holds now;
// the direct groups sandwiched by output row; the self completions' end
// sums formed by a team; and the team a serve would have now (the pool cap
// held to OpenMP's, which a test worker may pin to one).
// momwire#2338, the restricted fill's whole-deck bookkeeping: the far blocks
// it skipped (no kept row reads them and the table is settled where they
// could sample), those of them the extent tree answered (`tree_settled`)
// and the unread blocks it found unsettled; the direct specs no kept entry
// reads and those whose points were not formed (their extent settled); and
// the far-block route decisions answered before every rho was counted
// (`dense_beats_aca`'s early exit, square fills included); and the bounding
// boxes that settled a sub-block whole (`range_settled`).
struct ServeBookkeeping {
    int64_t plan_hits = 0, plan_recorded = 0, plan_stored = 0, plan_evicted = 0, plan_oversize = 0,
            plan_ineligible = 0, plans_held = 0, plan_bytes = 0, plan_budget = 0, team_groups = 0,
            team_end_sums = 0, team = 0;
    int64_t far_skipped = 0, far_range_skipped = 0, far_point_checks = 0, direct_unread = 0,
            direct_range_skipped = 0, aca_early = 0, range_hits = 0;
};
ServeBookkeeping serve_bookkeeping(bool reset);
// TEST-ONLY: drops every stored split plan.
void clear_split_plans();
// TEST-ONLY: false neither takes nor stores a split plan; returns the
// previous setting.
bool set_split_plans(bool on);
// TEST-ONLY: the store's budget in bytes (negative: the shipped one); returns
// the previous budget. Plans already held are trimmed at the next store.
int64_t set_split_plan_budget(int64_t bytes);
// TEST-ONLY: false runs the shipped serial bookkeeping (key planes copied per
// group, the sandwich spec by spec, the end sums on one thread); returns the
// previous setting.
bool set_serve_team(bool on);
// TEST-ONLY (momwire#2338): false asks every point of an unread block whether
// it is settled, never the block's extent first; returns the previous setting.
bool set_range_settled(bool on);
// TEST-ONLY (momwire#2338): false counts every rho of a far block before its
// route is decided; returns the previous setting.
bool set_dense_beats_aca_early(bool on);

}  // namespace bspline
}  // namespace mw
