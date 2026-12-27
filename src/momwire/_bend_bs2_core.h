// momwire#2494 / #2497: `bend_exact_kernel` on bs2, Python-free -- the plan,
// the moments and the assembly of `_bend_exact_kernel_bs2.py` (whose
// docstring carries the model, the measurements and the reasons).
//
// Two callers, one text:
//
// * the extension's binding (`_accel_bend_bs2.cpp`) hands the numpy route
//   the geometry passes (`select_pairs`, `inside_weight`) and the assembly
//   (`assemble`), as before;
// * the executables' bs2 route (`_nec5_bspline_printout_core.cpp`, both
//   dialects) runs the whole correction (`add_correction`): the plan the
//   numpy route builds (`build_plan`, a C++ port of `_selected` /
//   `build_plan`), its moments (`moment_difference`: the exact ring kernel's
//   point moments through the point TU's inline text, the base through
//   `_bspline_close_pairs`' kernel) and the assembly above.
//
// The port follows numpy's operation order where numpy's is a fixed
// sequence (the graded base rule's row sums are numpy's pairwise sums), so
// the two plans agree to the last bits but for what numpy does not fix:
// its float power (`u ** p`, a SIMD routine on some CPUs) and its log2
// (only `M`'s ceiling reads it). The printout, not Z's bits, is the gate.
#pragma once

#include <complex>
#include <cstdint>
#include <memory>
#include <vector>

namespace mw {
namespace bend_bs2 {

using cd = std::complex<double>;

// `_bend_exact_kernel`'s region, in source radii (`region_weight`).
constexpr double REGION_RHO = 1.0;
constexpr double REGION_GAP = 4.0;
constexpr double REGION_TAPER = 2.0;
constexpr double REGION_GAP_MAX = 16.0;

// `bend_bs2_select`: every (observer node, source segment) pair with a
// nonzero region weight whose two segments share neither an owner label nor
// a line, in (node, source) order, with the node's axial coordinate from the
// source's start, its distance from the source axis and the weight. Points
// and segment vectors (n, 3) row-major. `reach`: each source's own search
// radius from its midpoint (`_bend_exact_kernel.search_reach`, momwire#2508);
// every candidate is then filtered exactly.
struct Selected {
    std::vector<int64_t> po, pj;
    std::vector<double> z, rho, w;
};
Selected select_pairs(const double *pts, const int64_t *node_seg, int64_t P, const double *seg_l,
                      const double *seg_t, const double *seg_h, const double *seg_a, const int64_t *labels,
                      const int64_t *line, int64_t N, const double *reach, double r_rho, double r_gap,
                      double r_taper, double r_gap_max, int n_threads);

// `bend_bs2_inside`: per node, 1 less its depth inside another straight
// run's side (the runs: `run_first`, `run_lo`, `run_hi` by line), into out.
// The runs near a node come from `_run_spans` (S spans: centre (S, 3),
// radius, run; `b_run` each run's largest radius); the weight is the least
// over the run's segments (`by_line` from `line_ptr`) whose midpoints are
// within `reach` (`inside_reach`) of the node (momwire#2508).
void inside_weight(const double *pts, const int64_t *node_seg, int64_t P, const double *seg_l,
                   const double *seg_t, const double *seg_h, const double *seg_a, const int64_t *labels,
                   const int64_t *line, int64_t N, const int64_t *run_first, const double *run_lo,
                   const double *run_hi, const double *span_c, const double *span_r, const int64_t *span_run,
                   int64_t S, const double *b_run, const int64_t *line_ptr, const int64_t *by_line, double reach,
                   int n_threads, double *out);

// `bend_bs2_assemble`: Z += the off-edge Galerkin assembly of a plan's pairs,
// both orientations of each (momwire#2503). Z is (zr, zc) with element
// strides (sr, sc); `row_of` (n_row_map entries, none: identity) an
// observer restriction's row map, -1 for a row not held. Throws
// std::runtime_error on an index outside Z.
void assemble(const int64_t *sp_inv, const int8_t *flip, const double *Wu, int64_t P, int64_t nd, const cd *dN,
              const int64_t *si, const int64_t *sj, const double *td, int64_t S, const int64_t *basis,
              const double *Pw, const double *dPw, int64_t E, cd cA, cd cP, const int64_t *row_of,
              int64_t n_row_map, cd *Z, int64_t zr, int64_t zc, int64_t sr, int64_t sc);

// `_bend_exact_kernel_bs2.Plan`: the selected (observer node, source) pairs,
// their Galerkin weights and the assembly's terms; geometry and basis only.
struct Plan {
    int64_t n_pairs = 0, nd = 0, n_sp = 0, n_basis = 0, E = 0;
    std::vector<double> c, h, a1, a0, b;  // per pair
    std::vector<double> Wu;               // (n_pairs, nd)
    std::vector<int8_t> flip;
    std::vector<int64_t> sp_inv, si, sj;
    std::vector<double> td;
    std::vector<int64_t> basis;    // (n_seg, E), -1 for none
    std::vector<double> Pw, dP;    // (n_seg, E, nd)
    std::vector<int64_t> u_first;  // one pair per distinct moment key, first met
    std::vector<int64_t> u_inv;    // each pair's key, into u_first
};

// `build_plan(seg_l, seg_r, tangents, seg_a, supp_seg, polys)`; supp_seg
// (n_basis, nd), polys (n_basis, nd, nd).
std::shared_ptr<const Plan> build_plan(const double *seg_l, const double *seg_r, const double *tangents,
                                       const double *seg_a, int64_t n_seg, const int64_t *supp_seg,
                                       const double *polys, int64_t n_basis, int64_t nd, int n_threads);

// `plan_for`: `build_plan`'s plan from a process-wide store keyed on the
// inputs' bytes (the last PLAN_ENTRIES, mutex-guarded), as
// `_bend_exact_kernel_bs2.plan_for` keeps it: an FR sweep's points are
// separate runs, each with its own front, and share one plan through it.
// `plan_counts`: the process's plans built and plans found in the store.
std::shared_ptr<const Plan> plan_for(const double *seg_l, const double *seg_r, const double *tangents,
                                     const double *seg_a, int64_t n_seg, const int64_t *supp_seg,
                                     const double *polys, int64_t n_basis, int64_t nd, int n_threads);
void plan_counts(long long &built, long long &found);

// `moment_difference(plan, k, ek)`: (nd, n_pairs) N_exact - N_base, C order,
// at a real wavenumber.
std::vector<cd> moment_difference(const Plan &plan, double k, bool ek, int n_threads);

// `apply(plan, dN, omega, eps, mu, Z)` on a row-major (n_basis, n_basis) Z.
void apply(const Plan &plan, const std::vector<cd> &dN, double omega, double eps, double mu, cd *Z);

}  // namespace bend_bs2
}  // namespace mw
