// The Sommerfeld remainder's per-pair rule, one core for bs2 and razor2p
// (momwire#2298; the rule is momwire#1189 / #1201 / #1752's).
//
// The remainder over a (observer, source segment) pair has a spike of width
// ~R_min at a point known in advance: the foot of the observer's image on the
// source. The rule has two halves, both here:
//
// * LISTING. A pair is raised above the base order when
//   ceil(LIST_C * len / R_min) > base, R_min the observer's broadside
//   distance to the source's mirror (`_quadrature.remainder_qp_pairs`, its
//   scan `somm_core::remainder_qp_pairs_scan`). LIST_C = 4 is #1201's
//   measured listing constant.
// * INTEGRATION. A listed pair whose keyed order is at least MIN_Q goes on
//   graded panels (`_remainder_graded`: the source split at the foot and at
//   every interpolant seam it crosses, graded geometrically toward each,
//   N_PANEL Gauss points a panel); one under MIN_Q takes the keyed Gauss rule
//   at its order (momwire#1752 S3).
//
// bs2 reads it through its Galerkin pairs (`_bspline_fill_core.cpp`: an
// observer SEGMENT, integrated on the outer rule of `_chunk_moments`);
// razor2p through its point observers (the testing path's wing centroids:
// `point_pairs` / `point_moments` below, the inner integral alone). The
// helpers below were bs2's (`_bspline_fill_core.cpp`, numpy's arithmetic
// replayed) and moved here verbatim; bs2's bits do not depend on which TU
// holds them (every core TU builds with -ffp-contract=off).
#pragma once

#include "_accel_somm_proj_inline.h"
#include "_somm_grid_core.h"

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <set>
#include <vector>

namespace mw {
namespace graded {

// `_remainder_graded.SIGMA`, `N_PANEL`, `SCALE_FLOOR` (#1201's measured
// grading: the self pair lands within a q = 4000 Gauss reference's own error).
constexpr double GRADED_SIGMA = 0.25;
constexpr int64_t GRADED_N_PANEL = 8;
constexpr double GRADED_SCALE_FLOOR = 1e-6;
// The listing constant, the graded threshold, the broadside guard's
// tolerance and the order cap (bspline's `_REMAINDER_GRADED_C`,
// `_REMAINDER_GRADED_MIN_Q`, `_REMAINDER_GRADED_EDGE_TOL`,
// `_REMAINDER_QP_CAP`; the measurements are in bspline.py beside them).
constexpr double LIST_C = 4.0;
constexpr int64_t MIN_Q = 16;
constexpr double EDGE_TOL = 1e-9;
constexpr int64_t QP_CAP = 192;

// numpy's NaN-propagating maximum / minimum, and `np.clip`.
inline double npmax(double a, double b) { return (a != a) ? a : (b != b) ? b : (a >= b ? a : b); }
inline double npmin(double a, double b) { return (a != a) ? a : (b != b) ? b : (a <= b ? a : b); }
inline double npclip(double x, double lo, double hi) { return npmin(npmax(x, lo), hi); }
// `einsum("ij,ij->i")` over three contiguous components: numpy's two-lane
// loop, the third term into the first lane (measured: (a0 b0 + a2 b2) + a1 b1),
// and over two strided ones in order
inline double edot3(const double *a, const double *b) { return (a[0] * b[0] + a[2] * b[2]) + a[1] * b[1]; }
inline double edot2(double ax, double ay, double bx, double by) { return (0.0 + ax * bx) + ay * by; }
inline double vnorm3(double x, double y, double z) { return std::sqrt((x * x + y * y) + z * z); }

struct V3 {
    double x = 0, y = 0, z = 0;
};

// `_roots01(a, b, c)`: (task, u) of the real roots in (0, 1)
void roots01(const std::vector<double> &a, const std::vector<double> &b, const std::vector<double> &c,
             std::vector<int64_t> &ko, std::vector<double> &uo);

struct Lattice {  // `_lattice(grid)`
    double th_split = 0;
    std::vector<double> breaks;
    struct Row {
        double r0, dr;
        int64_t n_r;
        double lo, hi;
        bool upper;
    };
    std::vector<Row> rows;
};

Lattice lattice_of(const somm_core::Grid &g);
// The same lattice read off a grid's view (its regions' r0, dr and n_r are
// the grid's own numbers, copied).
Lattice lattice_of(const somm_proj::GridView &G, size_t n_reg);

// `_crossings(P, C, D, gz, lattice)`: (task, u) where the pair (P, C + u D)
// crosses an interpolant seam
void crossings(const std::vector<V3> &P, const std::vector<V3> &C, const std::vector<V3> &D, double gz,
               const Lattice &lat, std::vector<int64_t> &task, std::vector<double> &root);

// `_panels(task, bp, scale, sigma)`: (owner, x0, x1), stable by owner
void panels(std::vector<int64_t> task, std::vector<double> bp, std::vector<double> scale,
            std::vector<int64_t> &own_o, std::vector<double> &x0_o, std::vector<double> &x1_o);

// `_seg_dist(P, A, D)`: (distance, t raw)
inline double seg_dist(const V3 &P, const V3 &A, const V3 &D, double &traw) {
    const double d[3] = {D.x, D.y, D.z};
    const double pa[3] = {P.x - A.x, P.y - A.y, P.z - A.z};
    const double dd = edot3(d, d);
    traw = dd > 0.0 ? edot3(pa, d) / dd : 0.0;
    const double t = npclip(traw, 0.0, 1.0);
    return vnorm3(P.x - (A.x + t * D.x), P.y - (A.y + t * D.y), P.z - (A.z + t * D.z));
}

inline V3 mirror(const V3 &p, double gz) { return {p.x, p.y, 2.0 * gz - p.z}; }

// `_inner_moments`' layout: per observer node i, the source segment
// A_o[i] + t D_o[i] (length Lj_o[i]) split at the foot of the node's image
// and at every seam it crosses, graded toward each; node i owns the panels
// [ptr[i], ptr[i + 1]) of (p0, p1), in the parameter t.
void inner_panels(const Lattice &lat, double gz, const std::vector<V3> &obs, const std::vector<V3> &A_o,
                  const std::vector<V3> &D_o, const std::vector<double> &Lj_o, std::vector<int64_t> &ptr,
                  std::vector<double> &p0, std::vector<double> &p1);

// `_segment_touch_lists`: each segment's set of the segments sharing an
// endpoint with it (within 1e-9 of the longest), itself included.
std::vector<std::set<int64_t>> touch_lists(const double *sl, const double *sr, int64_t n, const double *lengths);

// bs2's one-ring dilation of its listed segment pairs (`_remainder_qp_pairs`,
// `raised_pairs_on`; momwire#2337): the pairs (I, J, Q), m of them over n
// segments, each spread to (a, b) for every a touching I and b touching J,
// reduced to the distinct pairs at max(0, the largest Q reaching each),
// sorted by a then b. The touch lists are CSR (ptr, n + 1; idx) and must be
// symmetric, as `touch_lists` and `_segment_touch_lists` are. `rows` (sorted,
// distinct; nullptr for every segment) keeps only those output rows.
void dilate_pairs(const int64_t *ptr, const int64_t *idx, int64_t n, const int64_t *I, const int64_t *J,
                  const int64_t *Q, size_t m, const int64_t *rows, size_t n_rows, std::vector<int64_t> &oI,
                  std::vector<int64_t> &oJ, std::vector<int64_t> &oQ);

// razor2p's point observers (momwire#2298). The pairs (I, J, Q), sorted by I
// then J: observer point I (obs, (n_obs, 3), on segment obs_seg[I] or -1)
// against source segment J (sl -> sr, (n_src, 3)), listed when its keyed
// order Q = clip(ceil(LIST_C len / R_min), base, cap) is above `base`, then
// dilated as bs2 dilates its Galerkin pairs (`_remainder_qp_pairs`): rows,
// to the observers on the segments touching the observer's own, then
// columns, to the segments touching the source, each pair at the largest Q
// that reaches it. The near-image ridge runs on past a segment's end where
// no observer is broadside and the base order sees a corner it cannot
// resolve: without the dilation sr32's Zin stayed 1.7e-5 from the converged
// order, with the columns alone a grazing straight wire 1.0e-6, with both
// 1.4e-7. The scan decides every source by its own arithmetic
// (`decide_all`), which the Python route reaches through this same
// function, so both routes list the same pairs.
void point_pairs(const double *obs, int64_t n_obs, const int64_t *obs_seg, const double *sl, const double *sr,
                 int64_t n_src, double gz, int64_t base, std::vector<int64_t> &I, std::vector<int64_t> &J,
                 std::vector<int64_t> &Q);

// The listed pairs' source moments out[n, P] = integral over segment J[n] of
// t_obs[I[n]] . F(obs[I[n]], r'(u)) . t_src[J[n]] u^P du (u the arc length
// from sl), P < d1, (n_pairs, d1) C order: graded panels where Q >= MIN_Q,
// the keyed Gauss rule at Q otherwise. With `census` set, the reads are
// marked instead and `out` is left alone.
void point_moments(const somm_proj::GridView &G, size_t n_reg, double gz, double k, const double *obs,
                   const double *t_obs, const double *sl, const double *sr, const double *t_src,
                   const std::vector<int64_t> &I, const std::vector<int64_t> &J, const std::vector<int64_t> &Q, int d1,
                   std::complex<double> *out, somm_proj::NodeMarks *census, uintptr_t cancel_flag);

}  // namespace graded
}  // namespace mw
