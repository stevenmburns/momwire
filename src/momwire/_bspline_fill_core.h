// momwire#1517 step 1: bs2's free-space fill, solve and readouts in C++,
// the orchestration over the Python-free kernels (`_bspline_core.h`):
// `BSplineSolver._build_J_blocks` (off-edge moments with the pair-order
// ladder, the phase-guard / radius-run / source-tube splits and the extended
// kernel; same-edge static + regularised blocks), `_assemble_Z`, the chunked
// route `_compute_Z_dense_chunked`, `_solve_with_kcl_ports` and the spline
// readouts.
#pragma once

#include "_bspline_front_core.h"
#include "_bspline_pair_reuse_core.h"
#include "_mw_nd.h"
#include "_nec5_printout_core.h"
#include "_razor_solve_core.h"
#include "_somm_grid_core.h"
#include "_accel_somm_proj_inline.h"  // somm_proj::NodeMarks

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace mw {
namespace bspline {

using cdouble = std::complex<double>;

// An allocator whose value-less `construct` leaves the element as the
// allocation left it (momwire#2256): a `std::vector` of it sizes without
// writing, where `std::vector<cdouble>(n)` writes every element to zero on
// the calling thread. Only for a buffer every element of which is written
// before it is read; any other construct is the ordinary one.
template <class T>
struct UninitAlloc {
    using value_type = T;
    UninitAlloc() = default;
    template <class U>
    UninitAlloc(const UninitAlloc<U> &) noexcept {}
    T *allocate(std::size_t n) { return std::allocator<T>().allocate(n); }
    void deallocate(T *p, std::size_t n) noexcept { std::allocator<T>().deallocate(p, n); }
    template <class U>
    void construct(U *) noexcept {}
    template <class U, class... A>
    void construct(U *p, A &&...a) {
        ::new (static_cast<void *>(p)) U(std::forward<A>(a)...);
    }
    template <class U>
    bool operator==(const UninitAlloc<U> &) const noexcept { return true; }
    template <class U>
    bool operator!=(const UninitAlloc<U> &) const noexcept { return false; }
};

// The reuse plan's class values, (classes, d + 1, d + 1) (`reuse_values`):
// every element written by exactly one group or same-edge window before any
// reader sees it, so the buffer is not zeroed first.
using ClassValues = std::vector<cdouble, UninitAlloc<cdouble>>;

// complex128 storage, C order, for the moment tensors: allocated through
// the nd host (large ones on huge pages, `_mw_nd.h`) or a kernel's own
// output adopted as it is, so a tensor the size of J is never copied.
// Copies share the storage.
class CArray {
  public:
    CArray() = default;
    explicit CArray(std::size_t n, bool zero = true) {  // zero-filled unless asked not to be
        nd::array_t<std::complex<double>> a({static_cast<nd::ssize_t>(n)});
        adopt_(a);
        if (zero) std::fill(p_, p_ + n_, cdouble(0.0, 0.0));
    }
    CArray(const cdouble *b, const cdouble *e) : CArray(static_cast<std::size_t>(e - b)) { std::copy(b, e, p_); }
    static CArray adopt(const nd::array_t<std::complex<double>> &a) {
        CArray c;
        c.adopt_(a);
        return c;
    }
    cdouble *data() { return p_; }
    const cdouble *data() const { return p_; }
    std::size_t size() const { return n_; }
    cdouble &operator[](std::size_t i) { return p_[i]; }
    const cdouble &operator[](std::size_t i) const { return p_[i]; }
    cdouble *begin() { return p_; }
    cdouble *end() { return p_ + n_; }
    const cdouble *begin() const { return p_; }
    const cdouble *end() const { return p_ + n_; }

  private:
    void adopt_(const nd::array_t<std::complex<double>> &a) {
        owner_ = a.buffer().owner;
        p_ = static_cast<cdouble *>(a.buffer().ptr);
        n_ = static_cast<std::size_t>(a.size());
    }
    std::shared_ptr<void> owner_;
    cdouble *p_ = nullptr;
    std::size_t n_ = 0;
};

struct FillParams {
    double k = 0;             // the solver's real wavenumber
    int degree = 2;
    int64_t n_qp_pair = 8;    // `DEFAULT_N_QP_PAIR` (free space)
    std::vector<std::pair<double, int64_t>> ladder;  // `pair_order_ladder`
    int64_t n_qp_same_edge = 4;
    bool extended_kernel = true;
    // momwire#2296: the exact kernel runs, so the close-pair census leaves
    // it the near-coaxial pairs it owns (`BSplineSolver._close_pair_census`:
    // every segment's, or on a buried deck the above-ground ones')
    bool close_pairs_exact = false;
    // The fill-reuse switch (`_features` `pair_reuse`, momwire#2063): the
    // census's classes (`BSplineSolver._reuse_on`), read through `plan`
    // below; and, on with it, a uniform edge's same-edge reg moments in
    // their Toeplitz form (momwire#1809, `BSplineSolver._offset_reuse`;
    // apart here so a test can hold one without the other). Both off is the
    // fill as it always was, bit for bit.
    bool pair_reuse = false;
    bool offset_reuse = false;
    // `_reuse_plan(geom)` (`reuse_plan` below), or null: no census, or a
    // census that does not serve the deck.
    std::shared_ptr<const reuse::Plan> plan;
    // momwire#2063 step 2a: the ground the image term mirrors in, for the
    // plan's image block (`_reuse_image_args`); unset in free space or for
    // a deck the buried fill takes.
    bool image = false;
    double image_gz = 0.0;
    // `swept_mem_mb`: the tensor route's budget (`dense_tensor_fits`), which
    // THE COST RULE reads to know the route (momwire#2249).
    int64_t swept_mem_mb = 256;
    // The class values the direct fill evaluated, held for the image fill
    // of the same k (`_held_reuse_values`); null holds nothing.
    // Shared with the direct fill, never copied (momwire#2256): neither
    // writes it after `reuse_values` returns it.
    struct HeldValues {
        const reuse::Plan *plan = nullptr;
        std::shared_ptr<const ClassValues> values;
    };
    std::shared_ptr<HeldValues> held;
};

// `BSplineSolver._reuse_plan(geom)`: with `fp.pair_reuse`, the census's plan
// of this geometry from the process's cache (`reuse::plan_for`), or null
// when it is off, the deck is under the small-deck threshold, or the plan
// declines. Every route below that reads a plan reads `fp.plan`. `why`,
// when given, is set to the reason a null plan carries in Python's
// `pair_reuse_declined` ("" with the switch off or a plan returned).
std::shared_ptr<const reuse::Plan> reuse_plan(const Geometry &g, const std::vector<double> &radius_per_wire,
                                              const FillParams &fp, std::string *why = nullptr);

// `_same_edge_class_values` (momwire#2063 step 3): each same-edge class's
// moments by the same-edge routine at its representative, the analytic
// static moments (the edge's Toeplitz table entry j - i) plus the dense
// regularised part, into `values` (classes, d + 1, d + 1): the shared classes
// in windows of up to 64 consecutive rows against the columns their
// representatives span, the near singles in windows of up to 16 against
// their band (a pair's
// moments are its own in any window, `_seg_seg_reg_geometry_pairs`). Edges
// in segment order; returns the pairs the routine formed. Python's route
// calls it too, so the two are one code.
struct SameEdgeArc {
    int64_t s0 = 0, s1 = 0;
    const double *arc = nullptr;  // (s1 - s0 + 1) arc lengths
    int64_t n_arc = 0;
    double a_w = 0.0;
};
int64_t same_edge_class_values(const reuse::Plan &plan, const std::vector<SameEdgeArc> &edges, int64_t N,
                               int degree, double k, int64_t n_qp_same_edge, bool ek, cdouble *values);

// One window of the same-edge routine (momwire#2256): rows [lo, hi) against
// columns [c0, c1) of `edges[edge]`, edge-local, for the apart classes at
// positions `at` of the plan's `apart_cls` / `apart_rep`. `same_edge_windows`
// lists them in the order the routine used to run them, each edge's shared
// classes' windows then its near singles'; every apart position is in
// exactly one window, which is what lets `same_edge_class_values` run them
// side by side. Throws FrontNotPorted on a non-uniform edge, as the routine.
struct SameEdgeWindow {
    size_t edge = 0;
    int64_t lo = 0, hi = 0, c0 = 0, c1 = 0;
    std::vector<size_t> at;
};
std::vector<SameEdgeWindow> same_edge_windows(const reuse::Plan &plan, const std::vector<SameEdgeArc> &edges,
                                              int64_t N);

// `_build_J_blocks(geom, k)`: (d+1, d+1, N, N) C order. `radius_per_wire`:
// the conductor radius of each wire.
CArray build_J_blocks(const Geometry &g, const std::vector<double> &radius_per_wire,
                                    const FillParams &fp);

// `_compute_Z_dense_chunked(geom, k, supp_seg, polys)` (issue #136, the
// route `_compute_Z_operator` takes when `_dense_tensor_fits_budget` says
// no): observer-row windows of the off-edge moments accumulated straight
// into Z through the windowed assembler, then each edge's same-edge
// correction `(A_st + A_reg) - J` in row windows of its own. Windows cut at
// `_schedule.mb_rows(swept_mem_mb, row_bytes)`, as Python cuts them, so the
// sums are Python's. (n_basis, n_basis) C order.
std::vector<cdouble> compute_Z_chunked(const Geometry &g, const Basis &b,
                                       const std::vector<double> &radius_per_wire, const FillParams &fp,
                                       double omega, double eps, double mu, double swept_mem_mb);

// `_tensor_reuse_Z(geom, k, supp_seg, polys)` (momwire#2063): the tensor
// route's Z under `fp.plan`, assembled tile by tile from the class values in
// one window of every row, as `compute_Z_chunked`'s windows are
// (momwire#2166); the tensor is never written. Every pair is its class's
// value, a near same-edge single included, which is what the fill without
// reuse writes for it on this route. (n_basis, n_basis) C order.
std::vector<cdouble> compute_Z_tensor_reuse(const Geometry &g, const Basis &b,
                                            const std::vector<double> &radius_per_wire, const FillParams &fp,
                                            double omega, double eps, double mu);

// `_dense_tensor_fits_budget(n_segs)`: one (d+1, d+1, N, N) complex tensor
// within `swept_mem_mb`.
bool dense_tensor_fits(int degree, int64_t n_segs, int64_t swept_mem_mb);

// `_resolve_exact_kernel_auto`: some segment shorter than
// `EXACT_KERNEL_AUTO_H_OVER_A` (3) of its radius -- on a deck with buried
// wires (`below_wire` set, one flag per wire) an above-ground one only
// (momwire#1619 stage 1), and none on a wholly buried deck. A wire flagged
// in `skip` is not asked (momwire#1649: a piece cut at z = 0).
bool exact_kernel_auto(const Geometry &g, const std::vector<double> &radius_per_wire,
                       const std::vector<uint8_t> *below_wire = nullptr,
                       const std::vector<uint8_t> *skip = nullptr);

// momwire#2418: `_exact_kernel_seam.gap_excess` (the reduced kernel's
// node-gap excess f(h/a), log-log linear on `GAP_EXCESS_REDUCED`) and
// `gap_error_estimate` (10 |k| a f(h/a)), in Python's arithmetic order.
double gap_excess(double h_over_a);
double gap_error_estimate(double k_abs, double a, double h);
// The constants of `_exact_kernel_seam` that "auto" decides with, one twin
// each; `tests/test_cxx_constant_twins.py` holds them equal to Python's.
constexpr double EXACT_KERNEL_AUTO_H_OVER_A = 3.0;
constexpr double GAP_ESTIMATE_Z_OVER_ETA = 10.0;
constexpr double GAP_EXCESS_REDUCED[8][2] = {{0.78125, 185.4}, {1.5625, 20.92}, {3.125, 4.96},
                                             {6.25, 1.62},     {12.5, 0.754},   {25.0, 0.377},
                                             {50.0, 0.231},    {100.0, 0.151}};
// "auto"'s second engagement test (`gap_estimates_engage`): the above-ground
// estimate above `EXACT_KERNEL_AUTO_GAP_ERROR`, or the buried one above
// `EXACT_KERNEL_AUTO_BURIED_GAP_ERROR` (momwire#2498; Python's comment holds
// the measurement).
constexpr double EXACT_KERNEL_AUTO_GAP_ERROR = 5e-6;
constexpr double EXACT_KERNEL_AUTO_BURIED_GAP_ERROR = 1e-3;
// The two largest estimates, over above-ground gap segments and buried ones.
struct GapEstimate {
    double above = 0.0;
    double below = 0.0;
};
bool exact_kernel_gap_engages(const GapEstimate &estimate);
// momwire#2407: `_exact_kernel_seam.EXACT_KERNEL_AUTO_BREAK_H_OVER_A` and
// `break_segment_asked`: a `feed_break` break's solved segment is asked by the
// estimate when buried, or above ground under this many radii.
constexpr double EXACT_KERNEL_AUTO_BREAK_H_OVER_A = 20.0;
bool break_segment_asked(double h, double a, bool below);

// `BSplineSolver._exact_kernel_gap_estimate`, the node-gap half the seams
// spell: for each node gap, every member end segment of its junction (its own
// end alone when no junction names it) that the fill gives the reduced kernel
// (a buried one, `below_wire`; an above-ground one when `!extended_kernel`),
// at |k_m| below and k above; the largest estimate over each medium's
// segments (`_exact_kernel_gap_estimates`), 0 when none. A wire
// flagged in `skip` is not asked. `breaks` (`feed_break`, momwire#2407;
// `feed_break_sites`): each break knot's two segments on the solved mesh are
// asked too where `break_segment_asked`, as Python asks them, so a break on a
// buried wire engages the exact kernel on both routes.
GapEstimate exact_kernel_gap_estimate(const Geometry &g, const std::vector<double> &radius_per_wire,
                                      const std::vector<std::pair<int64_t, bool>> &node_gaps,
                                      const std::vector<std::vector<std::pair<int64_t, bool>>> &junctions,
                                      const std::vector<uint8_t> *below_wire, const std::vector<uint8_t> *skip,
                                      bool extended_kernel, double k, double k_below_abs,
                                      const WireSites *breaks = nullptr);

// `_add_exact_kernel_correction(Z, geom, supp_seg, polys, k)` (momwire#1408,
// #1411, #1421): per one-radius coaxial group, observer-row windows of the
// exact ring-kernel moments (`mw::ek::CoaxialRows`) minus the base moments
// the fill put there (`_exact_kernel_base.BaseRows`, its run / diagonal
// dedup replayed so each gathered value is the same representative pair's),
// assembled into Z (C order) by the windowed assembler; then per coaxial
// line with a radius step its cross job (momwire#1438, ported for
// momwire#1615): the two-radius moments (`mw::ek::CoaxialCrossRows`, the
// text Python's `coaxial_cross_rows` runs) minus `BaseRows`' cross mode.
//
// `below_wire` (momwire#1619 stage 1, `above_only=True`): a deck with buried
// wires, Z its whole buried fill. Every job is cut to its above-ground
// segments (`_exact_kernel_jobs(above_only=True)`), a cross job left with
// one radius is dropped, and the base is the above/above block's
// (`_ek_spec_above`: buried segments never extend).
//
// `below_medium` (momwire#2418, `medium="below"`, with `below_wire` set):
// every job cut to its BURIED segments instead, the exact moments and the
// base both at the real wavenumber `k_below` (Re(k_m),
// `_exact_kernel_seam.below_kernel_wavenumber`), the base the below/below
// block's (reduced kernel, same-edge included), assembled in the lower
// medium's permittivity `eps_below`.
void add_exact_correction(std::vector<cdouble> &Z, const Geometry &g, const Basis &b,
                          const std::vector<double> &radius_per_wire, const FillParams &fp, double omega,
                          double eps, double mu, double swept_mem_mb,
                          const std::vector<uint8_t> *below_wire = nullptr, bool below_medium = false,
                          double k_below = 0.0, cdouble eps_below = cdouble(0.0, 0.0));

// TEST HOOKS (momwire#2291): `add_exact_correction`'s base subtraction on
// every thread, per process: the Toeplitz task phases run on a team and their
// tasks, and the subtractions split by rows; `reset` zeroes them after
// reading. `set_base_rows_parallel(false)` keeps it on the calling thread
// (TEST-ONLY); `min_elements` >= 0 is the size from which a subtraction is
// split (default 2^15, `place`'s), < 0 restores it. Returns the previous
// on/off.
struct BaseRowsRoutes {
    int64_t task_phases = 0, tasks = 0, row_splits = 0;
};
BaseRowsRoutes base_rows_routes(bool reset);
bool set_base_rows_parallel(bool on, int64_t min_elements = -1);

// The image term of an above-ground fill (`_accumulate_Z_image_chunked`
// over `PotentialGround.weight_windows()`): observer windows of the
// real-against-mirrored-source moments into the weighted windowed assembler
// with scale -1, then the near-image analytic fixup of every grazing
// horizontal edge (momwire#631). PEC (`compose` false: w_A the mirrored
// tangent dot, w_Phi 1) or the Sommerfeld composition's exact-image half
// (w_A = C2 times it, w_Phi = C2). The tangent dot is numpy's real gemm.
struct ImageGround {
    double ground_z = 0;
    bool compose = false;
    cdouble c2{1.0, 0.0};
};
void accumulate_image(std::vector<cdouble> &Z, const Geometry &g, const Basis &b,
                      const std::vector<double> &radius_per_wire, const FillParams &fp, double omega,
                      double eps, double mu, const ImageGround &gr, double swept_mem_mb,
                      const nec5::NumpyLinalg &np);

// `_remainder_qp_pairs`' O(N) short-circuit (`_quadrature.
// remainder_qp_pairs` at the graded route's c = 4, base `n_qp_sommerfeld`):
// true when it proves no segment pair is raised above the base order.
bool remainder_pairs_cleared(const Geometry &g, double ground_z, int64_t n_qp_sommerfeld);

// `_remainder_fill_order` (momwire#2187): the order the dense remainder fill
// runs at, `n_qp_sommerfeld` or the lowered order for a deck whose segments
// are short against both the wavelength and twice its lowest height.
int64_t remainder_fill_order(const Geometry &g, double ground_z, double k, int64_t n_qp_sommerfeld);

// `Z -= _Z_sommerfeld_remainder(geom, supp_seg, polys, eps_t)`: the
// remainder's source nodes and moment weights at `n_qp_sommerfeld`, the
// eager grid (`_below_interface.somm_grid`, sized by `max_image_distance`),
// the fused kernel (`somm_core::remainder_bspline_Q`, the symmetric route),
// then the raised pairs' graded correction (`_remainder_pair_correction`,
// momwire#1189 / #1201).
// `fp` (optional) carries `pair_reuse`'s plan: the kernel then serves each
// segment pair from its class of the remainder's own plan by plane
// invariants (`_remainder_reuse_args`, `reuse::remainder_plan_for`,
// momwire#2063 step 2b).
void subtract_sommerfeld_remainder(std::vector<cdouble> &Z, const Geometry &g, const Basis &b,
                                   double ground_z, cdouble eps_t, double k, double omega, double mu,
                                   int64_t n_qp_sommerfeld, const nec5::NumpyLinalg &np,
                                   const FillParams *fp = nullptr,
                                   const std::vector<double> *radius_per_wire = nullptr);

// TEST HOOK: `_remainder_graded.pair_moments(..., I, J, ...)` on `grid`
// (n, d1, d1) and the base-order `_remainder_pair_moments` of each (I[n],
// J[n]) alone. `with_fixed` false leaves `fixed` empty: the
// Sinusoidal-Galerkin fill reads only `graded` (its base-order moments come
// from `remainder_field_proj_owned`), and the per-pair base-order calls were
// ~90 % of its above-ground fill (perf-1028 finding 4).
void debug_pair_moments(const Geometry &g, double gz, double k, const somm_core::Grid &grid, int d1,
                        const std::vector<int64_t> &I, const std::vector<int64_t> &J, int64_t base,
                        std::vector<cdouble> &graded, std::vector<cdouble> &fixed, bool with_fixed = true);

// The census of `debug_pair_moments`' graded reads (the lazy grid,
// momwire#1512): every node they take, marked in `marks` (a mask per region
// of `grid`).
void debug_pair_census(const Geometry &g, double gz, double k, const somm_core::Grid &grid, int d1,
                       const std::vector<int64_t> &I, const std::vector<int64_t> &J, somm_proj::NodeMarks &marks);

void debug_chunk_pair(const Geometry &g, double gz, double k, const somm_core::Grid &grid, int d1, int64_t i,
                      int64_t j, std::vector<int64_t> &o_pair, std::vector<double> &s_o, std::vector<double> &w_o,
                      std::vector<cdouble> &v);

// `_quadrature.remainder_qp_pairs(nodes, sl, sr, gz, base, cap, c,
// edge_tol)` over the `n` segments `sl` -> `sr` ((n, 3) row-major, the nodes
// at `_gl01(base)`), symmetrised, dilated to touching neighbours and
// reduced to each pair's largest order: (I, J, Q) sorted by I then J. The
// Sinusoidal-Galerkin route's grazing pairs too (momwire#1718 S5b).
void raised_pairs_on(const std::vector<double> &sl, const std::vector<double> &sr, int64_t n, double gz, int64_t base,
                     double c, double edge_tol, const nec5::NumpyLinalg &np, std::vector<int64_t> &I,
                     std::vector<int64_t> &J, std::vector<int64_t> &Q);

// `_remainder_qp_pairs(seg_l, seg_r, gz)` on the graded route: (I, J, Q)
// of the segment pairs raised above `base`, sorted by I then J.
void remainder_raised_pairs(const Geometry &g, double gz, int64_t base, const nec5::NumpyLinalg &np,
                            std::vector<int64_t> &I, std::vector<int64_t> &J, std::vector<int64_t> &Q);

// numpy's ILP64 `cblas_dsyrk` (`scipy_cblas_dsyrk64_`): `tangents @
// tangents.T` is numpy's syrk case (one operand and its transpose).
using dsyrk_fn = nec5::cblas_dsyrk_fn;

// `_assemble_Z(J, supp_seg, polys, geom)` in free space: the C++ assembler
// with `td_all = tangents @ tangents.T` as numpy forms it (dsyrk on the
// upper triangle, then the triangle copied down). (n_basis, n_basis) C order.
std::vector<cdouble> assemble_Z(const CArray &J, const Basis &b, const Geometry &g,
                                double omega, double eps, double mu, dsyrk_fn syrk);

// `compute_port_solution`'s tail on a filled Z (C order, n_b x n_b):
// `_port_columns`' B (row-major n_b x n_p, real) and constraint rows
// (row-major n_c x n_b), `_solve_with_kcl_ports` (one `lu_factor` /
// `lu_solve` on [V | A^T], `scipy.linalg.solve(A X, A W)`, `W - X Lam`) and
// `Y = B^T X`. LU on SciPy's LAPACK (`lp`), products on numpy's (`np`).
struct PortSolve {
    int info = 0;            // > 0: an exactly singular U(i, i) (LinAlgError)
    // (n_b, n_p) in Python's layout: C order from the KCL Schur solve,
    // column-major (`lu_solve`'s) when there are no constraint rows
    bool x_c_order = true;
    std::vector<cdouble> X;
    std::vector<cdouble> Y;  // (n_p, n_p) C order
    // momwire#1898 (`kcl_nullspace`): the route `BSplineSolver._kcl_plan`
    // records on `kcl_nullspace_route`, "reduced" or "schur: <reason>";
    // empty when the feature is off or there are no constraint rows (Python
    // records nothing then either).
    std::string kcl_route;
};
// SciPy's symmetric pair (`zsytrf` / `zsytrs`, LP64, the `cython_lapack`
// signatures): what `scipy.linalg.solve` takes for an exactly symmetric
// complex system (its structure detection), with the optimal workspace.
using zsytrf_fn = void (*)(char *uplo, int *n, cdouble *a, int *lda, int *ipiv, cdouble *work, int *lwork,
                           int *info);
using zsytrs_fn = void (*)(char *uplo, int *n, int *nrhs, cdouble *a, int *lda, int *ipiv, cdouble *b,
                           int *ldb, int *info);
struct SymLapack {
    zsytrf_fn sytrf = nullptr;
    zsytrs_fn sytrs = nullptr;
};

// Z is taken BY VALUE and consumed: it becomes the LU's buffer. A caller
// that is done with its operator moves it in (the NEC-5 / NEC-4.2 printout
// does), so the solve holds one n_basis^2 matrix rather than three.
PortSolve solve_ports(std::vector<cdouble> Z, int64_t n_b, const std::vector<double> &B,
                      int64_t n_p, const std::vector<double> &kcl, int64_t n_c,
                      const razor::Lapack &lp, const nec5::NumpyLinalg &np,
                      const SymLapack *sym = nullptr);

// momwire#1898, the opt-in feature `kcl_nullspace` (reach 1: no executable
// requests it; EXE_FEATURES refuses its variable). When it is REQUESTED
// (`ni_eval::requested_features().kcl_nullspace`) and the constraint rows
// are reducible, `solve_ports` replays `BSplineSolver._solve_reduced`
// (`momwire._kcl_nullspace`: plan, Q^T Z Q in Z's buffer, Q^T V, the LU,
// x = Q y) in place of the Schur route; otherwise the Schur route, as
// Python's `_kcl_plan` falls back.
struct KclPlan {
    int64_t n = 0;
    std::vector<int64_t> keep, elim, k, e;  // Q's off-identity entries: x[e] += a x[k]
    std::vector<double> a;
};
// `_kcl_nullspace.plan(kcl_A)` on the (n_c, n) row-major rows: "" and `out`
// filled, or the reason string Python returns.
std::string kcl_plan(const std::vector<double> &kcl, int64_t n_c, int64_t n, KclPlan &out);
// `_kcl_nullspace.COUNTS`: per process, each route `solve_ports` took with
// the feature on ("reduced", "schur: <reason>"), for tests to read.
std::vector<std::pair<std::string, uint64_t>> kcl_nullspace_counts();

// One SOLVED wire's current (or slope) at arcs `s` (clipped to its knots):
// `_wire_span_polynomials` + `_eval_span_polynomials`.
std::vector<cdouble> spline_eval_wire(const Basis &b, const Geometry &g, const std::vector<cdouble> &coeffs,
                                      size_t w, std::vector<double> s, bool derivative);

// `currents_at_knots(coeffs, s_array)` (`derivative` false) and
// `current_slopes(coeffs, s_array)` (true), per INPUT wire
// (`reads_input_wires("per_wire")`: a dropped copy reads zeros, sized like
// its own `s_array` entry, else like its twin's). `s_array` null: the mesh
// knots. Built on `_wire_span_polynomials` / `_eval_span_polynomials`.
std::vector<std::vector<cdouble>> spline_readout(const Basis &b, const Geometry &g,
                                                 const WireDedup &dd,
                                                 const std::vector<cdouble> &coeffs,
                                                 const std::vector<std::vector<double>> *s_array,
                                                 bool derivative);

// `_overlap_triplets(geom, supp_seg, polys, polys)` (`_loading_gram`): per
// shared segment, in the order Python's dict meets them, the closed-form
// `C @ H @ C.T` on numpy's real BLAS (`np.dgemm` / `dgemv` / `ddot`), COO
// with duplicates, tagged by wire.
struct Triplets {
    std::vector<int64_t> rows, cols, wire;
    std::vector<double> vals;
};
Triplets loading_gram(const Geometry &g, const Basis &b, const nec5::NumpyLinalg &np);

// `_add_wire_scaled(Z, triplets, z_wire)`: `np.add.at(Z, (rows, cols),
// z_wire[wire] * vals)` into a C-ordered (n_basis, n_basis) Z.
void add_wire_scaled(std::vector<cdouble> &Z, int64_t n_basis, const Triplets &t,
                     const std::vector<cdouble> &z_wire);

// `wire_loss_power(coeffs, omega)[0]` without a jacket: ½ Σ Re Z'_w ·
// Re(conj(c_r) c_c) · val, `np.add.at` per wire, then the pairwise sum.
double wire_loss_power(const Triplets &t, const std::vector<cdouble> &coeffs,
                       const std::vector<cdouble> &z_wire, size_t n_wires);

// `BSplineSolver.pair_order_ladder` for a free-space deck: the default
// ladder's tiers below `n_qp_pair`, normalised.
std::vector<std::pair<double, int64_t>> default_ladder(int64_t n_qp_pair);

// The lower medium (`_crossing_fill.buried_medium` at the solver's omega):
// eps~, eps0 eps~, k_p, k_m on Im <= 0, C2 and A_m, CPython's arithmetic.
struct BuriedMedium {
    cdouble eps_t, eps_m, k_m, c2, a_m;
    double k_p = 0;
};
BuriedMedium buried_medium(double eps_r, double sigma, double omega, double eps, double k);

// `_accumulate_Z_subset_chunked(Z, geom, k, seg_idx, ...)` (momwire#915):
// every (observer chunk x source run) off-edge window of the sorted segment
// set `seg_idx` against itself or its mirror image, through the complex-eps~
// windowed assemblers -- direct (`weighted` false: the tangent dot formed by
// the assembler) or weighted (w_A = weight t_m . t_image_n, w_Phi = weight)
// -- scaled by `scale`; a direct block's same-edge fixup after. A complex k
// (the lower medium's); no extended kernel. Z (n_basis, n_basis) C order.
void accumulate_subset_chunked(std::vector<cdouble> &Z, const Geometry &g, const Basis &b,
                               const std::vector<double> &radius_per_wire, const FillParams &fp, cdouble k,
                               const std::vector<int64_t> &seg_idx, bool mirror, cdouble eps, double scale,
                               bool weighted, cdouble weight, double omega, double mu, double ground_z,
                               int64_t swept_mem_mb, const nec5::NumpyLinalg &np);

// `compute_Z_operator_buried` (before the loading) on a deck whose every wire
// is below the plane (momwire#1517 step 4a): the plan's below/below extents
// (a capped walk or a grazing refusal throws FrontNotPorted), the direct and
// A_m-weighted image blocks at k_m in the medium, then the below/below
// remainder over `get_grid_below` (the installed `somm_below::source()`),
// field form, each unordered pair projected once. `fp` carries the buried
// pair order (32) and ladder. (n_basis, n_basis) C order.
std::vector<cdouble> fill_buried(const Geometry &g, const Basis &b, const std::vector<double> &radius_per_wire,
                                 const FillParams &fp, double omega, double eps, double mu, double ground_z,
                                 double eps_r, double sigma, int64_t n_qp_sommerfeld, int64_t swept_mem_mb,
                                 const nec5::NumpyLinalg &np, bool stop_before_cross = false,
                                 struct CrossingStages *stages = nullptr);

}  // namespace bspline
}  // namespace mw
