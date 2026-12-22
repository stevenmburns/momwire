// The transmitted Sommerfeld family (`_sommerfeld_transmitted`) with no
// Python (momwire#1718 S12): the below->above grid a mixed deck's cross
// blocks read -- wires on BOTH sides of the interface with no crossing
// junction -- and its projected pair table, shared by every executable whose
// basis fills those blocks (bs2's field-form Galerkin, the point-matched
// sinusoidal lane, the Sinusoidal-Galerkin fill).
//
//   cross_extents   `serve_plan`'s cross-medium section: the observer radius
//                   and source-depth extents over the plan's nodes and its
//                   three refusals (range, depth, grazing), reported by name
//                   for the caller to decline;
//   get_grid        `get_grid_below_above`: the exact in-process key, the
//                   radius bucket, and `TransmittedGrid(...)` -- the ladder,
//                   the (ln R, theta) lattice, `t_surfaces_direct` per rung
//                   over the six integrals (`_somm_transmitted_six_inline.h`,
//                   the code the extension's `transmitted_six_integrals_batch`
//                   runs) and the divide-out, op for op as numpy computes it;
//   project         `transmitted_field_proj_below_to_above` /
//                   `_above_to_below` on the accelerated route: the pair
//                   kernel the extension's `transmitted_field_proj_batch`
//                   runs, and the query's extremes, which `eval_refusal`
//                   reads back as `TransmittedGrid.eval`'s four refusals.
//
// Every refusal here is a NAME for the caller's decline: the executables
// serve only what Python serves, and a geometry Python refuses inside the
// fill is declined rather than worded.
#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace somm_trans {

using cd = std::complex<double>;

// A geometry `_sommerfeld_transmitted` (or `serve_plan`'s cross section)
// raises a ValueError on: the caller declines it by name.
struct Refused : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// `TransmittedGrid`'s state as `eval` and the projection read it.
struct Grid {
    cd eps_t, k_m;
    double k2 = 0, omega = 0, mu = 0, lam_p = 0, lam_m = 0;
    double r_min = 0, r_cap = 0, r_max = 0;
    std::vector<double> zp_nodes;
    int64_t n_zp = 0;
    double zp_min = 0, zp_max = 0;
    double lnr0 = 0, dlnr = 0;
    int64_t n_r = 0;
    double th_min = 0, th0 = 0, dth = 0;
    int64_t n_th = 0;
    double lnz0 = 0, dlnz = 0;
    std::vector<cd> vals;  // (n_zp, 5, n_r, n_th), C order: TrhoV TzV TrhoH TphiH TzH
    // (n_zp, n_r, n_th): the nodes filled. `make_grid` and `get_grid` fill
    // every one; `get_grid_reading` only those its pairs read (the rest NaN).
    std::vector<uint8_t> have;
    // The fingerprints of the pair sets `get_grid_reading` has filled for:
    // their nodes are held, so a repeat set skips the census.
    std::vector<uint64_t> served;
};

// The constants `_sommerfeld_transmitted` sizes the lattice with
// (momwire#2215), by name; `tests/test_cxx_constant_twins.py` holds each to
// Python's.
std::vector<std::pair<const char *, double>> lattice_constants();
// `r_subdivision` / `theta_subdivision` (momwire#2215).
int64_t r_subdivision(cd eps_t, double k2, double r_max);
int64_t theta_subdivision(cd eps_t, double k2, double r_max);
// `r_min_bucket(r_min, lam_p)`; `has_r_min` false is `r_min=None`.
double r_min_bucket(bool has_r_min, double r_min, double lam_p);
// `grazing_floor(r_max, zp_min)`, radians.
double grazing_floor(double r_max, double zp_min);
// `grid_extent(k2, r_max, zp_min, r_min=r_min)`.
void grid_extent(double k2, double r_max, double zp_min, bool has_r_min, double r_min, double &rmin,
                 double &rmax, double &th_floor);
// `ladder_nodes(zp_min, zp_max, lam_m)`: the |z'| rungs, ascending.
std::vector<double> ladder_nodes(double zp_min, double zp_max, double lam_m);

// `t_surfaces_direct(eps_t, k2, rho, z, zp, rtol=1e-9, omega=, mu=)` on the
// accelerated route over n points sharing one source depth `zp` (< 0): `out`
// is (5, n), the surfaces in `_SURF_KEYS_T` order.
void t_surfaces(cd eps_t, double k2, double omega, double mu, const double *rho, const double *z, double zp,
                size_t n, cd *out, uintptr_t cancel_flag);

// `TransmittedGrid(eps_t, k2, r_max, zp_min, zp_max, rtol=1e-9, omega=,
// mu=, r_min=)`.
Grid make_grid(cd eps_t, double k2, double r_max, double zp_min, double zp_max, double omega, double mu,
               bool has_r_min, double r_min, uintptr_t cancel_flag);

// `get_grid_below_above(eps_t, k2, r_max, zp_min, zp_max, omega, mu=mu,
// r_min=r_min)`: the process's memo under the Python key (eps~, k2, the
// radius bucket, the bucketed r_min, |zp_min|, |zp_max|, omega, mu), so a
// repeat frequency reads the grid it filled.
const Grid &get_grid(cd eps_t, double k2, double r_max, double zp_min, double zp_max, double omega, double mu,
                     double r_min, uintptr_t cancel_flag = 0);

// `get_grid` with only the nodes the given pairs' projections read filled:
// `above` (A, 3) and `below` (B, 3) are the points `project` will be handed
// in role order (either direction of travel reads the same stencil). A node
// is its own arithmetic, so every value read is the whole grid's bit for bit;
// a later call reading other pairs fills what it adds. A mixed deck reads
// about half of the lattice (`mixed_vert_over_buried8`: 925 of 1,953 nodes,
// 739 of 1,516 ms of the fill).
const Grid &get_grid_reading(cd eps_t, double k2, double r_max, double zp_min, double zp_max, double omega,
                             double mu, double r_min, const double *above, size_t A, const double *below,
                             size_t B, double ground_z, uintptr_t cancel_flag = 0);

// What `anchored_grid` summed, for a test (never for control): the eight
// anchors in stencil order, the blend on the family's lattice before its
// resampling, and whether the resampling took the R axis first.
struct AnchorParts {
    std::vector<std::shared_ptr<const Grid>> anchors;
    std::shared_ptr<const Grid> blend;
    bool r_first = true;
};

// momwire#1847, the opt-in feature `transmitted_anchors` (reach 1, Python
// the reference): `_transmitted_anchors.get_grid(eps_t, k2, r_max, zp_min,
// zp_max, omega, mu, r_min=)` -- the grid blended in ln f from exact anchors
// on a lattice fixed in metres, resampled onto the nodes the exact grid has
// at this request (momwire#2022), carrying the REQUEST's eps_t, k2 and omega.
// nullptr where Python returns None (the caller then takes the exact grid);
// a geometry the exact grid refuses throws `Refused` as it does there. The
// anchors are this process's only: their disk store is not ported. The grid
// comes back SHARED: the blend and anchor stores are FIFOs, so a later
// request (another thread's, or this one's own stencil) may evict an entry,
// and the caller's (and `parts`') hold is what keeps it alive.
//   anchored_grid          every node filled, as Python's; `parts` (a test's)
//                          receives what it summed, and `why` the decline's
//                          name;
//   anchored_grid_reading  only the nodes the given pairs read, as
//                          `get_grid_reading` (every value read is the whole
//                          grid's bit for bit).
std::shared_ptr<const Grid> anchored_grid(cd eps_t, double k2, double r_max, double zp_min, double zp_max,
                                          double omega, double mu, bool has_r_min, double r_min,
                                          uintptr_t cancel_flag = 0, AnchorParts *parts = nullptr,
                                          std::string *why = nullptr);
std::shared_ptr<const Grid> anchored_grid_reading(cd eps_t, double k2, double r_max, double zp_min, double zp_max,
                                                  double omega, double mu, double r_min, const double *above, size_t A, const double *below,
                                  size_t B, double ground_z, uintptr_t cancel_flag = 0);

// TEST HOOK: `_on_exact_nodes`' resampling alone, from `lat` (every node
// held; its ln R step `R_STEP_LOG`) onto the served axes lnr0 + i R_STEP_LOG
// (n_r), th0 + j dth (n_th) and the ladder `zp_nodes`; `r_first` receives
// which in-plane axis was contracted first.
Grid resample_onto(const Grid &lat, double lnr0, int64_t n_r, double th0, double dth, int64_t n_th,
                   const std::vector<double> &zp_nodes, bool *r_first = nullptr);

// What the anchored route built, for tests (never for control), as
// `_transmitted_anchors.STATS`: anchors and blends made, requests declined,
// and anchor nodes filled.
struct AnchorStats {
    int64_t anchor_fills = 0, blends = 0, declined = 0, nodes_filled = 0;
};
AnchorStats anchor_stats();
// Forget every anchor and blend (`_transmitted_anchors.reset()`), and put
// the anchor store's capacity back to Python's `_ANCHORS_MAX` (96).
void anchor_reset();
// TEST HOOK: the anchor store's capacity, so a gate can saturate the FIFO
// with a few anchors rather than 96 (never for control).
void anchor_capacity(size_t max);

// `tgrid_eval`'s nodes over every (above, below) pair: the (n_zp, n_r, n_th)
// mask `get_grid_reading` fills.
std::vector<uint8_t> read_nodes(const Grid &g, const double *above, size_t A, const double *below, size_t B,
                                double ground_z);

// The query's extremes over one projection call (`transmitted_field_proj_
// batch`'s six returns).
struct Extremes {
    double r_lo = 0, r_hi = 0, th_lo = 0, th_hi = 0, zp_lo = 0, zp_hi = 0;
};

// The (A, B) projected table in ROLE order -- `above` (A, 3) with its
// tangents, `below` (B, 3) with its -- as `transmitted_field_proj_batch`
// computes it: `transposed` false is the upward table (observer above),
// true the downward one's role-order table (its caller transposes it into
// (n_obs, n_src)). `out` is A * B, row major.
void project(const Grid &g, const double *above, const double *t_above, size_t A, const double *below,
             const double *t_below, size_t B, double ground_z, double k_p, cd k_m, bool transposed, cd *out,
             Extremes &ext);

// `TransmittedGrid.eval` of the extremes (`_proj_accel`'s check): the name of
// the refusal it raises, or empty when the query is served.
std::string eval_refusal(const Grid &g, const Extremes &ext);

// `serve_plan`'s cross-medium section over the plan's nodes: `obs_a` (n_a, 3)
// above, `obs_b` (n_b, 3) below. Throws `Refused` with the refusal's name
// (range, depth, grazing) where Python raises.
struct CrossPlan {
    double r_cross_max = 0, r_cross_min = 0, zp_min = 0, zp_max = 0;
};
CrossPlan cross_extents(const double *obs_a, size_t n_a, const double *obs_b, size_t n_b, double ground_z,
                        double k_p, cd k_m);

// `near_q_factor(*cross_pair_separation(seg_l, seg_r, a_idx, b_idx))`:
// `seg_l` / `seg_r` (n, 3) over every segment.
int64_t near_q_factor(const double *seg_l, const double *seg_r, const std::vector<int64_t> &a_idx,
                      const std::vector<int64_t> &b_idx);

}  // namespace somm_trans
