// The B-spline basis' accelerator kernels, Python-free (momwire#1517 step 0):
// every function `_accel_bspline.cpp` binds, by its bound name and with its
// bound arguments, over `mw::nd` arrays (`_mw_nd.h`) instead of numpy's. The
// arithmetic is `_bspline_core.cpp`'s, which is the text the extension TU
// compiled before the split; the extension now calls these.
//
// Arrays: an argument is a `mw::nd::array_t` over the caller's memory
// (`array_t::borrow`), any strides where the bound function took any (a
// write-through Z), C-contiguous where it took `c_style`; a result is
// allocated by the current host (`mw::nd::current_host()`: the default host
// allocates with `new`; the extension installs numpy's). A `mw::nd::object`
// argument is None (`mw::nd::none()`) or an array the host casts.
//
// Errors are C++ exceptions with the extension's wording: std::runtime_error
// for a bad call, std::domain_error / std::out_of_range for pybind11's own
// array checks, and the cancellation machinery's `mw::AbortedError`.
#pragma once

#include "_mw_nd.h"

#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <tuple>

namespace mw {
namespace bspline {

// `BSPLINE_FAR_MAX_P` and `BSPLINE_MOMENT_MAX_D`, which the extension
// exports (momwire#999).
extern const int FAR_MAX_P;
extern const int MOMENT_MAX_D;
// Whether this build's windowed assemblers and off-edge moments carry the
// AVX2 lane kernels (momwire#1290), which the extension reports.
extern const bool WINDOWED_LANES_1290;
extern const bool OFFEDGE_LANES_1290;
// Whether the tiled window's split lane kernel is compiled
// (`assemble_Z_bspline_windowed_tiles_split`): the AVX2 and AVX-512 lane
// backends. A caller with a choice of source takes the split one where this
// is true and the packed one (`assemble_Z_bspline_windowed_tiles`) elsewhere.
extern const bool WINDOWED_TILES_SPLIT;


// momwire#2256: where an off-edge moment kernel call writes. By default a
// call returns its own (d+1, d+1, N_i, N_j) array; given a MomentOut it
// writes pair (i, j)'s moment pP straight into the caller's block instead, at
// base[(pP * Ni + rows[i]) * Nj + cols[j]], and returns an empty array: a
// split off-edge block's leaves land where `place` used to copy them
// (`_bspline_fill_core.cpp`). Each moment is the same double either way.
// The maps must send distinct (i, j) to distinct entries.
struct MomentOut {
    std::complex<double> *base = nullptr;
    size_t Ni = 0, Nj = 0;                         // the block's (Ni, Nj)
    const size_t *rows = nullptr, *cols = nullptr;  // (N_i,) and (N_j,)
};

double bspline_j_static_moment_py(
    int p,
    int q,
    double alpha,
    double beta,
    double A,
    double B,
    double a);

double bspline_d_ek_moment_py(
    int p,
    int q,
    double alpha,
    double beta,
    double A,
    double B,
    double a);

double bspline_j_static_far_py(
    int p,
    int q,
    double alpha,
    double beta,
    double A,
    double B,
    double a);

nd::array_t<std::complex<double>> seg_seg_reg_moments_bspline_swept(
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> R,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> wu_pow,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> k_array);

nd::array_t<std::complex<double>> seg_seg_reg_moments_bspline_swept_ek(
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> R,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> wu_pow,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> k_array,
    double a_ek);

nd::array_t<std::complex<double>> seg_seg_reg_moments_bspline_swept_window(
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> R,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> wu_row,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> wu_col,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> k_array);

nd::array_t<std::complex<double>> seg_seg_reg_moments_bspline_swept_ek_window(
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> R,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> wu_row,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> wu_col,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> k_array,
    double a_ek);

nd::array_t<std::complex<double>> seg_seg_full_moments_bspline(
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_l_i,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_r_i,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_l_j,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_r_j,
    double a_squared,
    double k,
    int max_d,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> gl_t,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> gl_w,
    bool reference,
    const mw::bspline::MomentOut *out = nullptr);

nd::array_t<std::complex<double>> seg_seg_full_moments_bspline_cplx(
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_l_i,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_r_i,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_l_j,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_r_j,
    double a_squared,
    std::complex<double> k,
    int max_d,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> gl_t,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> gl_w,
    bool reference,
    const mw::bspline::MomentOut *out = nullptr);

nd::array_t<std::complex<double>> seg_seg_full_moments_bspline_tiered(
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_l_i,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_r_i,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_l_j,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_r_j,
    double a_squared,
    double k,
    int max_d,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tier_t,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tier_w,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> tier_n_qp,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tier_ratio,
    bool reference,
    const mw::bspline::MomentOut *out = nullptr);

// The pair-order ladder's tier of every pair of a block (momwire#1772):
// the table the tiered kernels route by, for the tests.
nd::array_t<int64_t> bspline_pair_tiers(
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_l_i,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_r_i,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_l_j,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_r_j,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tier_t,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tier_w,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> tier_n_qp,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tier_ratio);

nd::array_t<std::complex<double>> seg_seg_full_moments_bspline_cplx_tiered(
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_l_i,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_r_i,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_l_j,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_r_j,
    double a_squared,
    std::complex<double> k,
    int max_d,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tier_t,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tier_w,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> tier_n_qp,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tier_ratio,
    bool reference,
    const mw::bspline::MomentOut *out = nullptr);

nd::array_t<std::complex<double>> seg_seg_full_moments_sinusoidal_tiered(
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_l_i,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_r_i,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_l_j,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_r_j,
    double a_squared,
    std::complex<double> k,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tier_t,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tier_w,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> tier_n_qp,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tier_ratio,
    bool reference);

nd::array_t<std::complex<double>> seg_seg_full_moments_sinusoidal_tiered_ek(
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_l_i,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_r_i,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_l_j,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_r_j,
    double a_squared,
    double k,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tier_t,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tier_w,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> tier_n_qp,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tier_ratio,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> group_i,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> group_j,
    double a_ek,
    nd::object b_j_obj);

void assemble_Z_sinusoidal_windowed(
    nd::array_t<std::complex<double>, nd::array::c_style | nd::array::forcecast> J,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> rows_seg,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> cols_seg,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> starts,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> jbasis,
    nd::array_t<std::complex<double>, nd::array::c_style | nd::array::forcecast> coef,
    nd::array_t<std::complex<double>, nd::array::c_style | nd::array::forcecast> dcoef,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tangents_rows,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tangents_cols,
    std::complex<double> c_a,
    std::complex<double> c_phi,
    nd::object w_a_obj,
    nd::object w_phi_obj,
    nd::array_t<std::complex<double>> Z,
    uintptr_t cancel_flag);

nd::array_t<std::complex<double>> field_pair_moments_sinusoidal(
    nd::array_t<std::complex<double>, nd::array::c_style | nd::array::forcecast> F,
    nd::array_t<std::complex<double>, nd::array::c_style | nd::array::forcecast> W_obs,
    nd::array_t<std::complex<double>, nd::array::c_style | nd::array::forcecast> W_src);

nd::array_t<std::complex<double>> parallel_pair_moments_sinusoidal(
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> c_i,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> t_i,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> h_i,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> c_j,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> t_j,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> h_j,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> a2,
    std::complex<double> k,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> gt,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> gw,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> gx,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> gwx,
    nd::object a_ek_obj,
    nd::object b_ek_obj);

nd::array_t<std::complex<double>> seg_seg_full_moments_bspline_swept(
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_l_i,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_r_i,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_l_j,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_r_j,
    double a_squared,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> k_array,
    int max_d,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> gl_t,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> gl_w);

nd::array_t<std::complex<double>> seg_seg_full_moments_bspline_ek(
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_l_i,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_r_i,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_l_j,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_r_j,
    double a_squared,
    double k,
    int max_d,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> gl_t,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> gl_w,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> group_i,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> group_j,
    double a_ek,
    bool reference,
    double a_ek_src,
    const mw::bspline::MomentOut *out = nullptr);

nd::array_t<std::complex<double>> seg_seg_full_moments_bspline_ek_tiered(
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_l_i,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_r_i,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_l_j,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_r_j,
    double a_squared,
    double k,
    int max_d,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tier_t,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tier_w,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> tier_n_qp,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tier_ratio,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> group_i,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> group_j,
    double a_ek,
    bool reference,
    double a_ek_src,
    const mw::bspline::MomentOut *out = nullptr);

nd::array_t<std::complex<double>> seg_seg_full_moments_bspline_swept_ek(
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_l_i,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_r_i,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_l_j,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_r_j,
    double a_squared,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> k_array,
    int max_d,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> gl_t,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> gl_w,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> group_i,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> group_j,
    double a_ek,
    bool reference,
    double a_ek_src);

nd::array_t<std::complex<double>> seg_seg_full_moments_bspline_swept_ek_tiered(
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_l_i,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_r_i,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_l_j,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_r_j,
    double a_squared,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> k_array,
    int max_d,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tier_t,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tier_w,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> tier_n_qp,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tier_ratio,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> group_i,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> group_j,
    double a_ek,
    bool reference,
    double a_ek_src);

nd::array_t<double> seg_seg_static_moments_bspline_uniform(
    double h,
    double a,
    size_t N,
    int max_d,
    uintptr_t cancel_flag,
    uintptr_t poll_probe);

nd::array_t<double> seg_seg_static_moments_bspline_uniform_ek(
    double h,
    double a,
    size_t N,
    int max_d,
    double a_ek,
    uintptr_t cancel_flag);

nd::array_t<double> toeplitz_gather_rows(
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> table,
    size_t N,
    size_t r0,
    size_t r1);

nd::array_t<double> reg_distance_table(
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> s_row,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> s_col,
    double a2);

// `_seg_seg_reg_moments_from_geometry` at a complex k on the square
// geometry: R (n q, n q), wu_pow (nd, n, q) -> (nd, nd, n, n) (momwire#1752).
nd::array_t<std::complex<double>> seg_seg_reg_moments_bspline_cplx(
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> R,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> wu_pow,
    std::complex<double> k);

// The k^2 term of the same-edge remainder, exact less grid, added in place to
// its moments J (n_k, nd, nd, nr, nc) at the wavenumbers ks (momwire#2471,
// `_bspline_same_edge_k2_inline.h`). `arc` holds the edge's n_ends segment ends;
// rows / cols are the window's segments, local to it; t01 / w01 the
// remainder's own [0, 1] rule of nq points. Returns the pairs moved, which
// `same_edge_k2_pairs` totals over the process (a gate's evidence of the
// route that ran).
int64_t same_edge_k2_add(std::complex<double> *J, const std::complex<double> *ks, size_t n_k, int nd,
                         const double *arc, size_t n_ends, const int64_t *rows, size_t nr, const int64_t *cols,
                         size_t nc, double a, bool ek, const double *t01, const double *w01, size_t nq);
int64_t same_edge_k2_pairs();

nd::array_t<std::complex<double>> same_edge_corr_combine(
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> A_st,
    nd::array_t<std::complex<double>, nd::array::c_style | nd::array::forcecast> A_reg,
    nd::array_t<std::complex<double>, nd::array::c_style | nd::array::forcecast> J);

nd::array_t<double> seg_seg_static_moments_bspline_uniform_table(
    double h,
    double a,
    size_t N,
    int max_d);

nd::array_t<double> seg_seg_static_moments_bspline_uniform_ek_table(
    double h,
    double a,
    size_t N,
    int max_d,
    double a_ek);

void assemble_Z_bspline_weighted_windowed(
    nd::array_t<std::complex<double>, nd::array::c_style | nd::array::forcecast> J_chunk,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> support_seg,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> polys,
    nd::array_t<std::complex<double>, nd::array::c_style | nd::array::forcecast> wA_win,
    nd::array_t<std::complex<double>, nd::array::c_style | nd::array::forcecast> wPhi_win,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> m_idx,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> n_idx,
    int64_t i0,
    int64_t i1,
    int64_t j0,
    int64_t j1,
    double omega,
    double eps_,
    double mu_,
    std::complex<double> scale,
    nd::array_t<std::complex<double>> Z,
    uintptr_t cancel_flag,
    nd::object row_of,
    bool reference);

void assemble_Z_bspline_windowed_cplx_eps(
    nd::array_t<std::complex<double>, nd::array::c_style | nd::array::forcecast> J_chunk,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> support_seg,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> polys,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tangents,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> m_idx,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> n_idx,
    int64_t i0,
    int64_t i1,
    int64_t j0,
    int64_t j1,
    double omega,
    std::complex<double> eps_,
    double mu_,
    nd::array_t<std::complex<double>> Z,
    uintptr_t cancel_flag,
    nd::object row_of,
    bool reference);

void assemble_Z_bspline_weighted_windowed_cplx_eps(
    nd::array_t<std::complex<double>, nd::array::c_style | nd::array::forcecast> J_chunk,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> support_seg,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> polys,
    nd::array_t<std::complex<double>, nd::array::c_style | nd::array::forcecast> wA_win,
    nd::array_t<std::complex<double>, nd::array::c_style | nd::array::forcecast> wPhi_win,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> m_idx,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> n_idx,
    int64_t i0,
    int64_t i1,
    int64_t j0,
    int64_t j1,
    double omega,
    std::complex<double> eps_,
    double mu_,
    std::complex<double> scale,
    nd::array_t<std::complex<double>> Z,
    uintptr_t cancel_flag,
    nd::object row_of,
    bool reference);

void assemble_Z_bspline_windowed(
    nd::array_t<std::complex<double>, nd::array::c_style | nd::array::forcecast> J_chunk,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> support_seg,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> polys,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tangents,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> m_idx,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> n_idx,
    int64_t i0,
    int64_t i1,
    int64_t j0,
    int64_t j1,
    double omega,
    double eps_,
    double mu_,
    nd::array_t<std::complex<double>> Z,
    uintptr_t cancel_flag,
    nd::object row_of,
    bool reference);

// momwire#2166: `assemble_Z_bspline_windowed` on a window whose moments are
// never materialised. `source(rows, nr, cols, nc, out)` writes the window's
// J at observer segments `rows` (each in [i0, i1)) against source segments
// `cols` (each in [j0, j1)), C-contiguous (d+1, d+1, nr, nc): the values a
// J_chunk would hold there. It is called from inside a parallel region, on
// lists of at most a tile's segments, and must not throw. Z (any strides) is
// added to exactly as `assemble_Z_bspline_windowed(J_chunk, ...)` adds to
// it, bit for bit: where the lane kernel is compiled (WINDOWED_LANES_1290)
// each tile of (m, n) runs that kernel on a tile-local window; elsewhere
// one source call fills the whole window and the windowed kernel runs on it.
// Free space and the dense target only (no row map, no complex eps).
using WindowSource = std::function<void(const int64_t *rows, size_t nr, const int64_t *cols, size_t nc,
                                        std::complex<double> *out)>;
void assemble_Z_bspline_windowed_tiles(
    const WindowSource &source,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> support_seg,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> polys,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tangents,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> m_idx,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> n_idx,
    int64_t i0,
    int64_t i1,
    int64_t j0,
    int64_t j1,
    double omega,
    double eps_,
    double mu_,
    nd::array_t<std::complex<double>> Z,
    uintptr_t cancel_flag);
// The call above with the window's J SPLIT: `source(rows, nr, cols, nc,
// out)` writes C-contiguous (d+1, d+1, 2, nr, nc) doubles, each moment's
// real parts then its imaginary parts, and the tiles run the split lane
// kernel. Z is added to exactly as the call above adds to it, bit for bit.
using WindowSourceSplit = std::function<void(const int64_t *rows, size_t nr, const int64_t *cols, size_t nc,
                                             double *out)>;
void assemble_Z_bspline_windowed_tiles_split(
    const WindowSourceSplit &source,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> support_seg,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> polys,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tangents,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> m_idx,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> n_idx,
    int64_t i0,
    int64_t i1,
    int64_t j0,
    int64_t j1,
    double omega,
    double eps_,
    double mu_,
    nd::array_t<std::complex<double>> Z,
    uintptr_t cancel_flag);
// momwire#2063 step 2a: `assemble_Z_bspline_weighted_windowed` on a window
// whose moments are never materialised, as the call above is to
// `assemble_Z_bspline_windowed`: the image block's assembly from its class
// values. `wA_win` / `wPhi_win` are the window's (i1 - i0, j1 - j0) weights;
// `n_segs` bounds the supports (there are no tangents to read it from).
void assemble_Z_bspline_weighted_windowed_tiles(
    const WindowSource &source,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> support_seg,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> polys,
    nd::array_t<std::complex<double>, nd::array::c_style | nd::array::forcecast> wA_win,
    nd::array_t<std::complex<double>, nd::array::c_style | nd::array::forcecast> wPhi_win,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> m_idx,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> n_idx,
    int64_t n_segs,
    int64_t i0,
    int64_t i1,
    int64_t j0,
    int64_t j1,
    double omega,
    double eps_,
    double mu_,
    std::complex<double> scale,
    nd::array_t<std::complex<double>> Z,
    uintptr_t cancel_flag);
// Process totals of the calls above (TEST HOOK, momwire#2166): calls whose
// window ran tile by tile, and calls whose window was materialised; and the
// weighted twin's (momwire#2063 step 2a).
struct WindowTileCounts {
    int64_t tiled = 0, whole = 0, tiles = 0, wtiled = 0, wwhole = 0;
    int64_t split_tiles = 0;  // of `tiles`, those run by the split lane kernel
};
WindowTileCounts window_tile_counts();

nd::array_t<std::complex<double>> assemble_Z_bspline(
    nd::array_t<std::complex<double>, nd::array::c_style | nd::array::forcecast> J,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> support_seg,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> polys,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> td_all,
    double omega,
    double eps_,
    double mu_,
    int max_d,
    uintptr_t cancel_flag);

nd::array_t<std::complex<double>> assemble_Z_bspline_weighted(
    nd::array_t<std::complex<double>, nd::array::c_style | nd::array::forcecast> J,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> support_seg,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> polys,
    nd::array_t<std::complex<double>, nd::array::c_style | nd::array::forcecast> wA_all,
    nd::array_t<std::complex<double>, nd::array::c_style | nd::array::forcecast> wPhi_all,
    double omega,
    double eps_,
    double mu_,
    int max_d,
    uintptr_t cancel_flag);

nd::array_t<std::complex<double>> assemble_Z_bspline_cplx_eps(
    nd::array_t<std::complex<double>, nd::array::c_style | nd::array::forcecast> J,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> support_seg,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> polys,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> td_all,
    double omega,
    std::complex<double> eps_,
    double mu_,
    int max_d,
    uintptr_t cancel_flag);

nd::array_t<std::complex<double>> assemble_Z_bspline_weighted_cplx_eps(
    nd::array_t<std::complex<double>, nd::array::c_style | nd::array::forcecast> J,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> support_seg,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> polys,
    nd::array_t<std::complex<double>, nd::array::c_style | nd::array::forcecast> wA_all,
    nd::array_t<std::complex<double>, nd::array::c_style | nd::array::forcecast> wPhi_all,
    double omega,
    std::complex<double> eps_,
    double mu_,
    int max_d,
    uintptr_t cancel_flag);

nd::array_t<std::complex<double>> assemble_Z_bspline_swept(
    nd::array_t<std::complex<double>, nd::array::c_style | nd::array::forcecast> J,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> support_seg,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> polys,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tangents_row,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tangents_col,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> omega_array,
    double eps_,
    double mu_,
    int max_d);

nd::array_t<std::complex<double>> bspline_assemble_offedge_block(
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> supp_I,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> polys_I,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> segl_I,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> segr_I,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tan_I,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> supp_J,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> polys_J,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> segl_J,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> segr_J,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tan_J,
    double a_squared,
    double k,
    double omega,
    double eps_,
    double mu_,
    int max_d,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> gl_t,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> gl_w,
    uintptr_t cancel_flag);

nd::array_t<std::complex<double>> bspline_assemble_offedge_block_refl(
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> supp_I,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> polys_I,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> segl_I,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> segr_I,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tan_I,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> supp_J,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> polys_J,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> segl_J,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> segr_J,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tan_J,
    double a_squared,
    double k,
    double omega,
    double eps_,
    double mu_,
    int max_d,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> gl_t,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> gl_w,
    std::complex<double> eps_t,
    std::complex<double> phi_c0,
    std::complex<double> phi_c1,
    uintptr_t cancel_flag);

nd::array_t<std::complex<double>> bspline_assemble_offedge_block_ek(
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> supp_I,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> polys_I,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> segl_I,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> segr_I,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tan_I,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> supp_J,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> polys_J,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> segl_J,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> segr_J,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tan_J,
    double a_squared,
    double k,
    double omega,
    double eps_,
    double mu_,
    int max_d,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> gl_t,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> gl_w,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> group_I,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> group_J,
    double a_ek,
    uintptr_t cancel_flag,
    bool reference);

nd::array_t<std::complex<double>> bspline_assemble_offedge_block_ek_tiered(
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> supp_I,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> polys_I,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> segl_I,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> segr_I,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tan_I,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> supp_J,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> polys_J,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> segl_J,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> segr_J,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tan_J,
    double a_squared,
    double k,
    double omega,
    double eps_,
    double mu_,
    int max_d,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tier_t,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tier_w,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> tier_n_qp,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tier_ratio,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> group_I,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> group_J,
    double a_ek,
    nd::array_t<uint8_t, nd::array::c_style | nd::array::forcecast> phase_ok_I,
    nd::array_t<uint8_t, nd::array::c_style | nd::array::forcecast> phase_ok_J,
    int64_t limited_below,
    uintptr_t cancel_flag,
    bool reference);

nd::array_t<std::complex<double>> bspline_assemble_offedge_block_refl_ek(
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> supp_I,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> polys_I,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> segl_I,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> segr_I,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tan_I,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> supp_J,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> polys_J,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> segl_J,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> segr_J,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tan_J,
    double a_squared,
    double k,
    double omega,
    double eps_,
    double mu_,
    int max_d,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> gl_t,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> gl_w,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> group_I,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> group_J,
    double a_ek,
    std::complex<double> eps_t,
    std::complex<double> phi_c0,
    std::complex<double> phi_c1,
    uintptr_t cancel_flag,
    bool reference);

nd::array_t<std::complex<double>> bspline_assemble_offedge_block_refl_ek_tiered(
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> supp_I,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> polys_I,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> segl_I,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> segr_I,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tan_I,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> supp_J,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> polys_J,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> segl_J,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> segr_J,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tan_J,
    double a_squared,
    double k,
    double omega,
    double eps_,
    double mu_,
    int max_d,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tier_t,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tier_w,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> tier_n_qp,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tier_ratio,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> group_I,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> group_J,
    double a_ek,
    std::complex<double> eps_t,
    std::complex<double> phi_c0,
    std::complex<double> phi_c1,
    nd::array_t<uint8_t, nd::array::c_style | nd::array::forcecast> phase_ok_I,
    nd::array_t<uint8_t, nd::array::c_style | nd::array::forcecast> phase_ok_J,
    int64_t limited_below,
    uintptr_t cancel_flag,
    bool reference);

std::tuple<nd::array_t<std::complex<double>>, nd::array_t<std::complex<double>>, nd::array_t<std::complex<double>>> assemble_Z_enrich(
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> spec_seg,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> spec_origin,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_l,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> seg_r,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> h_per_seg,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> tangents,
    nd::array_t<int64_t, nd::array::c_style | nd::array::forcecast> supp_seg_poly,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> polys_poly,
    double a_squared,
    double k,
    double omega,
    double eps_,
    double mu_,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> gl_t01,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> gl_w01,
    nd::array_t<double, nd::array::c_style | nd::array::forcecast> proj_coeffs);

}  // namespace bspline
}  // namespace mw
