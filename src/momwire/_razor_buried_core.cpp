// razor2p's buried fill in C++: see `_razor_buried_core.h`.
#include "_razor_buried_core.h"

#include "_razor_crossing_core.h"
#include "_near_interface_eval.h"  // FeatureFill (momwire#1860)

#include "_somm_below_grid_core.h"
#include "_somm_below_fill_core.h"
#include "_somm_below_proj_core.h"
#include "_somm_below_remainder_inline.h"
#include "_somm_grid_core.h"
#include "_somm_proj_core.h"

#include <algorithm>
#include <cmath>
#include <limits>

#if defined(_OPENMP)
#include <omp.h>
#endif
#include <cstdio>
#include <set>
#include <stdexcept>

namespace mw {
namespace razor {

namespace {

// The knot each basis is centred on, read off its side-A wing
// (`_knot_points`): seg_p0[s_a] + (rise ? h : 0) * seg_t[s_a].
void knot_point(const Front &g, int64_t m, double *out) {
    const int64_t s = g.wing_seg[static_cast<size_t>(2 * m)];
    const double along = g.wing_rise.p[2 * m] ? g.seg_h[static_cast<size_t>(s)] : 0.0;
    for (int c = 0; c < 3; c++)
        out[c] = g.seg_p0[static_cast<size_t>(3 * s + c)] + along * g.seg_t[static_cast<size_t>(3 * s + c)];
}

constexpr const char *BELOW_TABLE_MISSING = "below-table";

// `_load_in_place`'s `np.add.at(Z, (rows, cols), vals)`: unbuffered, in the
// stencil's order, onto the column-major matrix.
void add_loading(const Front &f, std::vector<cd> &z) {
    const size_t n = static_cast<size_t>(f.n_basis);
    for (size_t i = 0; i < f.load_rows.size(); i++) {
        cd &e = z[static_cast<size_t>(f.load_rows[i]) + static_cast<size_t>(f.load_cols[i]) * n];
        e = cd(e.real() + f.load_vals[i].real(), e.imag() + f.load_vals[i].imag());
    }
}

// CPython's complex product (`_Py_c_prod`), unfused.
cd py_prod(cd a, cd b) {
    return cd(a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real());
}

[[noreturn]] void raise_value(const std::string &m) {
    throw FrontError(FrontErrorKind::value_error, m, true);
}

std::string py_g6(double x) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.6g", x);
    return buf;
}

// The below medium's numbers (`BelowMediumGround` at the fill's omega).
struct BelowMedium {
    cd eps_t, k_m, eps_m, a_m, c_a, c_phi;
};

BelowMedium below_medium(const Front &f) {
    BelowMedium m;
    // `_ground_refl.eps_tilde`: complex(eps_r, -sigma / (omega * eps0))
    m.eps_t = cd(f.ground_eps_r_, (-f.ground_sigma_) / (f.omega * EPS));
    m.k_m = somm_below::k_medium(m.eps_t, f.k);
    // `solver.eps * eps_t`, `(1.0 - eps_t) / (1.0 + eps_t)`, `1j * omega * mu`,
    // `1j * omega * eps_m`: CPython's complex arithmetic, a float promoted.
    m.eps_m = py_prod(cd(EPS, 0.0), m.eps_t);
    m.a_m = somm_core::py_quot(cd(1.0 - m.eps_t.real(), 0.0 - m.eps_t.imag()),
                               cd(1.0 + m.eps_t.real(), 0.0 + m.eps_t.imag()));
    const cd j_omega = py_prod(cd(0.0, 1.0), cd(f.omega, 0.0));
    m.c_a = py_prod(j_omega, cd(MU, 0.0));
    m.c_phi = py_prod(j_omega, m.eps_m);
    return m;
}

// `_potential_ground._r1_max_exact`: max hypot(hypot(dx, dy), d_o + d_s) x 1.001.
double r1_max_exact(const std::vector<double> &obs, const std::vector<double> &ends,
                    const std::vector<double> &d_o, const std::vector<double> &d_s,
                    const std::vector<size_t> *so = nullptr,
                    const std::vector<size_t> *se = nullptr) {
    const size_t no = so ? so->size() : d_o.size(), ne = se ? se->size() : d_s.size();
    double best = -std::numeric_limits<double>::infinity();
    bool nan = false;
    for (size_t a = 0; a < no; a++) {
        const size_t i = so ? (*so)[a] : a;
        for (size_t b = 0; b < ne; b++) {
            const size_t j = se ? (*se)[b] : b;
            const double rho = std::hypot(obs[3 * i] - ends[3 * j], obs[3 * i + 1] - ends[3 * j + 1]);
            const double v = std::hypot(rho, d_o[i] + d_s[j]);
            if (std::isnan(v)) nan = true;
            if (v > best) best = v;
        }
    }
    if (nan) return std::numeric_limits<double>::quiet_NaN();
    return best * 1.001;
}

// `r1_bracket_one_bucket(lo, hi, eps_t, k2)`.
bool r1_bracket_one_bucket(double lo, double hi, cd eps_t, double k2) {
    const double lam_m = somm_below::lambda_m(eps_t, k2);
    const double cap = somm_below::R1_CAP_LAMBDA_M;
    const double x_lo = std::min(lo / lam_m, cap) * (1.0 - 1e-9);
    const double x_hi = std::min(hi / lam_m, cap) * (1.0 + 1e-9);
    if (!(std::isfinite(x_lo) && std::isfinite(x_hi)) || x_lo > x_hi) return false;
    return somm_core::r1_bucket_wl(x_lo) == somm_core::r1_bucket_wl(x_hi);
}

// `_potential_ground._r1_max_below`: the bracket over 64 support directions
// when it proves one bucket (the grid reads the radius only through its
// bucket), else the exact walk. Which value is returned within a bucket
// moves no table, so the support values' rounding is not the numpy one.
double r1_max_below(const std::vector<double> &obs, const std::vector<double> &ends,
                    const std::vector<double> &d_o, const std::vector<double> &d_s, cd eps_t,
                    double k_p) {
    const size_t no = d_o.size(), ne = d_s.size();
    if (no == 0 || ne == 0) return r1_max_exact(obs, ends, d_o, d_s);
    constexpr int K = 64;
    std::vector<size_t> i_o(K), i_e(K);
    double span = -std::numeric_limits<double>::infinity();
    for (int q = 0; q < K; q++) {
        const double th = 2.0 * M_PI * q / K;
        const double ux = std::cos(th), uy = std::sin(th);
        double pmax = -std::numeric_limits<double>::infinity(), emin = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < no; i++) {
            const double v = obs[3 * i] * ux + obs[3 * i + 1] * uy;
            if (v > pmax) {
                pmax = v;
                i_o[q] = i;
            }
        }
        for (size_t j = 0; j < ne; j++) {
            const double v = ends[3 * j] * ux + ends[3 * j + 1] * uy;
            if (v < emin) {
                emin = v;
                i_e[q] = j;
            }
        }
        span = std::max(span, pmax - emin);
    }
    double scale = 1.0;
    for (size_t i = 0; i < no; i++) scale = std::max({scale, std::fabs(obs[3 * i]), std::fabs(obs[3 * i + 1])});
    for (size_t j = 0; j < ne; j++) scale = std::max({scale, std::fabs(ends[3 * j]), std::fabs(ends[3 * j + 1])});
    const double rho_hi = (std::max(span, 0.0) + 1e-9 * scale) / std::cos(M_PI / K);
    double mo = 0.0, ms = 0.0;
    size_t ao = 0, as = 0;
    for (size_t i = 0; i < no; i++) {
        mo = std::max(mo, std::fabs(d_o[i]));
        if (d_o[i] > d_o[ao]) ao = i;
    }
    for (size_t j = 0; j < ne; j++) {
        ms = std::max(ms, std::fabs(d_s[j]));
        if (d_s[j] > d_s[as]) as = j;
    }
    const double hi = std::hypot(rho_hi, mo + ms) * 1.001 * (1.0 + 1e-9);
    std::set<size_t> so_set(i_o.begin(), i_o.end()), se_set(i_e.begin(), i_e.end());
    so_set.insert(ao);
    se_set.insert(as);
    std::vector<size_t> so(so_set.begin(), so_set.end()), se(se_set.begin(), se_set.end());
    const double lo = r1_max_exact(obs, ends, d_o, d_s, &so, &se);
    if (std::isfinite(hi) && r1_bracket_one_bucket(lo, hi, eps_t, k_p)) return hi;
    return r1_max_exact(obs, ends, d_o, d_s);
}

// The below remainder of one medium front (`RemainderBelow.field_windows` at
// n_moment = 2, n_qp flat): `somm_below::Remainder`, raising as razor raises.
struct RazorRaise {
    [[noreturn]] static void value(const std::string &m) { raise_value(m); }
};
struct BelowRemainder : somm_below::Remainder<RazorRaise> {
    const Front *f = nullptr;
    double r1 = 0.0;  // the radius the grid was asked for (momwire#2351)
};

// The path points (each wing's centroid, `_testing_paths`' NEC-5 branch).
void prepare_paths(Front &s) {
    const size_t n = static_cast<size_t>(s.n_basis);
    s.obs_pts.resize(6 * n);
    for (size_t m = 0; m < n; m++)
        for (int c3 = 0; c3 < 3; c3++) {
            s.obs_pts[6 * m + c3] = s.cent[3 * static_cast<size_t>(s.s_a[m]) + c3];
            s.obs_pts[6 * m + 3 + c3] = s.cent[3 * static_cast<size_t>(s.s_b[m]) + c3];
        }
}

// `_remainder_qp_per_source(obs, seg_p0, seg_p0 + seg_h t, ground_z,
// n_qp_sommerfeld)`: the below remainder's order keyed to grazing height per
// source segment (momwire#1672, momwire#1688: one hub segment no longer sets
// the whole fill's order). The path points are the wing centroids.
std::vector<int64_t> below_remainder_qp(const Front &s) {
    const size_t n = static_cast<size_t>(s.n_basis), ns = static_cast<size_t>(s.n_seg);
    std::vector<double> obs(6 * n), src_r(3 * ns);
    for (size_t m = 0; m < n; m++)
        for (int c3 = 0; c3 < 3; c3++) {
            obs[6 * m + c3] = s.cent[3 * static_cast<size_t>(s.s_a[m]) + c3];
            obs[6 * m + 3 + c3] = s.cent[3 * static_cast<size_t>(s.s_b[m]) + c3];
        }
    for (size_t g = 0; g < ns; g++)
        for (int c3 = 0; c3 < 3; c3++) src_r[3 * g + c3] = s.seg_p0[3 * g + c3] + s.seg_h[g] * s.seg_t[3 * g + c3];
    return remainder_qp_per_source(obs.data(), 2 * n, s.seg_p0.data(), src_r.data(), ns, s.ground_z,
                                   s.n_qp_sommerfeld, REMAINDER_QP_CAP, REMAINDER_QP_C);
}

int64_t wire_of_seg(const Front &f, int64_t g) {
    int64_t w = 0;
    while (f.seg_offsets[static_cast<size_t>(w) + 1] <= g) w++;
    return w;
}

// `_below_plane_grazing_refusal(geom_b, plan_skip, k_m=k_m)`: "" or the
// sentence. The angles are libm's (Python's plan walk is the C++ kernel's
// libm atan; its rectangular walk is numpy's arctan2, CPU-dispatched), so a
// minimum within 1e-12 of the floor declines rather than decide; the printed
// numbers are 4 significant digits.
std::string grazing_refusal(const Front &s, const std::vector<double> &plan_skip, cd k_m, bool *clamped) {
    if (clamped) *clamped = false;
    const double gz = s.ground_z;
    const size_t ns = static_cast<size_t>(s.n_seg);
    std::vector<double> pts;
    pts.reserve(9 * ns);
    for (int part = 0; part < 3; part++)
        for (size_t g = 0; g < ns; g++)
            for (int c = 0; c < 3; c++) {
                const double p0 = s.seg_p0[3 * g + c], h = s.seg_h[g], t = s.seg_t[3 * g + c];
                pts.push_back(part == 0 ? p0 : part == 1 ? p0 + h * t : p0 + 0.5 * h * t);
            }
    if (!plan_skip.empty()) {
        std::vector<double> kept;
        for (size_t i = 0; i < pts.size() / 3; i++) {
            bool keep = true;
            for (size_t q = 0; q < plan_skip.size() / 3; q++) {
                const double d[3] = {pts[3 * i] - plan_skip[3 * q], pts[3 * i + 1] - plan_skip[3 * q + 1],
                                     pts[3 * i + 2] - plan_skip[3 * q + 2]};
                if (!(std::sqrt((d[0] * d[0] + d[1] * d[1]) + d[2] * d[2]) > JUNCTION_TOL)) keep = false;
            }
            if (keep) kept.insert(kept.end(), pts.begin() + 3 * i, pts.begin() + 3 * i + 3);
        }
        pts.swap(kept);
    }
    const size_t np_ = pts.size() / 3;
    std::vector<double> d(np_);
    double dmin = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < np_; i++) {
        d[i] = gz - pts[3 * i + 2];
        dmin = std::min(dmin, d[i]);
    }
    double depth = 2.0 * dmin;
    const double lam_m = 2.0 * M_PI / std::hypot(k_m.real(), k_m.imag());
    const double r1_cap = (somm_below::R1_CAP_LAMBDA_M * lam_m) * (1.0 + 1e-9);
    const double floor = 0.01666666666666667 * (M_PI / 180.0);
    // The plan's pair extents: the shallowest angle over pairs with rho > 0,
    // capped only when the all-pairs minimum is under the floor with a pair
    // past the cap (`_pair_extents_below`).
    auto plan_extents = [&](bool capped, double &r1_max, double &th) {
        // A max and a min, exact in any order: rows split over threads, and
        // a pair whose ratio is plainly over the running minimum (squares,
        // a 1e-9 margin over their ~1e-16 rounding) skips its root.
        const std::ptrdiff_t npp = static_cast<std::ptrdiff_t>(np_);
        int n_chunks = 1;
#if defined(_OPENMP)
        n_chunks = std::max(1, std::min<int>(omp_get_max_threads(), static_cast<int>(np_)));
#endif
        std::vector<double> mx(static_cast<size_t>(n_chunks), 0.0),
            mn(static_cast<size_t>(n_chunks), std::numeric_limits<double>::infinity());
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static, 1) num_threads(n_chunks) if (n_chunks > 1)
#endif
        for (int ch = 0; ch < n_chunks; ch++) {
            double r1sq_hi = 0.0, ratio_lo = std::numeric_limits<double>::infinity();
            for (std::ptrdiff_t i = npp * ch / n_chunks; i < npp * (ch + 1) / n_chunks; i++)
                for (size_t j = 0; j < np_; j++) {
                    const double dx = pts[3 * i] - pts[3 * j], dy = pts[3 * i + 1] - pts[3 * j + 1];
                    const double rho2 = dx * dx + dy * dy;
                    const double hh = d[i] + d[j];
                    const double r1sq = rho2 + hh * hh;
                    r1sq_hi = std::max(r1sq_hi, r1sq);
                    if (hh > 0.0 && hh * hh > (ratio_lo * ratio_lo) * rho2 * (1.0 + 1e-9)) continue;
                    const double rho = std::sqrt(rho2);
                    if (!(rho > 0.0)) continue;
                    if (capped && !(r1sq <= r1_cap * r1_cap)) continue;
                    ratio_lo = std::min(ratio_lo, hh / rho);
                }
            mx[static_cast<size_t>(ch)] = r1sq_hi;
            mn[static_cast<size_t>(ch)] = ratio_lo;
        }
        double r1sq_max = 0.0, ratio_min = std::numeric_limits<double>::infinity();
        for (int ch = 0; ch < n_chunks; ch++) {
            r1sq_max = std::max(r1sq_max, mx[static_cast<size_t>(ch)]);
            ratio_min = std::min(ratio_min, mn[static_cast<size_t>(ch)]);
        }
        r1_max = std::sqrt(r1sq_max);
        th = std::atan(ratio_min);
    };
    double r1_max, th_min;
    plan_extents(false, r1_max, th_min);
    if (r1_max > r1_cap && !(th_min >= floor)) plan_extents(true, r1_max, th_min);
    if (depth <= 0.0) th_min = std::min(th_min, std::atan2(depth, 0.0));
    // The pairs the below remainder evaluates: path points x its Gauss
    // nodes `seg_p0 + (tq h) t`, each segment at the order it evaluates it
    // (`_below_remainder_th_min`, `below_remainder_qp`, momwire#1672 and
    // #1688). The walk below takes minima over the set, so node order is free.
    const std::vector<int64_t> qs = below_remainder_qp(s);
    std::vector<double> src;
    for (size_t g = 0; g < ns; g++) {
        std::vector<double> xq, wq;
        if (!leggauss(qs[g], xq, wq)) throw std::runtime_error("grazing order");
        for (double x : xq) {
            const double tq = 0.5 * (x + 1.0);
            for (int c = 0; c < 3; c++) src.push_back(s.seg_p0[3 * g + c] + (tq * s.seg_h[g]) * s.seg_t[3 * g + c]);
        }
    }
    // Only a pair with theta at or under U = max(th_min, floor) can move the
    // answer: a lower minimum replaces th_min (and its depth) only when under
    // it, and `near` is asked only whether some theta sits within 1e-12 of
    // the floor. So a pair whose depth sum clears tan(U) (1 + 1e-6) times its
    // separation is past U by far more than atan2's ulp and is skipped, and
    // a pair past the cap is +inf (no effect) without its atan2. The kept
    // pairs are the same arithmetic in the same (i, j) order; per-chunk
    // minima merge in chunk order with the strict `<`, so the first minimum
    // (and its depth) is the serial loop's at any thread count.
    const double u_th = std::max(th_min, floor);
    const double t_skip = u_th * (1.0 + 1e-6) < 0.5 * M_PI ? std::tan(u_th) * (1.0 + 1e-6)
                                                          : std::numeric_limits<double>::infinity();
    const double t_skip2 = (t_skip * t_skip) * (1.0 + 1e-9);
    const std::ptrdiff_t n_obs = static_cast<std::ptrdiff_t>(s.obs_pts.size() / 3);
    const size_t n_src = src.size() / 3;
    struct Min3 {
        double best, best_hh, near;
    };
    int n_chunks = 1;
#if defined(_OPENMP)
    n_chunks = std::max(1, std::min<int>(omp_get_max_threads(), static_cast<int>(n_obs)));
#endif
    std::vector<Min3> part(static_cast<size_t>(n_chunks), Min3{std::numeric_limits<double>::infinity(), 0.0,
                                                               std::numeric_limits<double>::infinity()});
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static, 1) num_threads(n_chunks) if (n_chunks > 1)
#endif
    for (int ch = 0; ch < n_chunks; ch++) {
        const std::ptrdiff_t i0 = n_obs * ch / n_chunks, i1 = n_obs * (ch + 1) / n_chunks;
        Min3 m = part[static_cast<size_t>(ch)];
        for (std::ptrdiff_t i = i0; i < i1; i++) {
            const double d_o = gz - s.obs_pts[3 * i + 2];
            for (size_t j = 0; j < n_src; j++) {
                const double dx = s.obs_pts[3 * i] - src[3 * j], dy = s.obs_pts[3 * i + 1] - src[3 * j + 1];
                const double hh = d_o + (gz - src[3 * j + 2]);
                // The skip on squares (no hypot): its rounding is ~1e-16
                // against the 1e-6 margin, and inf or NaN never skips.
                if (hh > 0.0 && hh * hh > t_skip2 * (dx * dx + dy * dy)) continue;
                const double rho = std::hypot(dx, dy);
                if (std::sqrt(rho * rho + hh * hh) > r1_cap) continue;
                const double th = std::atan2(hh, rho);
                m.near = std::min(m.near, std::fabs(th - floor));
                if (th < m.best) {
                    m.best = th;
                    m.best_hh = hh;
                }
            }
        }
        part[static_cast<size_t>(ch)] = m;
    }
    double best = std::numeric_limits<double>::infinity(), best_hh = 0.0, near = std::numeric_limits<double>::infinity();
    for (const Min3 &m : part) {
        near = std::min(near, m.near);
        if (m.best < best) {
            best = m.best;
            best_hh = m.best_hh;
        }
    }
    if (best < th_min) {
        th_min = best;
        depth = best_hh;
    }
    // momwire#2209 G1: a crossing deck (`plan_skip` names its nodes) serves a
    // pair under the floor but above the plane AT the floor, so an angle at
    // the floor reads the same table either side of it and no tie declines
    if (!plan_skip.empty() && th_min > 0.0) {
        if (clamped) *clamped = th_min < floor;
        return "";
    }
    if (std::fabs(th_min - floor) <= 1e-12 * floor || near <= 1e-12 * floor)
        throw std::runtime_error("grazing-edge");
    if (!(th_min < floor)) return "";
    char th_s[64], depth_s[64];
    std::snprintf(th_s, sizeof th_s, "%.4g", th_min * (180.0 / M_PI));
    std::snprintf(depth_s, sizeof depth_s, "%.4g", depth);
    return std::string("this deck's buried wires reach a below/below pair elevation of theta = ") + th_s +
           " deg among the pairs inside the cap, below the 0.0166667 deg grazing floor the "
           "below/below surfaces are tabulated from (the pair's two depths add to " + depth_s +
           " m, and theta = atan2(depth sum, horizontal separation)). The floor is asked only of "
           "pairs inside the cap \xe2\x80\x94 image distance R1 within 4 in-medium wavelengths, the "
           "pairs whose remainder is evaluated; past it the remainder is served as zero "
           "(momwire#1053, #1187). Below the floor the surfaces carry the lateral wave's "
           "LOGARITHMIC structure \xe2\x80\x94 measured drift 1.1 to 3.3 of scale between 2 and "
           "0.05 deg \xe2\x80\x94 which no uniform lattice resolves, and theta = 0 has no node at "
           "all because h = 0 leaves the tail without its exponential decay. Bury the wires "
           "deeper, shorten them, or wait for the log-spaced grazing band (momwire#553 U2's "
           "recorded follow-up)";
}

// `RemainderBelow.field_windows`' per-solve half on a below medium front:
// the path points (wing centroids) and wing signs the weighted rule and the
// remainder read, the source nodes and moment weights at the grazing-keyed
// order (`below_remainder_qp`, momwire#1672), the grid radius and the grid.
void prepare_below(Front &s, const BelowMedium &bm, BelowRemainder &rem) {
    const size_t n = static_cast<size_t>(s.n_basis), ns = static_cast<size_t>(s.n_seg);
    s.eps_t = bm.eps_t;
    s.c2 = bm.a_m;  // the image coefficient through the windows: A_m
    s.obs_pts.resize(6 * n);
    s.sig_a.resize(n);
    s.sig_b.resize(n);
    for (size_t m = 0; m < n; m++) {
        for (int c3 = 0; c3 < 3; c3++) {
            s.obs_pts[6 * m + c3] = s.cent[3 * static_cast<size_t>(s.s_a[m]) + c3];
            s.obs_pts[6 * m + 3 + c3] = s.cent[3 * static_cast<size_t>(s.s_b[m]) + c3];
        }
        s.sig_a[m] = s.wing_sigma[2 * m];
        s.sig_b[m] = s.wing_sigma[2 * m + 1];
    }
    std::vector<double> src_r(3 * ns);
    for (size_t g = 0; g < ns; g++)
        for (int c3 = 0; c3 < 3; c3++) src_r[3 * g + c3] = s.seg_p0[3 * g + c3] + s.seg_h[g] * s.seg_t[3 * g + c3];
    // The grid radius over path points x source ENDPOINTS (`_r1_max_below`).
    const double gz = s.ground_z;
    std::vector<double> ends(6 * ns), d_o(2 * n), d_s(2 * ns);
    std::copy(s.seg_p0.begin(), s.seg_p0.end(), ends.begin());
    std::copy(src_r.begin(), src_r.end(), ends.begin() + 3 * ns);
    for (size_t i = 0; i < 2 * n; i++) d_o[i] = gz - s.obs_pts[3 * i + 2];
    for (size_t j = 0; j < 2 * ns; j++) d_s[j] = gz - ends[3 * j + 2];
    const double r1 = r1_max_below(s.obs_pts, ends, d_o, d_s, bm.eps_t, s.k);
    somm_below::Source *src = somm_below::source();
    if (src == nullptr) throw std::runtime_error(BELOW_TABLE_MISSING);
    rem.r1 = r1;
    rem.grid = &src->get(bm.eps_t, s.k, r1, s.omega, MU, somm_below::SPACING_FILL);
    rem.build_view();
    // `leggauss(n_qp)`, the nodes `seg_l + tq * span`, `W = w_node * u ** p`,
    // each segment at its own order (momwire#1688), segment-major: segment g
    // at [off[g], off[g + 1]), W as (2, n_nodes). With one order throughout
    // this is the uniform (2, n_seg, q) layout and `rem_off` stays empty.
    const std::vector<int64_t> qs = below_remainder_qp(s);
    bool uniform = true;
    for (size_t g = 1; g < ns; g++) uniform = uniform && qs[g] == qs[0];
    std::vector<int64_t> off(ns + 1, 0);
    for (size_t g = 0; g < ns; g++) off[g + 1] = off[g] + qs[g];
    const size_t T = static_cast<size_t>(off[ns]);
    s.n_qp_rem = ns ? *std::max_element(qs.begin(), qs.end()) : s.n_qp_sommerfeld;
    s.rem_src.resize(3 * T);
    s.rem_t_src.resize(3 * T);
    s.rem_W.resize(2 * T);
    for (size_t g = 0; g < ns; g++) {
        std::vector<double> xq, wq;
        if (!leggauss(qs[g], xq, wq)) throw std::runtime_error("below remainder order");
        double span[3];
        for (int c3 = 0; c3 < 3; c3++) span[c3] = src_r[3 * g + c3] - s.seg_p0[3 * g + c3];
        const double h = std::sqrt((span[0] * span[0] + span[1] * span[1]) + span[2] * span[2]);
        const size_t a = static_cast<size_t>(off[g]), q = static_cast<size_t>(qs[g]);
        for (size_t j = 0; j < q; j++) {
            const double tq = 0.5 * (xq[j] + 1.0);
            for (int c3 = 0; c3 < 3; c3++) {
                s.rem_src[3 * (a + j) + c3] = s.seg_p0[3 * g + c3] + tq * span[c3];
                s.rem_t_src[3 * (a + j) + c3] = s.seg_t[3 * g + c3];
            }
            const double u = h * tq, w_node = 0.5 * h * wq[j];
            s.rem_W[a + j] = w_node * 1.0;
            s.rem_W[T + a + j] = w_node * u;
        }
    }
    if (uniform)
        s.rem_off.clear();
    else
        s.rem_off = off;
    const size_t q = T;  // the node count the below remainder's d_src spans
    s.grid = nullptr;
    s.grid_view.reset();
    s.n_reg = 0;
    rem.f = &s;
    rem.gz = gz;
    rem.k_p = s.k;
    rem.k_m = bm.k_m;
    rem.src = s.rem_src;
    rem.t_src = s.rem_t_src;
    rem.d_src.resize(q);
    for (size_t j = 0; j < q; j++) rem.d_src[j] = gz - rem.src[3 * j + 2];
    rem.obs = s.obs_pts.data();
    rem.t_obs = s.tans.data();
}

// One medium front's block into a fresh context, chop and (below) the lossy
// medium wired in.
const cd *fill_part(const Front &s, SolveContext &ctx, uintptr_t cancel_flag,
                    const BelowMedium *bm, BelowRemainder *rem) {
    SolveInputs in = s.solve_inputs(cancel_flag);
    const ptrdiff_t nc = static_cast<ptrdiff_t>(s.chop_rows.size());
    if (nc) {
        in.chop_rows = view<const int64_t, 1>::contiguous(s.chop_rows.data(), {nc});
        in.chop_keep_a = view<const bool, 1>::contiguous(s.chop_keep_a.data(), {nc});
        in.chop_pts = view<const double, 2>::contiguous(s.chop_pts.data(), {nc, 3});
    }
    if (s.exact) {
        // `Z_a = free; Z_a += exact correction; Z_a -= image` (momwire#1619)
        ctx.fill(in, [&](cd *z) { add_exact_correction(s, s.exact_plan, z, cancel_flag); });
        return ctx.z();
    }
    if (bm != nullptr) {
        in.k_complex = true;
        in.k_c = bm->k_m;
        in.unfused = true;
        in.c_a = bm->c_a;
        in.c_phi = bm->c_phi;
        in.comp.proj = [rem](const double *pts, const double *tans, ptrdiff_t m, cd *out) {
            rem->project(pts, tans, m, out);
        };
    }
    ctx.fill(in);
    return ctx.z();
}

}  // namespace

MediumPart medium_part(const Front &f, bool below) {
    MediumPart mp;
    mp.front.reset(new Front());
    Front &s = *mp.front;
    const auto side_of = [&](int64_t w) { return f.media_below[static_cast<size_t>(w)] != 0; };

    // The medium's wires, segments and owned bases, in wire order.
    std::vector<int64_t> seg_i, wires;
    std::vector<int64_t> remap(static_cast<size_t>(f.n_seg), -1);
    for (int64_t w = 0; w < f.n_wires; w++) {
        if (side_of(w) != below) continue;
        wires.push_back(w);
        for (int64_t g = f.seg_offsets[static_cast<size_t>(w)]; g < f.seg_offsets[static_cast<size_t>(w) + 1]; g++) {
            remap[static_cast<size_t>(g)] = static_cast<int64_t>(seg_i.size());
            seg_i.push_back(g);
        }
    }
    std::vector<int64_t> &rows = mp.rows;
    for (int64_t w : wires)
        for (int64_t m = f.basis_offsets[static_cast<size_t>(w)]; m < f.basis_offsets[static_cast<size_t>(w) + 1]; m++)
            rows.push_back(m);
    for (int64_t m = f.basis_offsets.back(); m < f.n_basis; m++)
        for (int j = 0; j < 2; j++)
            if (remap[static_cast<size_t>(f.wing_seg[static_cast<size_t>(2 * m + j)])] >= 0) {
                rows.push_back(m);
                break;
            }

    // The scalar state the fill reads: the solver's, unchanged.
    s.has_ground = true;
    s.ground_z = f.ground_z;
    s.c = f.c;
    s.k = f.k;
    s.omega = f.omega;
    s.c_a_imag = f.c_a_imag;
    s.c_phi_imag = f.c_phi_imag;
    // momwire#1614: the extended kernel on the above medium's own fill only
    // (every pair there is two above-ground segments, direct or image); the
    // below medium keeps the reduced kernel.
    s.extended_kernel = !below && f.extended_kernel;
    // momwire#1619 stage 1: the exact ring kernel on the above medium's own
    // fill, its plan built below once the chopped rows are known.
    s.exact = !below && f.exact;
    // momwire#1454: and the k-series where it serves, as Python's correction
    // over the sub-geometry reads the same switch.
    s.exact_kernel_series = f.exact_kernel_series;
    s.compose = f.compose;
    s.ground_eps_r_ = f.ground_eps_r_;
    s.ground_sigma_ = f.ground_sigma_;
    s.n_qp_sommerfeld = f.n_qp_sommerfeld;
    s.xg = f.xg;
    s.wg = f.wg;
    // The kernel's radius: the scalar on a uniform deck, else each segment
    // its wire's (`seg_a`), which the medium's wires spell by themselves.
    s.n_wires = static_cast<int64_t>(wires.size());
    s.uniform_radius = f.uniform_radius;
    s.radius_value = f.radius_value;
    s.seg_offsets.assign(1, 0);
    for (int64_t w : wires) {
        s.radius_per_wire.push_back(f.radius_per_wire[static_cast<size_t>(w)]);
        s.seg_offsets.push_back(s.seg_offsets.back() + f.seg_offsets[static_cast<size_t>(w) + 1] -
                                f.seg_offsets[static_cast<size_t>(w)]);
    }
    s.n_seg = static_cast<int64_t>(seg_i.size());
    for (int64_t g : seg_i) {
        for (int c = 0; c < 3; c++) {
            s.seg_p0.push_back(f.seg_p0[static_cast<size_t>(3 * g + c)]);
            s.seg_t.push_back(f.seg_t[static_cast<size_t>(3 * g + c)]);
        }
        s.seg_h.push_back(f.seg_h[static_cast<size_t>(g)]);
    }
    // The wings: a wing on another medium's segment becomes a ghost of the
    // live one (its segment and rise) at sigma = 0, and the row is chopped
    // ("A": wing A survives).
    const int64_t n = static_cast<int64_t>(rows.size());
    s.n_basis = n;
    s.wing_seg.assign(static_cast<size_t>(2 * n), 0);
    s.wing_rise.assign(static_cast<size_t>(2 * n), false);
    s.wing_sigma.assign(static_cast<size_t>(2 * n), 0.0);
    std::vector<std::pair<int64_t, bool>> chop;
    for (int64_t i = 0; i < n; i++) {
        const int64_t m = rows[static_cast<size_t>(i)];
        bool side[2];
        for (int j = 0; j < 2; j++) side[j] = remap[static_cast<size_t>(f.wing_seg[static_cast<size_t>(2 * m + j)])] >= 0;
        for (int j = 0; j < 2; j++) {
            const int src = side[j] ? j : 1 - j;
            s.wing_seg[static_cast<size_t>(2 * i + j)] =
                remap[static_cast<size_t>(f.wing_seg[static_cast<size_t>(2 * m + src)])];
            s.wing_rise.p[2 * i + j] = f.wing_rise.p[2 * m + src];
            s.wing_sigma[static_cast<size_t>(2 * i + j)] = side[j] ? f.wing_sigma[static_cast<size_t>(2 * m + j)] : 0.0;
        }
        if (!(side[0] && side[1])) chop.emplace_back(i, side[0]);
    }
    s.grounded_bases.clear();
    s.prepare();
    // `obs_rad = None if np.all(seg_rad == seg_rad[0])` over the MEDIUM's own
    // segments: a mixed-radius deck whose medium carries one radius takes the
    // b = a path, as Python's sub-geometry does.
    if (!s.b_obs.empty()) {
        bool same = true;
        for (double b : s.b_obs)
            if (!(b == s.b_obs[0])) same = false;
        if (same) s.b_obs.clear();
    }
    // `t2_chop`: the chopped rows sorted, which half survives, and each
    // one's knot on the SUB-geometry (`_knot_points(geom_side)`).
    std::sort(chop.begin(), chop.end());
    s.chop_rows.clear();
    s.chop_pts.clear();
    s.chop_keep_a.assign(chop.size(), false);
    for (size_t q = 0; q < chop.size(); q++) {
        s.chop_rows.push_back(chop[q].first);
        s.chop_keep_a.p[q] = chop[q].second;
        double kp[3];
        knot_point(s, chop[q].first, kp);
        s.chop_pts.insert(s.chop_pts.end(), kp, kp + 3);
    }
    // `_schedule.elem_rows(_WEIGHTED_CHUNK_ELEMS, n_path * n_basis)`: the
    // window size moves no bit.
    const int64_t budget = f.chunk_elems / 12;
    s.window_rows = std::max<int64_t>(1, budget / std::max<int64_t>(1, 2 * n));
    s.chunk_elems = f.chunk_elems;
    // The correction's tables over the sub-geometry (`_add_exact_kernel_
    // correction(Z_a, geom_a, chop=chop_a)`): every pair two above-ground
    // segments, each chopped row's knot endpoint left uncorrected.
    s.exact_plan.groups.clear();
    if (s.exact) {
        const std::string why = build_exact_plan(s, s.exact_plan);
        if (!why.empty()) throw std::runtime_error("buried above medium: " + why);
    }
    if (!below && s.compose) {
        const std::string why = s.prepare_compose(s.n_qp_sommerfeld);
        if (!why.empty()) throw std::runtime_error("buried above medium: " + why);
    }
    return mp;
}

namespace {

// The crossing tents: (basis, its below wing), the bases with a wing in
// each medium.
std::vector<std::pair<int64_t, int>> crossing_tents(const Front &f) {
    std::vector<std::pair<int64_t, int>> tents;
    for (int64_t m = 0; m < f.n_basis; m++) {
        const bool b0 = f.media_below[static_cast<size_t>(wire_of_seg(f, f.wing_seg[static_cast<size_t>(2 * m)]))] != 0;
        const bool b1 = f.media_below[static_cast<size_t>(wire_of_seg(f, f.wing_seg[static_cast<size_t>(2 * m + 1)]))] != 0;
        if (b0 != b1) tents.emplace_back(m, b0 ? 0 : 1);
    }
    return tents;
}

// Steps 4-6 of the fill: the cross blocks, the node charges, the loading.
void cross_and_load(const Front &f, std::vector<cd> &out, uintptr_t cancel_flag) {
    crossing_blocks(f, out, crossing_tents(f), cancel_flag);
    if (!f.load_rows.empty()) add_loading(f, out);
}

// The below medium's front, prepared, its grazing refusal raised.
MediumPart below_part(const Front &f, const BelowMedium &bm, BelowRemainder &rem) {
    MediumPart b = medium_part(f, true);
    prepare_paths(*b.front);
    // The crossing nodes the plan skips: the crossing tents' knots on
    // the FULL geometry (`_knot_points(geom)[tents]`).
    std::vector<double> skip;
    for (int64_t m = 0; m < f.n_basis; m++) {
        const bool a = f.media_below[static_cast<size_t>(wire_of_seg(f, f.wing_seg[static_cast<size_t>(2 * m)]))] != 0;
        const bool b2 = f.media_below[static_cast<size_t>(wire_of_seg(f, f.wing_seg[static_cast<size_t>(2 * m + 1)]))] != 0;
        if (a == b2) continue;
        double kp[3];
        knot_point(f, m, kp);
        skip.insert(skip.end(), kp, kp + 3);
    }
    bool clamped = false;
    const std::string why = grazing_refusal(*b.front, skip, bm.k_m, &clamped);
    if (!why.empty()) raise_value(why);
    prepare_below(*b.front, bm, rem);
    rem.clamp_grazing = clamped;
    return b;
}

bool ascending(const std::vector<int64_t> &rows) {
    for (size_t i = 1; i < rows.size(); i++)
        if (!(rows[i - 1] < rows[i])) return false;
    return true;
}

// Steps 1-3 (momwire#1541): `Z = 0; Z[a, a] += Z_a; Z[b, b] += Z_b` without
// holding the zero target beside the larger medium's block. The larger
// block is filled straight into the n x n buffer (its own leading
// dimension, in the buffer's first entries); the other is filled in its own
// context; then one pass from the LAST entry down writes every entry as the
// two scatters left it: 0.0, then `+ a` where the above block has it, then
// `+ b` where the below block has it, the same IEEE adds in the same order.
// A destination's source in the buffer is never past it (the medium's rows
// ascend, so its local (j, i) is at most the global (cj, ri) and its offset
// j np + i at most cj n + ri), so descending, no source is overwritten
// before it is read.
std::string fold_media(const Front &f, const BelowMedium &bm, std::vector<cd> &out, uintptr_t cancel_flag) {
    const int64_t n = f.n_basis;
    MediumPart a = medium_part(f, false);
    if (somm_below::source() == nullptr) return BELOW_TABLE_MISSING;
    BelowRemainder rem;
    MediumPart b = below_part(f, bm, rem);
    if (!ascending(a.rows) || !ascending(b.rows))
        throw std::logic_error("buried fill: a medium's rows do not ascend (momwire#1541)");
    const bool below_big = b.front->n_basis >= a.front->n_basis;
    MediumPart &big = below_big ? b : a;
    MediumPart &small = below_big ? a : b;
    std::vector<cd> buf(static_cast<size_t>(n * n));
    {
        SolveContext ctx;
        ctx.take_z(std::move(buf), n);
        fill_part(*big.front, ctx, cancel_flag, below_big ? &bm : nullptr, below_big ? &rem : nullptr);
        buf = ctx.give_z();
    }
    SolveContext sctx;
    const cd *zs = fill_part(*small.front, sctx, cancel_flag, below_big ? nullptr : &bm, below_big ? nullptr : &rem);
    const int64_t nbig = big.front->n_basis, nsmall = small.front->n_basis;
    std::vector<int64_t> pos_big(static_cast<size_t>(n), -1), pos_small(static_cast<size_t>(n), -1);
    for (int64_t i = 0; i < nbig; i++) pos_big[static_cast<size_t>(big.rows[static_cast<size_t>(i)])] = i;
    for (int64_t i = 0; i < nsmall; i++) pos_small[static_cast<size_t>(small.rows[static_cast<size_t>(i)])] = i;
    const std::vector<int64_t> &pos_a = below_big ? pos_small : pos_big;
    const std::vector<int64_t> &pos_b = below_big ? pos_big : pos_small;
    const cd *za = below_big ? zs : buf.data();
    const cd *zb = below_big ? buf.data() : zs;
    const int64_t na = below_big ? nsmall : nbig, nb = below_big ? nbig : nsmall;
    cd *z = buf.data();
    for (int64_t cj = n - 1; cj >= 0; cj--) {
        const int64_t ja = pos_a[static_cast<size_t>(cj)], jb = pos_b[static_cast<size_t>(cj)];
        for (int64_t ri = n - 1; ri >= 0; ri--) {
            const int64_t ia = pos_a[static_cast<size_t>(ri)], ib = pos_b[static_cast<size_t>(ri)];
            cd e(0.0, 0.0);
            if (ja >= 0 && ia >= 0) {
                const cd v = za[static_cast<size_t>(ja * na + ia)];
                e = cd(e.real() + v.real(), e.imag() + v.imag());
            }
            if (jb >= 0 && ib >= 0) {
                const cd v = zb[static_cast<size_t>(jb * nb + ib)];
                e = cd(e.real() + v.real(), e.imag() + v.imag());
            }
            z[static_cast<size_t>(cj * n + ri)] = e;
        }
    }
    out.swap(buf);
    return "";
}

}  // namespace

static std::string fill_buried_inner(const Front &f, std::vector<cd> &out, BuriedStages *stages,
                                     uintptr_t cancel_flag) {
    if (f.buried == Buried::none) throw std::invalid_argument("fill_buried: not a buried deck");
    const int64_t n = f.n_basis;
    const auto record = [&](const char *name) {
        if (stages == nullptr) return;
        stages->reached.push_back(name);
        stages->z.push_back(out);
    };
    const auto scatter = [&](const MediumPart &p, const cd *zp) {
        // `_ix_accumulate(Z, rows, rows, block)`: one IEEE add per entry.
        const int64_t np_ = p.front->n_basis;
        for (int64_t j = 0; j < np_; j++) {
            const int64_t cj = p.rows[static_cast<size_t>(j)];
            for (int64_t i = 0; i < np_; i++) {
                const int64_t ri = p.rows[static_cast<size_t>(i)];
                cd &e = out[static_cast<size_t>(cj * n + ri)];
                const cd v = zp[static_cast<size_t>(j * np_ + i)];
                e = cd(e.real() + v.real(), e.imag() + v.imag());
            }
        }
    };
    // The below table is B5's; until then a source must be installed (the
    // test bridge) or the fill stops before the below medium.
    if (somm_below::source() == nullptr && f.buried == Buried::below_plane) return BELOW_TABLE_MISSING;
    const BelowMedium bm = below_medium(f);
    if (f.buried == Buried::below_plane) {
        // `_assemble_Z_below_plane` on the whole geometry, then the loading.
        MediumPart b = medium_part(f, true);
        prepare_paths(*b.front);
        const std::string why = grazing_refusal(*b.front, {}, bm.k_m, nullptr);
        if (!why.empty()) raise_value(why);
        BelowRemainder rem;
        prepare_below(*b.front, bm, rem);
        SolveContext ctx;
        const cd *zb = fill_part(*b.front, ctx, cancel_flag, &bm, &rem);
        if (b.front->n_basis == n && ctx.n_basis() == n) {
            // Every basis is the below medium's, in order: its block IS the
            // matrix, so it is moved, not copied (momwire#1541).
            out = ctx.give_z();
            out.resize(static_cast<size_t>(n * n));
        } else {
            out.assign(zb, zb + static_cast<size_t>(n * n));
        }
        if (!f.load_rows.empty()) add_loading(f, out);
        record("final");
        return "";
    }
    if (stages == nullptr) {
        // momwire#1541: the media's blocks folded without a second whole
        // matrix (`fold_media`); the stages' gates keep the spelling below.
        const std::string why = fold_media(f, bm, out, cancel_flag);
        if (!why.empty()) return why;
        cross_and_load(f, out, cancel_flag);
        return "";
    }

    // 1-2. The above medium's block, scattered into the zero target.
    out.assign(static_cast<size_t>(n * n), cd(0.0, 0.0));
    {
        MediumPart a = medium_part(f, false);
        SolveContext ctx;
        scatter(a, fill_part(*a.front, ctx, cancel_flag, nullptr, nullptr));
    }
    record("above");
    if (somm_below::source() == nullptr) return BELOW_TABLE_MISSING;
    // 3. The below medium's block, folded (`d_rows -= i_rows; Z += d_rows`).
    {
        MediumPart b = medium_part(f, true);
        prepare_paths(*b.front);
        // The crossing nodes the plan skips: the crossing tents' knots on
        // the FULL geometry (`_knot_points(geom)[tents]`).
        std::vector<double> skip;
        for (int64_t m = 0; m < f.n_basis; m++) {
            const bool a = f.media_below[static_cast<size_t>(wire_of_seg(f, f.wing_seg[static_cast<size_t>(2 * m)]))] != 0;
            const bool b2 = f.media_below[static_cast<size_t>(wire_of_seg(f, f.wing_seg[static_cast<size_t>(2 * m + 1)]))] != 0;
            if (a == b2) continue;
            double kp[3];
            knot_point(f, m, kp);
            skip.insert(skip.end(), kp, kp + 3);
        }
        bool clamped = false;
        const std::string why = grazing_refusal(*b.front, skip, bm.k_m, &clamped);
        if (!why.empty()) raise_value(why);
        BelowRemainder rem;
        prepare_below(*b.front, bm, rem);
        rem.clamp_grazing = clamped;
        SolveContext ctx;
        scatter(b, fill_part(*b.front, ctx, cancel_flag, &bm, &rem));
    }
    record("below");
    // 4-5. The cross blocks and the node charges.
    crossing_blocks(f, out, crossing_tents(f), cancel_flag);
    record("cross");
    // 6. The loading, once, on the full geometry.
    if (!f.load_rows.empty()) add_loading(f, out);
    record("final");
    return "";
}

// `fill_buried_inner`, with the below table's `_refuse_if_capped` raised as
// the ValueError Python raises from the fill.
std::string fill_buried(const Front &f, std::vector<cd> &out, BuriedStages *stages,
                        uintptr_t cancel_flag) {
    // The requested momwire#1860 features on for this fill only, as
    // `_assemble_Z_from_prepared`'s scopes put them around Python's.
    const ni_eval::FeatureFill features_on;
    try {
        return fill_buried_inner(f, out, stages, cancel_flag);
    } catch (const somm_below::TailCapped &e) {
        throw FrontError(FrontErrorKind::value_error, e.what(), true);
    }
}

namespace {

// One medium front's block on its kept rows `runs` (`fill_part` restricted,
// `SolveContext::fill_rows`): rows outside them are not written.
const cd *fill_part_rows(const Front &s, SolveContext &ctx, uintptr_t cancel_flag, const BelowMedium *bm,
                         BelowRemainder *rem, const std::vector<std::pair<ptrdiff_t, ptrdiff_t>> &runs) {
    if (s.exact) throw std::logic_error("buried rows: the exact kernel's correction is the dense fill's alone");
    SolveInputs in = s.solve_inputs(cancel_flag);
    const ptrdiff_t nc = static_cast<ptrdiff_t>(s.chop_rows.size());
    if (nc) {
        in.chop_rows = view<const int64_t, 1>::contiguous(s.chop_rows.data(), {nc});
        in.chop_keep_a = view<const bool, 1>::contiguous(s.chop_keep_a.data(), {nc});
        in.chop_pts = view<const double, 2>::contiguous(s.chop_pts.data(), {nc, 3});
    }
    if (bm != nullptr) {
        in.k_complex = true;
        in.k_c = bm->k_m;
        in.unfused = true;
        in.c_a = bm->c_a;
        in.c_phi = bm->c_phi;
        in.comp.proj = [rem](const double *pts, const double *tans, ptrdiff_t m, cd *out) {
            rem->project(pts, tans, m, out);
        };
    }
    ctx.fill_rows(in, runs);
    return ctx.z();
}

// The sub-rows of medium part `p` whose full row `zrow` keeps (`_medium_
// restriction`'s `sub_rows`), and their runs.
std::vector<int64_t> kept_sub_rows(const MediumPart &p, const int64_t *zrow,
                                   std::vector<std::pair<ptrdiff_t, ptrdiff_t>> &runs) {
    std::vector<int64_t> sub;
    runs.clear();
    for (size_t i = 0; i < p.rows.size(); i++) {
        if (zrow[static_cast<size_t>(p.rows[i])] < 0) continue;
        const ptrdiff_t ii = static_cast<ptrdiff_t>(i);
        if (!runs.empty() && runs.back().second == ii)
            runs.back().second = ii + 1;
        else
            runs.emplace_back(ii, ii + 1);
        sub.push_back(static_cast<int64_t>(i));
    }
    return sub;
}

std::string fill_buried_rows_inner(const Front &f, BuriedRows &r, cd *out, const ni_eval::Features &outer,
                                   uintptr_t cancel_flag) {
    const int64_t n = f.n_basis;
    const int64_t *zrow = r.zrow;
    for (int64_t m = 0; m < n; m++)
        if (zrow[m] < -1 || zrow[m] >= r.m) throw std::invalid_argument("buried rows: a compact row out of range");
    if (somm_below::source() == nullptr) return BELOW_TABLE_MISSING;
    const BelowMedium bm = below_medium(f);
    std::vector<std::pair<ptrdiff_t, ptrdiff_t>> runs;
    r.cross = "none";
    if (f.buried == Buried::below_plane) {
        // `_assemble_Z_below_plane(restrict=)`: the block written straight
        // into its target rows, as the dense fill moves its block in.
        const ni_eval::FeatureFill features_on;
        MediumPart b = medium_part(f, true);
        if (b.front->n_basis != n) throw std::logic_error("buried rows: a wholly-below deck's medium is not the deck");
        prepare_paths(*b.front);
        const std::string why = grazing_refusal(*b.front, {}, bm.k_m, nullptr);
        if (!why.empty()) raise_value(why);
        BelowRemainder rem;
        prepare_below(*b.front, bm, rem);
        r.below_r1 = rem.r1;
        const std::vector<int64_t> sub = kept_sub_rows(b, zrow, runs);
        SolveContext ctx;
        const cd *zb = fill_part_rows(*b.front, ctx, cancel_flag, &bm, &rem, runs);
        for (int64_t i : sub) {
            cd *dst = out + static_cast<size_t>(zrow[b.rows[static_cast<size_t>(i)]]) * static_cast<size_t>(n);
            for (int64_t j = 0; j < n; j++)
                dst[b.rows[static_cast<size_t>(j)]] = zb[static_cast<size_t>(j * n + i)];
        }
    } else {
        // Steps 1-3 on the kept rows: `Z = 0; Z[a, a] += Z_a; Z[b, b] += Z_b`.
        const ni_eval::FeatureFill features_on;
        const auto scatter = [&](const MediumPart &p, const std::vector<int64_t> &sub, const cd *zp) {
            const int64_t np_ = p.front->n_basis;
            for (int64_t i : sub) {
                cd *dst = out + static_cast<size_t>(zrow[p.rows[static_cast<size_t>(i)]]) * static_cast<size_t>(n);
                for (int64_t j = 0; j < np_; j++) {
                    cd &e = dst[p.rows[static_cast<size_t>(j)]];
                    const cd v = zp[static_cast<size_t>(j * np_ + i)];
                    e = cd(e.real() + v.real(), e.imag() + v.imag());
                }
            }
        };
        {
            MediumPart a = medium_part(f, false);
            const std::vector<int64_t> sub = kept_sub_rows(a, zrow, runs);
            if (!sub.empty()) {
                SolveContext ctx;
                scatter(a, sub, fill_part_rows(*a.front, ctx, cancel_flag, nullptr, nullptr, runs));
            }
        }
        {
            // The grazing refusal and the grid's radius are the whole
            // medium's, as Python's restricted fill asks them.
            BelowRemainder rem;
            MediumPart b = below_part(f, bm, rem);
            r.below_r1 = rem.r1;
            const std::vector<int64_t> sub = kept_sub_rows(b, zrow, runs);
            if (!sub.empty()) {
                SolveContext ctx;
                scatter(b, sub, fill_part_rows(*b.front, ctx, cancel_flag, &bm, &rem, runs));
            }
        }
    }
    if (f.buried == Buried::crossing || f.buried == Buried::detached) {
        // Steps 4-5 on the kept rows.
        const std::vector<std::pair<int64_t, int>> tents = crossing_tents(f);
        std::vector<char> keep(static_cast<size_t>(n));
        for (int64_t m = 0; m < n; m++) keep[static_cast<size_t>(m)] = zrow[m] >= 0;
        bool served = false;
        r.cross = "off";
        if (r.cheb) {
            // `razor_crossing_cheb`'s scope: the features on outside the
            // fill, the column twin's L1 the fill's own.
            ni_eval::Features lever = outer;
            lever.factored_columns = r.factored_columns;
            const ni_eval::ActiveFeatures scope(lever);
            KeptRows kr;
            kr.keep = &keep;
            kr.zrow = zrow;
            kr.ds0 = n;
            kr.ds1 = 1;
            kr.replay = r.replay;
            bool small = false;
            served = crossing_blocks_cheb(f, f.k, out, tents, cancel_flag, &small, &kr);
            r.cross = served ? "table" : small ? "small" : "declined";
        }
        if (!served && !r.direct) return "cross-" + r.cross;
        if (!served) {
            // The shipped cross blocks, which form every row: the kept rows
            // put into a square scratch at their own places (every other row
            // zero), the blocks and charges folded in, the kept rows taken
            // back. Each kept entry takes the dense fill's operations in its
            // order; the others are never read.
            std::vector<cd> sq(static_cast<size_t>(n * n), cd(0.0, 0.0));
            for (int64_t m = 0; m < n; m++) {
                if (zrow[m] < 0) continue;
                const cd *src = out + static_cast<size_t>(zrow[m]) * static_cast<size_t>(n);
                for (int64_t c = 0; c < n; c++) sq[static_cast<size_t>(c * n + m)] = src[c];
            }
            ni_eval::Features lever = outer;
            lever.factored_columns = r.factored_columns;
            lever.height_sheet_recal = r.height_sheet_recal;
            lever.crossing_sheet_retune = r.crossing_sheet_retune;
            lever.crossing_table = false;
            lever.crossing_cheb = false;
            lever.crossing_anchors = false;
            {
                const ni_eval::ActiveFeatures scope(lever);
                crossing_blocks(f, sq.data(), tents, cancel_flag);
            }
            for (int64_t m = 0; m < n; m++) {
                if (zrow[m] < 0) continue;
                cd *dst = out + static_cast<size_t>(zrow[m]) * static_cast<size_t>(n);
                for (int64_t c = 0; c < n; c++) dst[c] = sq[static_cast<size_t>(c * n + m)];
            }
        }
    }
    // Step 6, `_load_in_place(restrict=)`: the stencil's kept entries, in its
    // order.
    if (r.loading)
        for (size_t i = 0; i < f.load_rows.size(); i++) {
            const int64_t zr = zrow[f.load_rows[i]];
            if (zr < 0) continue;
            cd &e = out[static_cast<size_t>(zr) * static_cast<size_t>(n) + static_cast<size_t>(f.load_cols[i])];
            e = cd(e.real() + f.load_vals[i].real(), e.imag() + f.load_vals[i].imag());
        }
    return "";
}

}  // namespace

std::string fill_buried_rows(const Front &f, BuriedRows &r, cd *out, uintptr_t cancel_flag) {
    if (f.buried == Buried::none) throw std::invalid_argument("fill_buried_rows: not a buried deck");
    if (r.zrow == nullptr) throw std::invalid_argument("fill_buried_rows: no rows");
    const ni_eval::Features outer = ni_eval::active_features();
    try {
        return fill_buried_rows_inner(f, r, out, outer, cancel_flag);
    } catch (const somm_below::TailCapped &e) {
        throw FrontError(FrontErrorKind::value_error, e.what(), true);
    }
}

bool crossing_terms_cheb(const Front &f, double k, cd *z, uintptr_t cancel_flag, bool *small,
                         const KeptRows *kept) {
    if (f.buried != Buried::crossing && f.buried != Buried::detached) return false;
    return crossing_blocks_cheb(f, k, z, crossing_tents(f), cancel_flag, small, kept);
}

}  // namespace razor
}  // namespace mw
