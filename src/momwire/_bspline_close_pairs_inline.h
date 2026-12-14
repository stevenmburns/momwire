// momwire#2296: bs2's close off-edge pairs, the C++ twin of
// `_bspline_close_pairs.py` (whose docstring carries the measurements and
// the reasons). The off-edge fill's product rule misses the ridge two
// segments put in its square when they run within d << L of each other;
// this re-integrates exactly those pairs on a graded rule and hands the Z
// addends of (graded - product) back as triplets.
//
// One code for both routes: Python's `close_pair_census` /
// `close_pair_triplets` bind these functions (`_accel_bspline.cpp`), and the
// standalone bs2 route (`_nec5_bspline_printout_core.cpp`) calls them after
// its direct fill, as `BSplineSolver._compute_Z_operator_filled` does.
#pragma once

#include "_razor_front_core.h"  // `razor::leggauss`: `_quadrature.leggauss`'s frozen table

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace mw {
namespace bspline {
namespace close_pairs {

// `_bspline_close_pairs`' constants, spelled the same.
constexpr double CLOSE_FACTOR = 0.75;
constexpr double COAXIAL_SIN = 2e-3;
constexpr double COAXIAL_REL = 3e-3;
constexpr double COAXIAL_A = 1e-5;
constexpr int64_t N_QP = 8;
constexpr double GROWTH = 2.0;

struct V3 {
    double x, y, z;
};
inline V3 v3(const double *p) { return V3{p[0], p[1], p[2]}; }
inline V3 operator-(V3 a, V3 b) { return V3{a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator+(V3 a, V3 b) { return V3{a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator*(double s, V3 a) { return V3{s * a.x, s * a.y, s * a.z}; }
inline double dot(V3 a, V3 b) { return (a.x * b.x + a.y * b.y) + a.z * b.z; }
inline double norm(V3 a) { return std::sqrt(dot(a, a)); }
inline V3 cross(V3 a, V3 b) { return V3{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline double clip01(double x) { return x < 0.0 ? 0.0 : (x > 1.0 ? 1.0 : x); }

// `_closest`: the closest points p0 + s (p1 - p0), q0 + t (q1 - q0).
struct Closest {
    double s, t, dist;
};
inline Closest closest(V3 p0, V3 p1, V3 q0, V3 q1) {
    const V3 d1 = p1 - p0, d2 = q1 - q0, r = p0 - q0;
    const double a = dot(d1, d1), e = dot(d2, d2), f = dot(d2, r);
    const double c = dot(d1, r), b = dot(d1, d2);
    const double den = a * e - b * b;
    double s = den > 1e-14 * a * e ? clip01((b * f - c * e) / den) : 0.0;
    double t = (b * s + f) / e;
    if (t < 0.0)
        s = clip01(-c / a);
    else if (t > 1.0)
        s = clip01((b - c) / a);
    t = clip01(t);
    const V3 gap = (p0 + s * d1) - (q0 + t * d2);
    return Closest{s, t, norm(gap)};
}

// `_coaxial`: near-coaxial pairs, left to the fill
inline bool coaxial(V3 li, V3 ri, V3 lj, V3 rj, double lmax, double amax) {
    const V3 ti = (1.0 / norm(ri - li)) * (ri - li);
    const V3 tj = (1.0 / norm(rj - lj)) * (rj - lj);
    if (norm(cross(ti, tj)) > COAXIAL_SIN) return false;
    const V3 w = 0.5 * (lj + rj) - li;
    return norm(w - dot(w, ti) * ti) <= COAXIAL_REL * lmax + COAXIAL_A * amax;
}

// `close_pair_census_numpy`: the close pairs (i, j), i < j, row-major.
// A near-coaxial pair is left out across a radius step, and where both its
// segments are `coax_owned` (the exact kernel's, when it runs).
// Candidates by sweep and prune over each segment's box grown by
// CLOSE_FACTOR times its own length (a close pair's two grown boxes always
// meet), then the exact test.
inline void census(const double *seg_l, const double *seg_r, const int64_t *edge_of, const double *a_row,
                   int64_t n, std::vector<int64_t> &I, std::vector<int64_t> &J,
                   const uint8_t *coax_owned = nullptr) {
    I.clear();
    J.clear();
    std::vector<double> lo(3 * n), hi(3 * n), L(n);
    for (int64_t i = 0; i < n; i++) {
        const V3 l = v3(seg_l + 3 * i), r = v3(seg_r + 3 * i);
        L[i] = norm(r - l);
        const double g = CLOSE_FACTOR * L[i];
        for (int ax = 0; ax < 3; ax++) {
            const double a = seg_l[3 * i + ax], b = seg_r[3 * i + ax];
            lo[3 * i + ax] = std::min(a, b) - g;
            hi[3 * i + ax] = std::max(a, b) + g;
        }
    }
    std::vector<int64_t> ord(n);
    for (int64_t i = 0; i < n; i++) ord[i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](int64_t a, int64_t b) { return lo[3 * a] < lo[3 * b]; });
    std::vector<std::pair<int64_t, int64_t>> out;
    for (int64_t a = 0; a < n; a++) {
        const int64_t i = ord[a];
        for (int64_t b = a + 1; b < n; b++) {
            const int64_t j = ord[b];
            if (lo[3 * j] > hi[3 * i]) break;
            if (lo[3 * j + 1] > hi[3 * i + 1] || lo[3 * i + 1] > hi[3 * j + 1]) continue;
            if (lo[3 * j + 2] > hi[3 * i + 2] || lo[3 * i + 2] > hi[3 * j + 2]) continue;
            if (edge_of[i] == edge_of[j]) continue;
            const int64_t p = std::min(i, j), q = std::max(i, j);
            const V3 lp = v3(seg_l + 3 * p), rp = v3(seg_r + 3 * p);
            const V3 lq = v3(seg_l + 3 * q), rq = v3(seg_r + 3 * q);
            const double lm = std::max(L[p], L[q]);
            const double dm = closest(lp, rp, lq, rq).dist;
            if (!(dm < CLOSE_FACTOR * lm)) continue;
            if (coax_owned != nullptr && coax_owned[p] && coax_owned[q] &&
                coaxial(lp, rp, lq, rq, lm, std::max(a_row[p], a_row[q])))
                continue;
            out.emplace_back(p, q);
        }
    }
    std::sort(out.begin(), out.end());
    I.reserve(out.size());
    J.reserve(out.size());
    for (const auto &pq : out) {
        I.push_back(pq.first);
        J.push_back(pq.second);
    }
}

// `_gl01`
inline void gl01(int64_t n, std::vector<double> &t, std::vector<double> &w) {
    std::vector<double> x, ww;
    if (!razor::leggauss(n, x, ww)) throw std::invalid_argument("close pairs: an untabled Gauss order");
    t.resize(x.size());
    w.resize(x.size());
    for (size_t i = 0; i < x.size(); i++) {
        t[i] = 0.5 * (x[i] + 1.0);
        w[i] = 0.5 * ww[i];
    }
}

// `_roots_in`: the real roots of A x^2 + B x + C strictly inside (lo, hi)
inline void roots_in(double A, double B, double C, double lo, double hi, std::vector<double> &out) {
    if (!(A > 0.0)) return;
    const double disc = B * B - 4.0 * A * C;
    if (!(disc > 0.0)) return;
    const double sq = std::sqrt(disc);
    const double x0 = (-B - sq) / (2.0 * A), x1 = (-B + sq) / (2.0 * A);
    if (lo < x0 && x0 < hi) out.push_back(x0);
    if (lo < x1 && x1 < hi) out.push_back(x1);
}

// `_kink_outer`
inline void kink_outer(V3 li, V3 ti, double Li, V3 lj, V3 rj, V3 tj, double c2, std::vector<double> &out) {
    for (V3 e : {lj, rj}) {
        const V3 w = li - e;
        roots_in(1.0, 2.0 * dot(w, ti), dot(w, w) - c2, 0.0, Li, out);
    }
    const V3 w = li - lj;
    const double cij = dot(ti, tj), wj = dot(w, tj);
    const double A = 1.0 - cij * cij;
    if (A > 1e-12) {
        const double B = 2.0 * (dot(w, ti) - wj * cij);
        roots_in(A, B, dot(w, w) - wj * wj - c2, 0.0, Li, out);
    }
}

// `_graded_breaks`; `plain` points only split a panel
inline void graded_breaks(double lo, double hi, const std::vector<double> &toward, double h0,
                          std::vector<double> &out, const std::vector<double> &plain = {}) {
    std::vector<double> pts{lo, hi};
    for (double x : toward)
        if (lo <= x && x <= hi) pts.push_back(x);
    std::sort(pts.begin(), pts.end());
    pts.erase(std::unique(pts.begin(), pts.end()), pts.end());
    auto in_tw = [&](double x) { return std::find(toward.begin(), toward.end(), x) != toward.end(); };
    out.clear();
    out.push_back(pts[0]);
    std::vector<double> steps;
    for (size_t k = 0; k + 1 < pts.size(); k++) {
        const double x0 = pts[k], x1 = pts[k + 1], span = x1 - x0;
        const bool g0 = in_tw(x0), g1 = in_tw(x1);
        if (!g0 && !g1) {
            out.push_back(x1);
            continue;
        }
        const double lim = (g0 && g1) ? 0.5 * span : span;
        steps.clear();
        double acc = h0, h = h0;
        while (acc < lim) {
            steps.push_back(acc);
            h *= GROWTH;
            acc += h;
        }
        if (g0 && g1) {
            for (double s : steps) out.push_back(x0 + s);
            out.push_back(x0 + 0.5 * span);
            for (size_t q = steps.size(); q-- > 0;) out.push_back(x1 - steps[q]);
        } else if (g0) {
            for (double s : steps) out.push_back(x0 + s);
        } else {
            for (size_t q = steps.size(); q-- > 0;) out.push_back(x1 - steps[q]);
        }
        out.push_back(x1);
    }
    if (!plain.empty()) {
        for (double x : plain)
            if (lo < x && x < hi) out.push_back(x);
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
    }
}

// `_panels`
inline void panels(const std::vector<double> &br, const std::vector<double> &t, const std::vector<double> &w,
                   std::vector<double> &x, std::vector<double> &wx) {
    x.clear();
    wx.clear();
    for (size_t p = 0; p + 1 < br.size(); p++) {
        const double a = br[p], h = br[p + 1] - br[p];
        for (size_t q = 0; q < t.size(); q++) {
            x.push_back(a + h * t[q]);
            wx.push_back(h * w[q]);
        }
    }
}

// `_ek_factor(R, a, k, b)`, NEC Eq 89's two-radius form, spelled as numpy's
inline std::complex<double> ek_factor(double R, double a, double k, double b) {
    const double r2 = R * R, r4 = r2 * r2, kr = k * R, kr2 = kr * kr;
    const double a2 = a * a, b2 = b * b, a4 = b2 * a2;
    const std::complex<double> c1(1.0, kr);
    const std::complex<double> c2(3.0 * c1.real() - kr2, 3.0 * c1.imag());
    const double t1 = 0.25 * a4 / r4, t2 = 0.5 * b2 / r2;
    std::complex<double> fac = t1 * c2;
    fac = fac - t2 * c1;
    fac = fac + 1.0;
    return fac;
}

// `_kernel`: exp(-jkR) / (4 pi R), times the floored EK factor under EK
inline std::complex<double> kernel(double R, double a, double b, double k, bool ek) {
    const double s = 1.0 / (4.0 * 3.141592653589793 * R);  // np.pi
    std::complex<double> g(std::cos(k * R) * s, -std::sin(k * R) * s);
    if (ek) g *= ek_factor(std::max(R, b), a, k, b);
    return g;
}

// `_kernel` at a complex k (a lossy lower medium): the reduced kernel only,
// numpy's exp(-1j * k * R) / (4 pi R).
inline std::complex<double> kernel(double R, double a, double b, std::complex<double> k, bool ek) {
    (void)a;
    (void)b;
    (void)ek;
    return std::exp(std::complex<double>(0.0, -1.0) * k * R) / (4.0 * 3.141592653589793 * R);
}

// `_graded_pair` minus `_product_pair`, (d+1)^2 row-major into `out`; K is
// double (free space, above ground) or std::complex<double> (below).
template <class K>
inline void pair_delta(V3 li, V3 ri, V3 lj, V3 rj, double a, double b, K k, bool ek, int d,
                       const std::vector<double> &tg,
                       const std::vector<double> &wg, const std::vector<double> &tp, const std::vector<double> &wp,
                       std::complex<double> *out) {
    const int nd = d + 1;
    const double Li = norm(ri - li), Lj = norm(rj - lj);
    const V3 ti = (1.0 / Li) * (ri - li), tj = (1.0 / Lj) * (rj - lj);
    const Closest c = closest(li, ri, lj, rj);
    std::vector<double> toward{c.s * Li};
    for (V3 q : {lj, rj}) toward.push_back(std::min(std::max(dot(q - li, ti), 0.0), Li));
    // under EK with the larger tube the source's, the floored factor kinks
    // at R = b, |gap|^2 = c2: those points split panels so the rule sees it
    const double c2 = ek ? b * b - a * a : 0.0;
    const bool kink = c2 > 0.0;
    std::vector<double> br, u, wu, v, wv, plain;
    if (kink) kink_outer(li, ti, Li, lj, rj, tj, c2, plain);
    graded_breaks(0.0, Li, toward, std::hypot(c.dist, a), br, plain);
    panels(br, tg, wg, u, wu);
    std::vector<std::complex<double>> G(nd * nd, 0.0), gv(nd);
    std::vector<double> one(1);
    for (size_t ku = 0; ku < u.size(); ku++) {
        const V3 r = li + u[ku] * ti;
        const V3 rl = r - lj;
        const double p_ = dot(rl, tj);
        const double v0 = std::min(std::max(p_, 0.0), Lj);
        const double h0 = std::hypot(norm((r - lj) - v0 * tj), a);
        one[0] = v0;
        plain.clear();
        if (kink) roots_in(1.0, -2.0 * p_, dot(rl, rl) - c2, 0.0, Lj, plain);
        graded_breaks(0.0, Lj, one, h0, br, plain);
        panels(br, tg, wg, v, wv);
        std::fill(gv.begin(), gv.end(), 0.0);
        for (size_t kv = 0; kv < v.size(); kv++) {
            const V3 gap = (r - lj) - v[kv] * tj;
            const double R = std::sqrt(dot(gap, gap) + a * a);
            const std::complex<double> g = kernel(R, a, b, k, ek);
            double vq = wv[kv];
            for (int q = 0; q < nd; q++) {
                gv[q] += vq * g;
                vq *= v[kv];
            }
        }
        double up = wu[ku];
        for (int p = 0; p < nd; p++) {
            for (int q = 0; q < nd; q++) G[p * nd + q] += up * gv[q];
            up *= u[ku];
        }
    }
    // the fill's own product rule on this pair
    const size_t n = tp.size();
    std::vector<std::complex<double>> P(nd * nd, 0.0);
    for (size_t a_ = 0; a_ < n; a_++) {
        const double ua = tp[a_] * Li;
        const V3 pa = li + ua * ti;
        std::fill(gv.begin(), gv.end(), 0.0);
        for (size_t b_ = 0; b_ < n; b_++) {
            const double vb = tp[b_] * Lj;
            const V3 gap = pa - (lj + vb * tj);
            const double R = std::sqrt(dot(gap, gap) + a * a);
            const std::complex<double> g = kernel(R, a, b, k, ek);
            double vq = wp[b_] * Lj;
            for (int q = 0; q < nd; q++) {
                gv[q] += vq * g;
                vq *= vb;
            }
        }
        double up = wp[a_] * Li;
        for (int p = 0; p < nd; p++) {
            for (int q = 0; q < nd; q++) P[p * nd + q] += up * gv[q];
            up *= ua;
        }
    }
    for (int pq = 0; pq < nd * nd; pq++) out[pq] = G[pq] - P[pq];
}

// `close_pair_triplets_numpy`: the Z addends over every census pair in both
// orders, in its order. `supp_seg` (n_basis, d+1), `polys` (n_basis, d+1,
// d+1), segments and tangents (n_segs, 3), all row-major.
inline void triplets(const double *seg_l, const double *seg_r, const double *tangents, const double *a_row,
                     int64_t n_segs, const std::vector<int64_t> &I, const std::vector<int64_t> &J,
                     const int64_t *supp_seg, const double *polys, int64_t n_basis, int d, double k,
                     int64_t n_qp_pair, bool ek, double omega, double eps, double mu, std::vector<int64_t> &rows,
                     std::vector<int64_t> &cols, std::vector<std::complex<double>> &vals) {
    rows.clear();
    cols.clear();
    vals.clear();
    const int nd = d + 1;
    const size_t nI = I.size();
    // `_ordered`
    std::vector<int64_t> oi(I), oj(J);
    std::vector<char> same(nI);
    for (size_t p = 0; p < nI; p++) {
        same[p] = a_row[I[p]] == a_row[J[p]];
        if (!same[p]) {
            oi.push_back(J[p]);
            oj.push_back(I[p]);
        }
    }
    std::vector<double> tg, wg, tp, wp;
    gl01(N_QP, tg, wg);
    gl01(n_qp_pair, tp, wp);
    const int64_t n_ord = static_cast<int64_t>(oi.size());
    std::vector<std::complex<double>> dJ(static_cast<size_t>(n_ord) * nd * nd);
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t p = 0; p < n_ord; p++) {
        const int64_t i = oi[p], j = oj[p];
        pair_delta(v3(seg_l + 3 * i), v3(seg_r + 3 * i), v3(seg_l + 3 * j), v3(seg_r + 3 * j), a_row[i], a_row[j],
                   k, ek, d, tg, wg, tp, wp, dJ.data() + static_cast<size_t>(p) * nd * nd);
    }
    // the transposed reverses of the equal-radius pairs
    std::vector<int64_t> pi(oi), pj(oj);
    std::vector<int64_t> src(n_ord);
    std::vector<char> tr(n_ord, 0);
    for (int64_t p = 0; p < n_ord; p++) src[p] = p;
    for (size_t p = 0; p < nI; p++)
        if (same[p]) {
            pi.push_back(J[p]);
            pj.push_back(I[p]);
            src.push_back(static_cast<int64_t>(p));
            tr.push_back(1);
        }
    // `_seg_entries`: per segment, its live (basis, wing) entries in basis order
    std::vector<int64_t> starts(n_segs + 1, 0), entries;
    {
        std::vector<std::vector<int64_t>> per(n_segs);
        for (int64_t e = 0; e < n_basis * nd; e++) {
            const int64_t s = supp_seg[e];
            if (s < 0 || s >= n_segs) continue;
            bool live = false;
            for (int q = 0; q < nd; q++) live = live || polys[e * nd + q] != 0.0;
            if (live) per[s].push_back(e);
        }
        for (int64_t s = 0; s < n_segs; s++) {
            starts[s + 1] = starts[s] + static_cast<int64_t>(per[s].size());
            entries.insert(entries.end(), per[s].begin(), per[s].end());
        }
    }
    const std::complex<double> cA(0.0, omega * mu);
    const std::complex<double> cP = 1.0 / std::complex<double>(0.0, omega * eps);
    std::vector<std::complex<double>> D(nd * nd), Dpb(nd), DPb(nd);
    for (size_t n = 0; n < pi.size(); n++) {
        const int64_t i = pi[n], j = pj[n];
        const double td = dot(v3(tangents + 3 * i), v3(tangents + 3 * j));
        const std::complex<double> *S = dJ.data() + static_cast<size_t>(src[n]) * nd * nd;
        for (int p = 0; p < nd; p++)
            for (int q = 0; q < nd; q++) D[p * nd + q] = tr[n] ? S[q * nd + p] : S[p * nd + q];
        for (int64_t ea = starts[i]; ea < starts[i + 1]; ea++) {
            const int64_t e = entries[ea];
            const double *pa = polys + e * nd;
            for (int64_t fb = starts[j]; fb < starts[j + 1]; fb++) {
                const int64_t f = entries[fb];
                const double *pb = polys + f * nd;
                std::complex<double> sA = 0.0, sP = 0.0;
                for (int p = 0; p < nd; p++) {
                    std::complex<double> row = 0.0;
                    for (int q = 0; q < nd; q++) row += D[p * nd + q] * pb[q];
                    sA += pa[p] * row;
                }
                for (int p = 1; p < nd; p++) {
                    std::complex<double> row = 0.0;
                    for (int q = 1; q < nd; q++) row += D[(p - 1) * nd + (q - 1)] * (pb[q] * q);
                    sP += (pa[p] * p) * row;
                }
                rows.push_back(e / nd);
                cols.push_back(f / nd);
                vals.push_back(cA * (td * sA) + (d >= 1 ? cP * sP : std::complex<double>(0.0)));
            }
        }
    }
}

// `_seg_entries`: per segment, its live (basis, wing) entries in basis order
inline void seg_entries(const int64_t *supp_seg, const double *polys, int64_t n_basis, int nd, int64_t n_segs,
                        std::vector<int64_t> &starts, std::vector<int64_t> &entries) {
    starts.assign(static_cast<size_t>(n_segs) + 1, 0);
    entries.clear();
    std::vector<std::vector<int64_t>> per(static_cast<size_t>(n_segs));
    for (int64_t e = 0; e < n_basis * nd; e++) {
        const int64_t s = supp_seg[e];
        if (s < 0 || s >= n_segs) continue;
        bool live = false;
        for (int q = 0; q < nd; q++) live = live || polys[e * nd + q] != 0.0;
        if (live) per[static_cast<size_t>(s)].push_back(e);
    }
    for (int64_t s = 0; s < n_segs; s++) {
        starts[s + 1] = starts[s] + static_cast<int64_t>(per[s].size());
        entries.insert(entries.end(), per[s].begin(), per[s].end());
    }
}

// `close_pair_census_image_numpy`: the close IMAGE pairs (i, j), i <= j,
// segment i against the mirror of segment j through z = gz, row-major.
// Touching pairs (a wire ending on the plane meets its image there) are kept
// (momwire#2367) unless `touching` is false (`TOUCHING_IMAGES`, studies only);
// near-coaxial ones are left out unless `coaxial_too`, and so are the pairs
// inside one `skip` id >= 0 (an edge whose own image block the fill computes
// in closed form).
inline void census_image(const double *seg_l, const double *seg_r, const double *a_row, int64_t n, double gz,
                         const int64_t *skip, std::vector<int64_t> &I, std::vector<int64_t> &J,
                         bool coaxial_too = false, bool touching = true) {
    I.clear();
    J.clear();
    std::vector<double> ml(3 * n), mr(3 * n), L(n), lo(3 * n), hi(3 * n), mlo(3 * n), mhi(3 * n);
    for (int64_t i = 0; i < n; i++) {
        for (int ax = 0; ax < 3; ax++) {
            ml[3 * i + ax] = seg_l[3 * i + ax];
            mr[3 * i + ax] = seg_r[3 * i + ax];
        }
        ml[3 * i + 2] = 2 * gz - seg_l[3 * i + 2];
        mr[3 * i + 2] = 2 * gz - seg_r[3 * i + 2];
        L[i] = norm(v3(seg_r + 3 * i) - v3(seg_l + 3 * i));
        const double g = CLOSE_FACTOR * L[i];
        for (int ax = 0; ax < 3; ax++) {
            lo[3 * i + ax] = std::min(seg_l[3 * i + ax], seg_r[3 * i + ax]) - g;
            hi[3 * i + ax] = std::max(seg_l[3 * i + ax], seg_r[3 * i + ax]) + g;
            mlo[3 * i + ax] = std::min(ml[3 * i + ax], mr[3 * i + ax]) - g;
            mhi[3 * i + ax] = std::max(ml[3 * i + ax], mr[3 * i + ax]) + g;
        }
    }
    std::vector<int64_t> ord(n);
    for (int64_t j = 0; j < n; j++) ord[j] = j;
    std::stable_sort(ord.begin(), ord.end(), [&](int64_t a, int64_t b) { return mlo[3 * a] < mlo[3 * b]; });
    std::vector<double> key(n);
    for (int64_t b = 0; b < n; b++) key[b] = mlo[3 * ord[b]];
    std::vector<std::pair<int64_t, int64_t>> out;
    for (int64_t i = 0; i < n; i++) {
        const int64_t end = std::upper_bound(key.begin(), key.end(), hi[3 * i]) - key.begin();
        for (int64_t b = 0; b < end; b++) {
            const int64_t j = ord[b];
            if (j < i) continue;
            if (mhi[3 * j] < lo[3 * i]) continue;
            if (mlo[3 * j + 1] > hi[3 * i + 1] || lo[3 * i + 1] > mhi[3 * j + 1]) continue;
            if (mlo[3 * j + 2] > hi[3 * i + 2] || lo[3 * i + 2] > mhi[3 * j + 2]) continue;
            if (skip[i] >= 0 && skip[i] == skip[j]) continue;
            const V3 li = v3(seg_l + 3 * i), ri = v3(seg_r + 3 * i);
            const V3 lj = v3(ml.data() + 3 * j), rj = v3(mr.data() + 3 * j);
            const double lm = std::max(L[i], L[j]);
            const double dm = closest(li, ri, lj, rj).dist;
            if (!(dm < CLOSE_FACTOR * lm)) continue;
            if (!touching && !(dm > 1e-9 * lm)) continue;
            if (!coaxial_too && coaxial(li, ri, lj, rj, lm, std::max(a_row[i], a_row[j]))) continue;
            out.emplace_back(i, j);
        }
    }
    std::sort(out.begin(), out.end());
    for (const auto &pq : out) {
        I.push_back(pq.first);
        J.push_back(pq.second);
    }
}

// `close_pair_terms_numpy`: the unweighted A and charge sums per triplet over
// the census pairs (I <= J) in both orders, sources at src_l / src_r (the
// mirrored endpoints for an image term), in its order.
template <class K>
inline void terms(const double *seg_l, const double *seg_r, const double *src_l, const double *src_r,
                  const double *a_row, int64_t n_segs, const std::vector<int64_t> &I, const std::vector<int64_t> &J,
                  const int64_t *supp_seg, const double *polys, int64_t n_basis, int d, K k, int64_t n_qp_pair,
                  const std::vector<std::pair<double, int64_t>> &ladder, bool ek, std::vector<int64_t> &pi, std::vector<int64_t> &pj, std::vector<int64_t> &rows,
                  std::vector<int64_t> &cols, std::vector<int64_t> &pidx, std::vector<std::complex<double>> &sA,
                  std::vector<std::complex<double>> &sP) {
    pi.clear();
    pj.clear();
    rows.clear();
    cols.clear();
    pidx.clear();
    sA.clear();
    sP.clear();
    const int nd = d + 1;
    const size_t nI = I.size();
    std::vector<int64_t> oi(I), oj(J);
    std::vector<char> tr(nI, 0);
    for (size_t p = 0; p < nI; p++) {
        if (I[p] == J[p]) continue;
        if (a_row[I[p]] == a_row[J[p]]) {
            tr[p] = 1;
        } else {
            oi.push_back(J[p]);
            oj.push_back(I[p]);
        }
    }
    std::vector<double> tg, wg;
    gl01(N_QP, tg, wg);
    // the fill's own order per pair: the ladder's tier by centre distance
    // over the longer segment (`_pair_ratio`), else the base
    std::vector<std::vector<double>> tps(ladder.size() + 1), wps(ladder.size() + 1);
    gl01(n_qp_pair, tps[0], wps[0]);
    for (size_t t = 0; t < ladder.size(); t++) gl01(ladder[t].second, tps[t + 1], wps[t + 1]);
    const int64_t n_ord = static_cast<int64_t>(oi.size());
    std::vector<std::complex<double>> dJ(static_cast<size_t>(n_ord) * nd * nd);
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t p = 0; p < n_ord; p++) {
        const int64_t i = oi[p], j = oj[p];
        const V3 li = v3(seg_l + 3 * i), ri = v3(seg_r + 3 * i), lj = v3(src_l + 3 * j), rj = v3(src_r + 3 * j);
        const V3 gap = 0.5 * (li + ri) - 0.5 * (lj + rj);
        const double ratio = norm(gap) / std::max(norm(ri - li), norm(rj - lj));
        size_t tier = 0;
        for (size_t t = 0; t < ladder.size(); t++)
            if (ratio >= ladder[t].first) tier = t + 1;
        pair_delta(li, ri, lj, rj, a_row[i], a_row[j], k, ek, d, tg, wg, tps[tier], wps[tier],
                   dJ.data() + static_cast<size_t>(p) * nd * nd);
    }
    pi = oi;
    pj = oj;
    std::vector<int64_t> src(n_ord);
    std::vector<char> flip(n_ord, 0);
    for (int64_t p = 0; p < n_ord; p++) src[p] = p;
    for (size_t p = 0; p < nI; p++)
        if (tr[p]) {
            pi.push_back(J[p]);
            pj.push_back(I[p]);
            src.push_back(static_cast<int64_t>(p));
            flip.push_back(1);
        }
    std::vector<int64_t> starts, entries;
    seg_entries(supp_seg, polys, n_basis, nd, n_segs, starts, entries);
    std::vector<std::complex<double>> D(nd * nd);
    for (size_t n = 0; n < pi.size(); n++) {
        const int64_t i = pi[n], j = pj[n];
        const std::complex<double> *S = dJ.data() + static_cast<size_t>(src[n]) * nd * nd;
        for (int p = 0; p < nd; p++)
            for (int q = 0; q < nd; q++) D[p * nd + q] = flip[n] ? S[q * nd + p] : S[p * nd + q];
        for (int64_t ea = starts[i]; ea < starts[i + 1]; ea++) {
            const int64_t e = entries[ea];
            const double *pa = polys + e * nd;
            for (int64_t fb = starts[j]; fb < starts[j + 1]; fb++) {
                const int64_t f = entries[fb];
                const double *pb = polys + f * nd;
                std::complex<double> a_ = 0.0, p_ = 0.0;
                for (int p = 0; p < nd; p++) {
                    std::complex<double> row = 0.0;
                    for (int q = 0; q < nd; q++) row += D[p * nd + q] * pb[q];
                    a_ += pa[p] * row;
                }
                for (int p = 1; p < nd; p++) {
                    std::complex<double> row = 0.0;
                    for (int q = 1; q < nd; q++) row += D[(p - 1) * nd + (q - 1)] * (pb[q] * q);
                    p_ += (pa[p] * p) * row;
                }
                rows.push_back(e / nd);
                cols.push_back(f / nd);
                pidx.push_back(static_cast<int64_t>(n));
                sA.push_back(a_);
                sP.push_back(p_);
            }
        }
    }
}

// The weights of a term per ordered pair: w_A = coef (t_i . t_j), the
// source tangent mirrored (z flipped) for an image; w_Phi = coef.
inline void weights(const double *tangents, const std::vector<int64_t> &pi, const std::vector<int64_t> &pj,
                    bool mirror, std::complex<double> coef, std::vector<std::complex<double>> &w_A,
                    std::vector<std::complex<double>> &w_P) {
    w_A.resize(pi.size());
    w_P.assign(pi.size(), coef);
    for (size_t n = 0; n < pi.size(); n++) {
        V3 tj = v3(tangents + 3 * pj[n]);
        if (mirror) tj.z = -tj.z;
        w_A[n] = coef * dot(v3(tangents + 3 * pi[n]), tj);
    }
}

// `combine`: scale (j w mu w_A sA + w_Phi sP / (j w eps)) per triplet.
inline void combine(const std::vector<int64_t> &pidx, const std::vector<std::complex<double>> &sA,
                    const std::vector<std::complex<double>> &sP, const std::vector<std::complex<double>> &w_A,
                    const std::vector<std::complex<double>> &w_P, double omega, std::complex<double> eps, double mu,
                    double scale, std::vector<std::complex<double>> &vals) {
    const std::complex<double> cA(0.0, omega * mu);
    const std::complex<double> cP = 1.0 / (std::complex<double>(0.0, omega) * eps);
    vals.resize(pidx.size());
    for (size_t t = 0; t < pidx.size(); t++) {
        const int64_t n = pidx[t];
        vals[t] = scale * (cA * (w_A[n] * sA[t]) + cP * (w_P[n] * sP[t]));
    }
}

// `scatter` onto a row-major (n, n) Z, triplet by triplet.
inline void scatter(std::complex<double> *Z, int64_t n, const std::vector<int64_t> &rows,
                    const std::vector<int64_t> &cols, const std::vector<std::complex<double>> &vals) {
    for (size_t t = 0; t < rows.size(); t++) Z[rows[t] * n + cols[t]] += vals[t];
}

}  // namespace close_pairs
}  // namespace bspline
}  // namespace mw
