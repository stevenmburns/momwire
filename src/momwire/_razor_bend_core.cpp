// See `_razor_bend_core.h`. Each step names the Python it replays
// (`_bend_exact_kernel.py`); the arithmetic is that Python's, operation for
// operation: numpy's elementwise complex product is its fused form
// (`cmul_f`, as `_razor_exact_core.cpp` spells it), and numpy's complex
// quotient multiplies by the reciprocal of the denominator's norm form
// (`np_cquot`), which a real divisor does not reduce to a plain division.
//
// Its own TU so that no existing kernel's codegen can move with it
// (momwire#1187); the pair moments' shared headers are included verbatim, as
// `_exact_kernel_point_core.cpp` includes them.
#include "_razor_bend_core.h"

#include "_exact_kernel_point_core.h"
#include "_razor_core.h"
#include "_razor_exact_core.h"
#include "_razor_front_core.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "_fma_inline.h"
#include "_mw_core.h"
#include "_plan_cache.h"  // `_exact_kernel_cross_inline.h`'s line plans (unused here)
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(_MSC_VER)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#endif

#define MW_EK_NO_PYTHON 1
#define MW_EK_RELEASE_GIL

namespace mw {
namespace razor {
namespace bend_detail {
#include "_exact_kernel_ring_inline.h"
#include "_exact_kernel_table_inline.h"
#include "_exact_kernel_point_inline.h"
#include "_exact_kernel_cross_inline.h"
#include "_bend_exact_kernel_inline.h"
}  // namespace bend_detail

namespace {

// `_bend_exact_kernel`'s region, in source radii, and its observer window.
constexpr double REGION_RHO = 1.0;
constexpr double REGION_GAP = 4.0;
constexpr double REGION_TAPER = 2.0;
constexpr double REGION_GAP_MAX = 16.0;
constexpr int NQ = 2;
constexpr int64_t WINDOW = 64;

std::atomic<long long> g_corrections{0}, g_pairs{0}, g_evaluated{0};

inline cd cmul_f(cd a, cd b) {
    return cd(mw_fma::exact(a.real(), b.real(), -(a.imag() * b.imag())),
              mw_fma::exact(a.real(), b.imag(), a.imag() * b.real()));
}

// numpy's complex quotient (`CDOUBLE_divide`): Smith's ratio, then the
// numerator times the reciprocal of the scaled denominator.
inline cd np_cquot(cd a, cd b) {
    const double br = b.real(), bi = b.imag();
    if (std::fabs(br) >= std::fabs(bi)) {
        const double rat = bi / br;
        const double scl = 1.0 / (br + bi * rat);
        return cd((a.real() + a.imag() * rat) * scl, (a.imag() - a.real() * rat) * scl);
    }
    const double rat = br / bi;
    const double scl = 1.0 / (bi + br * rat);
    return cd((a.real() * rat + a.imag()) * scl, (a.imag() * rat - a.real()) * scl);
}

inline double dot3(const double *a, const double *b) {
    return (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2];
}

inline double smoothstep(double x) {
    x = x < 0.0 ? 0.0 : (x > 1.0 ? 1.0 : x);
    return x * x * (3.0 - 2.0 * x);
}

// `region_weight`, term for term (numpy's `** 2.0` is a square).
inline double region_weight(double rho, double gap, double a) {
    const double g = std::max(gap, REGION_GAP * a);
    const double r = (REGION_GAP * a) / g;
    static_assert(REGION_TAPER == 2.0, "the taper is spelled as a square below");
    const double r_b = (REGION_RHO * a) * (r * r);
    const double w = smoothstep((2.0 * r_b - rho) / r_b);
    return gap < REGION_GAP_MAX * a ? w : 0.0;
}

template <class T, int N>
view<T, N> c_view(T *p, std::initializer_list<ptrdiff_t> shape) {
    return view<T, N>::contiguous(p, shape);
}

// The observers in cubic cells, a cell's observers ascending.
struct ObsGrid {
    double lo[3] = {0, 0, 0}, cell = 1.0;
    int64_t dim[3] = {1, 1, 1};
    std::unordered_map<int64_t, std::vector<int64_t>> cells;

    int64_t key(int64_t i, int64_t j, int64_t k) const { return (i * dim[1] + j) * dim[2] + k; }

    void build(const double *pts, int64_t n, double cell_size) {
        double hi[3];
        for (int d = 0; d < 3; ++d) lo[d] = hi[d] = n > 0 ? pts[d] : 0.0;
        for (int64_t i = 0; i < n; ++i)
            for (int d = 0; d < 3; ++d) {
                lo[d] = std::min(lo[d], pts[3 * i + d]);
                hi[d] = std::max(hi[d], pts[3 * i + d]);
            }
        cell = cell_size > 0.0 ? cell_size : 1.0;
        for (int d = 0; d < 3; ++d) dim[d] = std::max<int64_t>(1, static_cast<int64_t>(std::floor((hi[d] - lo[d]) / cell)) + 1);
        for (int64_t i = 0; i < n; ++i) {
            int64_t c[3];
            for (int d = 0; d < 3; ++d)
                c[d] = std::min<int64_t>(dim[d] - 1, std::max<int64_t>(0, static_cast<int64_t>(std::floor((pts[3 * i + d] - lo[d]) / cell))));
            cells[key(c[0], c[1], c[2])].push_back(i);
        }
    }

    // Every observer within `reach` of p, in no particular order (the caller
    // buckets each hit by observer). The box is clamped to the grid; where it
    // still spans more cells than are occupied (a long source over a fine
    // grid), the occupied cells are walked instead, so a query costs at most
    // one pass over them.
    void near(const double *pts, const double *p, double reach, std::vector<int64_t> &out) const {
        out.clear();
        int64_t a[3], b[3];
        double span = 1.0;
        for (int d = 0; d < 3; ++d) {
            a[d] = std::max<int64_t>(0, static_cast<int64_t>(std::floor((p[d] - reach - lo[d]) / cell)));
            b[d] = std::min<int64_t>(dim[d] - 1, static_cast<int64_t>(std::floor((p[d] + reach - lo[d]) / cell)));
            if (a[d] > b[d]) return;
            span *= static_cast<double>(b[d] - a[d] + 1);
        }
        const double r2 = reach * reach;
        auto test = [&](const std::vector<int64_t> &in_cell) {
            for (int64_t o : in_cell) {
                const double *q = pts + 3 * o;
                const double dx = q[0] - p[0], dy = q[1] - p[1], dz = q[2] - p[2];
                if (dx * dx + dy * dy + dz * dz <= r2) out.push_back(o);
            }
        };
        if (span > static_cast<double>(cells.size())) {
            for (const auto &kv : cells) test(kv.second);
            return;
        }
        for (int64_t i = a[0]; i <= b[0]; ++i)
            for (int64_t j = a[1]; j <= b[1]; ++j)
                for (int64_t k = a[2]; k <= b[2]; ++k) {
                    const auto it = cells.find(key(i, j, k));
                    if (it != cells.end()) test(it->second);
                }
    }
};

}  // namespace

void build_bend_plan(const Front &f, BendPlan &p) {
    p = BendPlan{};
    const int64_t n_seg = f.n_seg, n_basis = f.n_basis;
    const size_t ns = static_cast<size_t>(n_seg);
    // `_medium_seg_radius`: each segment its wire's radius (`a_col`).
    const std::vector<double> &seg_a = f.a_col;
    std::vector<double> seg_r(3 * ns);
    for (size_t s = 0; s < ns; s++)
        for (int c = 0; c < 3; c++) seg_r[3 * s + c] = f.seg_p0[3 * s + c] + f.seg_h[s] * f.seg_t[3 * s + c];
    // `_owner_labels`: the one-radius group, and the line (every radius the
    // largest) where the radii differ.
    const std::vector<int64_t> labels = coaxial_labels(f.seg_p0, seg_r, f.seg_t, seg_a);
    bool one_radius = true;
    double amax = ns ? seg_a[0] : 0.0;
    for (double v : seg_a) {
        one_radius = one_radius && v == seg_a[0];
        amax = std::max(amax, v);
    }
    const std::vector<int64_t> line =
        one_radius ? labels : coaxial_labels(f.seg_p0, seg_r, f.seg_t, std::vector<double>(ns, amax));

    // `select_pairs` over the centroid observers (`_observers` with
    // on_cent: observer o is segment o). Any observer with weight lies within
    // r_j = h_j/2 + (REGION_GAP_MAX + 2 REGION_RHO) a_j of source j's
    // midpoint (gap < REGION_GAP_MAX a_j, rho < 2 REGION_RHO a_j), so a search
    // at each source's own radius finds every pair the exact test keeps; the
    // kept set does not depend on the search.
    const double *obs = f.cent.data();
    std::vector<double> mid(3 * ns), reach(ns);
    for (size_t s = 0; s < ns; s++) {
        const double half = 0.5 * f.seg_h[s];
        for (int c = 0; c < 3; c++) mid[3 * s + c] = f.seg_p0[3 * s + c] + half * f.seg_t[3 * s + c];
        reach[s] = (half + (REGION_GAP_MAX + 2.0 * REGION_RHO) * seg_a[s]) * (1.0 + 1e-9);
    }
    // Cells of the median reach: a long source scans more cells, never more
    // than its own sphere's worth.
    double cell = 1.0;
    if (ns) {
        std::vector<double> rs = reach;
        std::nth_element(rs.begin(), rs.begin() + static_cast<ptrdiff_t>(ns / 2), rs.end());
        cell = rs[ns / 2];
    }
    ObsGrid grid;
    grid.build(obs, n_seg, cell);
    struct Hit {
        int64_t o;
        double z, rho, w;
    };
    std::vector<std::vector<Hit>> by_src(ns);
#pragma omp parallel
    {
        std::vector<int64_t> cand;
#pragma omp for schedule(dynamic, 16)
        for (int64_t j = 0; j < n_seg; ++j) {
            grid.near(obs, &mid[3 * j], reach[j], cand);
            const double *p0 = &f.seg_p0[3 * j], *t = &f.seg_t[3 * j];
            const double hj = f.seg_h[j], aj = seg_a[j];
            std::vector<Hit> &out = by_src[j];
            for (int64_t o : cand) {
                if (labels[o] == labels[j] || line[o] == line[j]) continue;
                double d[3];
                for (int c = 0; c < 3; c++) d[c] = obs[3 * o + c] - p0[c];
                const double z = dot3(d, t);
                const double gap = std::max(0.0, std::max(-z, z - hj));
                if (!(gap < REGION_GAP_MAX * aj)) continue;
                double perp[3];
                for (int c = 0; c < 3; c++) perp[c] = d[c] - z * t[c];
                const double rho = std::sqrt(dot3(perp, perp));
                const double w = region_weight(rho, gap, aj);
                if (w > 0.0) out.push_back(Hit{o, z, rho, w});
            }
        }
    }
    // (observer, source) order (`np.lexsort((pj, po))`): sources ascending
    // into per-observer buckets.
    std::vector<int64_t> cnt(ns + 1, 0);
    for (size_t j = 0; j < ns; j++)
        for (const Hit &h : by_src[j]) cnt[static_cast<size_t>(h.o) + 1]++;
    for (size_t o = 0; o < ns; o++) cnt[o + 1] += cnt[o];
    const int64_t P = cnt[ns];
    p.n_pairs = P;
    p.po.resize(P);
    p.pj.resize(P);
    p.c.resize(P);
    p.h.resize(P);
    p.a1.resize(P);
    p.a2.resize(P);
    p.w.resize(P);
    {
        std::vector<int64_t> at(cnt.begin(), cnt.end() - 1);
        for (size_t j = 0; j < ns; j++)
            for (const Hit &hh : by_src[j]) {
                const int64_t e = at[static_cast<size_t>(hh.o)]++;
                p.po[e] = hh.o;
                p.pj[e] = static_cast<int64_t>(j);
                p.c[e] = -hh.z;
                p.h[e] = f.seg_h[j];
                // NEC-2 Theory Manual p. 30's surface point: the OBSERVER's
                // radius under the source's ring
                p.a1[e] = std::hypot(hh.rho, seg_a[static_cast<size_t>(hh.o)]);
                p.a2[e] = seg_a[j];
                p.w[e] = hh.w;
            }
    }
    if (P == 0) return;

    // Rows by observer (`_observers`' entries, `_csr` over r_o): per wing
    // w = 0 then 1, bases ascending; T2's sign -1 / +1, 0 for a grounded
    // row's plane end and for a chopped row's ghost wing (a medium front's
    // knot end, sigma 0: the knot observer keeps the fill's kernel).
    std::vector<char> grounded(static_cast<size_t>(n_basis), 0);
    for (int64_t b : f.grounded_bases) grounded[static_cast<size_t>(b)] = 1;
    std::vector<char> chopped(static_cast<size_t>(n_basis), 0);
    for (int64_t b : f.chop_rows) chopped[static_cast<size_t>(b)] = 1;
    struct Row {
        int64_t m;
        double W, s;
        const double *tan;
    };
    std::vector<int64_t> row_ptr(ns + 1, 0), wing_ptr(ns + 1, 0);
    for (int w = 0; w < 2; w++)
        for (int64_t b = 0; b < n_basis; b++) row_ptr[static_cast<size_t>(f.wing_seg[2 * b + w]) + 1]++;
    for (size_t o = 0; o < ns; o++) row_ptr[o + 1] += row_ptr[o];
    std::vector<Row> rows(static_cast<size_t>(row_ptr[ns]));
    {
        std::vector<int64_t> at(row_ptr.begin(), row_ptr.end() - 1);
        for (int w = 0; w < 2; w++)
            for (int64_t b = 0; b < n_basis; b++) {
                const bool ghost = chopped[static_cast<size_t>(b)] && f.wing_sigma[2 * b + w] == 0.0;
                const double s =
                    ((w == 0 && grounded[static_cast<size_t>(b)]) || ghost) ? 0.0 : (w == 0 ? -1.0 : 1.0);
                rows[static_cast<size_t>(at[static_cast<size_t>(f.wing_seg[2 * b + w])]++)] =
                    Row{b, f.wts[2 * b + w], s, &f.tans[6 * b + 3 * w]};
            }
    }
    // Wings by segment: the live wings (sigma != 0), w = 0 then 1, bases
    // ascending.
    struct Wing {
        int64_t b;
        double sig;
        bool rise;
    };
    for (int w = 0; w < 2; w++)
        for (int64_t b = 0; b < n_basis; b++)
            if (f.wing_sigma[2 * b + w] != 0.0) wing_ptr[static_cast<size_t>(f.wing_seg[2 * b + w]) + 1]++;
    for (size_t s = 0; s < ns; s++) wing_ptr[s + 1] += wing_ptr[s];
    std::vector<Wing> wings(static_cast<size_t>(wing_ptr[ns]));
    {
        std::vector<int64_t> at(wing_ptr.begin(), wing_ptr.end() - 1);
        for (int w = 0; w < 2; w++)
            for (int64_t b = 0; b < n_basis; b++) {
                const double sig = f.wing_sigma[2 * b + w];
                if (sig == 0.0) continue;
                wings[static_cast<size_t>(at[static_cast<size_t>(f.wing_seg[2 * b + w])]++)] =
                    Wing{b, sig, f.wing_rise.p[2 * b + w]};
            }
    }
    // Every (pair, row, wing) in that order, the zero terms dropped.
    {
        size_t bound = 0;
        for (int64_t e = 0; e < P; e++)
            bound += static_cast<size_t>((row_ptr[p.po[e] + 1] - row_ptr[p.po[e]]) *
                                         (wing_ptr[p.pj[e] + 1] - wing_ptr[p.pj[e]]));
        for (std::vector<int64_t> *v : {&p.t_p, &p.t_m, &p.t_n}) v->reserve(bound);
        p.t_A.reserve(bound);
        p.t_P.reserve(bound);
        p.t_rise.reserve(bound);
    }
    for (int64_t e = 0; e < P; e++) {
        const int64_t o = p.po[e], j = p.pj[e];
        const double *tj = &f.seg_t[3 * j];
        const double hj = f.seg_h[j];
        for (int64_t r = row_ptr[o]; r < row_ptr[o + 1]; r++) {
            const Row &rw = rows[static_cast<size_t>(r)];
            const double ta = rw.W * dot3(rw.tan, tj);
            for (int64_t q = wing_ptr[j]; q < wing_ptr[j + 1]; q++) {
                const Wing &wg = wings[static_cast<size_t>(q)];
                const double A = ta * wg.sig;
                const double Q = (wg.sig * (wg.rise ? 1.0 : -1.0)) / hj;
                const double Pt = rw.s * Q;
                if (A == 0.0 && Pt == 0.0) continue;
                p.t_p.push_back(e);
                p.t_m.push_back(rw.m);
                p.t_n.push_back(wg.b);
                p.t_A.push_back(A);
                p.t_P.push_back(Pt);
                p.t_rise.push_back(wg.rise ? 1 : 0);
            }
        }
    }
    // `np.unique(t_m * n_basis + t_n, return_inverse=True)` and `np.bincount`'s
    // order: the terms stably sorted by (m, n) (counting passes by n, then
    // by m), so each Z entry's terms stay in term order.
    {
        const size_t T = p.t_p.size(), nb = static_cast<size_t>(n_basis);
        std::vector<int64_t> by_n(T), cnt_b(nb + 1);
        auto pass = [&](const std::vector<int64_t> &col, const std::vector<int64_t> &in,
                        std::vector<int64_t> &out) {
            std::fill(cnt_b.begin(), cnt_b.end(), 0);
            for (int64_t t : in) cnt_b[static_cast<size_t>(col[static_cast<size_t>(t)]) + 1]++;
            for (size_t b = 0; b < nb; b++) cnt_b[b + 1] += cnt_b[b];
            for (int64_t t : in) out[static_cast<size_t>(cnt_b[static_cast<size_t>(col[static_cast<size_t>(t)])]++)] = t;
        };
        std::vector<int64_t> ident(T);
        std::iota(ident.begin(), ident.end(), int64_t(0));
        pass(p.t_n, ident, by_n);
        p.z_ord.resize(T);
        pass(p.t_m, by_n, p.z_ord);
        p.z_ptr.push_back(0);
        for (size_t i = 0; i < T; i++) {
            const int64_t t = p.z_ord[i];
            const int64_t key = p.t_m[static_cast<size_t>(t)] * n_basis + p.t_n[static_cast<size_t>(t)];
            if (i > 0 && key == p.z_hit.back()) continue;
            if (i > 0) p.z_ptr.push_back(static_cast<int64_t>(i));
            p.z_hit.push_back(key);
        }
        p.z_ptr.push_back(static_cast<int64_t>(T));
        if (T == 0) p.z_ptr.assign(1, 0);
    }
    // `_dedup`: quanta 1e-11 of the largest length and radius, rounded half
    // to even (`np.round`), the first pair met per key. Which pair stands for
    // a key decides the values; their order does not.
    {
        double hmax = p.h[0], amx = std::max(p.a1[0], p.a2[0]);
        for (int64_t e = 0; e < P; e++) {
            hmax = std::max(hmax, p.h[e]);
            amx = std::max(amx, std::max(p.a1[e], p.a2[e]));
        }
        const double q = 1e-11 * hmax, qa = 1e-11 * amx;
        std::vector<int64_t> qk(static_cast<size_t>(4 * P));
        for (int64_t e = 0; e < P; e++) {
            int64_t *k4 = &qk[static_cast<size_t>(4 * e)];
            k4[0] = static_cast<int64_t>(std::nearbyint(p.c[e] / q));
            k4[1] = static_cast<int64_t>(std::nearbyint(p.h[e] / q));
            k4[2] = static_cast<int64_t>(std::nearbyint(p.a1[e] / qa));
            k4[3] = static_cast<int64_t>(std::nearbyint(p.a2[e] / qa));
        }
        // open addressing over the keys' first pairs (linear probing)
        size_t cap = 16;
        while (cap < 2 * static_cast<size_t>(P)) cap <<= 1;
        std::vector<int64_t> slot(cap, -1);
        p.u_inv.resize(static_cast<size_t>(P));
        for (int64_t e = 0; e < P; e++) {
            const int64_t *k4 = &qk[static_cast<size_t>(4 * e)];
            uint64_t x = 1469598103934665603ULL;
            for (int i = 0; i < 4; i++) x = (x ^ static_cast<uint64_t>(k4[i])) * 1099511628211ULL;
            size_t at = static_cast<size_t>(x ^ (x >> 29)) & (cap - 1);
            while (true) {
                const int64_t u = slot[at];
                if (u < 0) {
                    slot[at] = static_cast<int64_t>(p.u_first.size());
                    p.u_inv[static_cast<size_t>(e)] = slot[at];
                    p.u_first.push_back(e);
                    break;
                }
                const int64_t *o4 = &qk[static_cast<size_t>(4 * p.u_first[static_cast<size_t>(u)])];
                if (o4[0] == k4[0] && o4[1] == k4[1] && o4[2] == k4[2] && o4[3] == k4[3]) {
                    p.u_inv[static_cast<size_t>(e)] = u;
                    break;
                }
                at = (at + 1) & (cap - 1);
            }
        }
    }
    // Base-moment windows: WINDOW consecutive observers, each window's
    // sources the union of its pairs'.
    for (int64_t o0 = 0; o0 < n_seg; o0 += WINDOW) {
        const int64_t e0 = cnt[static_cast<size_t>(o0)];
        const int64_t e1 = cnt[static_cast<size_t>(std::min(n_seg, o0 + WINDOW))];
        if (e1 <= e0) continue;
        BendWindow wd;
        wd.e0 = e0;
        wd.e1 = e1;
        for (int64_t e = e0; e < e1; e++) {
            wd.obs_u.push_back(p.po[e]);
            wd.src_u.push_back(p.pj[e]);
        }
        for (std::vector<int64_t> *u : {&wd.obs_u, &wd.src_u}) {
            std::sort(u->begin(), u->end());
            u->erase(std::unique(u->begin(), u->end()), u->end());
        }
        for (int64_t e = e0; e < e1; e++) {
            wd.o_inv.push_back(std::lower_bound(wd.obs_u.begin(), wd.obs_u.end(), p.po[e]) - wd.obs_u.begin());
            wd.s_inv.push_back(std::lower_bound(wd.src_u.begin(), wd.src_u.end(), p.pj[e]) - wd.src_u.begin());
        }
        p.windows.push_back(std::move(wd));
    }
}

namespace {

constexpr size_t PLAN_ENTRIES = 4;  // `_PLAN_ENTRIES`
std::mutex g_plans_mu;
std::list<std::pair<std::string, std::shared_ptr<const BendPlan>>> g_plans;  // newest first

template <class T>
void key_add(std::string &key, const T *v, size_t n) {
    const uint64_t len = n;
    key.append(reinterpret_cast<const char *>(&len), sizeof len);
    key.append(reinterpret_cast<const char *>(v), n * sizeof(T));
}

}  // namespace

std::shared_ptr<const BendPlan> bend_plan_for(const Front &f) {
    std::string key;
    key_add(key, f.seg_p0.data(), f.seg_p0.size());
    key_add(key, f.seg_t.data(), f.seg_t.size());
    key_add(key, f.seg_h.data(), f.seg_h.size());
    key_add(key, f.a_col.data(), f.a_col.size());
    key_add(key, f.cent.data(), f.cent.size());
    key_add(key, f.wing_seg.data(), f.wing_seg.size());
    key_add(key, f.wing_sigma.data(), f.wing_sigma.size());
    key_add(key, f.wing_rise.data(), f.wing_rise.n);
    key_add(key, f.grounded_bases.data(), f.grounded_bases.size());
    key_add(key, f.tans.data(), f.tans.size());
    key_add(key, f.wts.data(), f.wts.size());
    key_add(key, f.chop_rows.data(), f.chop_rows.size());
    {
        std::lock_guard<std::mutex> lock(g_plans_mu);
        for (auto it = g_plans.begin(); it != g_plans.end(); ++it)
            if (it->first == key) {
                g_plans.splice(g_plans.begin(), g_plans, it);
                return g_plans.front().second;
            }
    }
    auto plan = std::make_shared<BendPlan>();
    build_bend_plan(f, *plan);
    std::lock_guard<std::mutex> lock(g_plans_mu);
    g_plans.emplace_front(std::move(key), plan);
    while (g_plans.size() > PLAN_ENTRIES) g_plans.pop_back();
    return plan;
}

void add_bend_correction(const Front &f, const BendPlan &p, cd *Z, uintptr_t cancel_flag,
                         const ExactMedium *medium) {
    const int64_t P = p.n_pairs;
    if (P == 0) return;
    // The front's medium, or the below fill's (`medium="below"`: Re(k_m),
    // c_A = jw mu, c_Phi = jw eps_m).
    const double k = medium ? medium->k : f.k;
    const cd c_A = medium ? medium->c_A : cd(0.0, f.c_a_imag);
    const cd c_Phi = medium ? medium->c_Phi : cd(0.0, f.c_phi_imag);
    // `exact_moments`: one evaluation per key, then each pair its key's.
    const int64_t U = static_cast<int64_t>(p.u_first.size());
    std::vector<double> uc(U), uh(U), ua1(U), ua2(U);
    for (int64_t u = 0; u < U; u++) {
        const int64_t e = p.u_first[static_cast<size_t>(u)];
        uc[u] = p.c[e];
        uh[u] = p.h[e];
        ua1[u] = p.a1[e];
        ua2[u] = p.a2[e];
    }
    const mw::ek::PointRules pr = point_rules();
    bend_detail::Rules R;
    R.xg = pr.xg;
    R.wg = pr.wg;
    R.xs = pr.xs;
    R.ws = pr.ws;
    R.wls = pr.wls;
    std::vector<cd> vals(static_cast<size_t>(NQ * U));
    bend_detail::bend_pair_moments(uc.data(), uh.data(), ua1.data(), ua2.data(), U, k, NQ, R, vals.data(), 0);
    // `base_moments`, window by window: the fill's own `_seg_moments` with
    // its kernel spec (`_EK(None, src_lab[o], src_lab[src_u], obs_rad[o])`
    // on the extended kernel, obs_rad only where the radii differ), then
    // dM = exact - base.
    bool one_radius = true;
    for (double v : f.a_col) one_radius = one_radius && v == f.a_col[0];
    std::vector<cd> dM0(static_cast<size_t>(P)), dM1(static_cast<size_t>(P));
    for (const BendWindow &wd : p.windows) {
        const volatile int32_t *flag = reinterpret_cast<const volatile int32_t *>(cancel_flag);
        if (flag && *flag) throw AbortedError{};
        const int64_t no = static_cast<int64_t>(wd.obs_u.size()), nsrc = static_cast<int64_t>(wd.src_u.size());
        std::vector<double> o_pt(3 * no), s_p0(3 * nsrc), s_t(3 * nsrc), s_h(nsrc), s_a(nsrc), b_o;
        std::vector<int64_t> gi_v, gj_v;
        for (int64_t i = 0; i < no; i++)
            for (int c = 0; c < 3; c++) o_pt[3 * i + c] = f.cent[3 * wd.obs_u[i] + c];
        for (int64_t i = 0; i < nsrc; i++) {
            const int64_t s = wd.src_u[i];
            for (int c = 0; c < 3; c++) {
                s_p0[3 * i + c] = f.seg_p0[3 * s + c];
                s_t[3 * i + c] = f.seg_t[3 * s + c];
            }
            s_h[i] = f.seg_h[s];
            s_a[i] = f.a_col[s];
        }
        view<const int64_t, 1> gi, gj;
        view<const double, 1> aek, bo;
        if (f.extended_kernel) {
            for (int64_t o : wd.obs_u) gi_v.push_back(f.group[static_cast<size_t>(o)]);
            for (int64_t s : wd.src_u) gj_v.push_back(f.group[static_cast<size_t>(s)]);
            gi = c_view<const int64_t, 1>(gi_v.data(), {no});
            gj = c_view<const int64_t, 1>(gj_v.data(), {nsrc});
            aek = c_view<const double, 1>(s_a.data(), {nsrc});
            if (!one_radius) {
                for (int64_t o : wd.obs_u) b_o.push_back(f.a_col[static_cast<size_t>(o)]);
                bo = c_view<const double, 1>(b_o.data(), {no});
            }
        }
        std::vector<cd> m0(static_cast<size_t>(no * nsrc)), m1(static_cast<size_t>(no * nsrc));
        seg_moments(c_view<const double, 2>(o_pt.data(), {no, 3}), c_view<const double, 2>(s_p0.data(), {nsrc, 3}),
                    c_view<const double, 2>(s_t.data(), {nsrc, 3}), c_view<const double, 1>(s_h.data(), {nsrc}),
                    c_view<const double, 1>(s_a.data(), {nsrc}),
                    c_view<const double, 1>(f.xg.data(), {static_cast<ptrdiff_t>(f.xg.size())}),
                    c_view<const double, 1>(f.wg.data(), {static_cast<ptrdiff_t>(f.wg.size())}), k, true, gi, gj,
                    aek, cancel_flag, bo, c_view<cd, 2>(m0.data(), {no, nsrc}), c_view<cd, 2>(m1.data(), {no, nsrc}));
        for (int64_t e = wd.e0; e < wd.e1; e++) {
            const size_t i = static_cast<size_t>(wd.o_inv[e - wd.e0] * nsrc + wd.s_inv[e - wd.e0]);
            const int64_t u = p.u_inv[static_cast<size_t>(e)];
            const cd x0 = vals[static_cast<size_t>(u)], x1 = vals[static_cast<size_t>(U + u)];
            dM0[e] = cd(x0.real() - m0[i].real(), x0.imag() - m0[i].imag());
            dM1[e] = cd(x1.real() - m1[i].real(), x1.imag() - m1[i].imag());
        }
    }
    // `assemble`: each term's value, summed per Z entry in term order from
    // zero (`np.bincount`, real and imaginary parts apart), then added.
    const size_t H = p.z_hit.size();
    const int64_t n = f.n_basis;
    for (size_t z = 0; z < H; z++) {
        double acc_r = 0.0, acc_i = 0.0;
        for (int64_t k2 = p.z_ptr[z]; k2 < p.z_ptr[z + 1]; k2++) {
            const size_t i = static_cast<size_t>(p.z_ord[static_cast<size_t>(k2)]);
            const int64_t e = p.t_p[i];
            const cd wp(p.w[e], 0.0);
            const cd d0 = cmul_f(wp, dM0[e]);
            const cd d1 = np_cquot(cmul_f(wp, dM1[e]), cd(p.h[e], 0.0));
            const cd mom = p.t_rise[i] ? d1 : cd(d0.real() - d1.real(), d0.imag() - d1.imag());
            const cd a = cmul_f(cmul_f(c_A, cd(p.t_A[i], 0.0)), mom);
            const cd b = cmul_f(np_cquot(cd(p.t_P[i], 0.0), c_Phi), d0);
            acc_r += a.real() - b.real();
            acc_i += a.imag() - b.imag();
        }
        const int64_t m = p.z_hit[z] / n, col = p.z_hit[z] % n;
        cd &dst = Z[col * n + m];
        // `acc + 1j * acc_i`: 1j * x is (0 * x - 0, x)
        const double re = acc_r + mw_fma::exact(0.0, acc_i, -(1.0 * 0.0));
        const double im = 0.0 + acc_i;
        dst = cd(dst.real() + re, dst.imag() + im);
    }
    g_corrections++;
    g_pairs += P;
    g_evaluated += U;
}

BendCounts bend_counts() {
    BendCounts c;
    c.corrections = g_corrections.load();
    c.pairs = g_pairs.load();
    c.evaluated = g_evaluated.load();
    return c;
}

}  // namespace razor
}  // namespace mw
