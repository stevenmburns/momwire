// See `_bend_bs2_core.h`. The geometry passes and the assembly are the
// extension's `_accel_bend_bs2.cpp` loops, moved here unchanged so that the
// binding and the executables run one text; the plan and the moments are the
// port of `_bend_exact_kernel_bs2.py`'s numpy, each step named after the
// function it follows. The exact ring kernel's moments are the point TU's
// inline text (`point_moments`, `point_moments2`), included here as the
// Python-free point core includes it, so they are the bits of
// `_accel_bend_exact_kernel.cpp`, the extension's `bend_exact_kernel_moments`.
// Its own TU so that no existing kernel's codegen can move with it
// (momwire#1187).
#include "_bend_bs2_core.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <list>
#include <map>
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
#include "_plan_cache.h"  // the line plans' store (`_exact_kernel_line_plan_inline.h`)
#include "_bspline_close_pairs_inline.h"  // `_ek_factor` and the reduced kernel, numpy's spelling
#include "_exact_kernel_point_core.h"     // PointRules
#include "_razor_exact_core.h"            // coaxial_labels, point_rules
#include "_razor_front_core.h"            // leggauss
#ifdef _OPENMP
#include <omp.h>
#endif

#define MW_EK_NO_PYTHON 1
#define MW_EK_RELEASE_GIL

namespace mw {
namespace bend_bs2 {
namespace ekd {
#include "_exact_kernel_ring_inline.h"
#include "_exact_kernel_table_inline.h"
#include "_exact_kernel_point_inline.h"
#include "_exact_kernel_cross_inline.h"
}  // namespace ekd

namespace {

const int64_t BLOCK = 256;

// the point TU's rule: the OpenMP default, capped by a positive request
int resolve_threads(int n_threads) {
    int nt = 1;
#ifdef _OPENMP
    nt = omp_get_max_threads();
    if (n_threads > 0) nt = std::min(nt, n_threads);
#else
    (void)n_threads;
#endif
    return nt;
}

inline double smoothstep(double x) {
    x = x < 0.0 ? 0.0 : (x > 1.0 ? 1.0 : x);
    return x * x * (3.0 - 2.0 * x);
}

// razor2p's region weight, the numpy `region_weight`'s formula term for term
// (the pair search's spelling: `std::pow`, as the binding has always run it).
inline double region_weight(double rho, double gap, double a, double r_rho, double r_gap, double r_taper,
                            double r_gap_max) {
    if (!(gap < r_gap_max * a)) return 0.0;
    const double g = std::max(gap, r_gap * a);
    const double r_b = r_rho * a * std::pow(r_gap * a / g, r_taper);
    return smoothstep((2.0 * r_b - rho) / r_b);
}

// Candidate search over centres each with its own radius: one sparse grid
// per octave of radius (`_bend_exact_kernel._octaves`), cells the octave's
// largest radius, so a query visits 27 cells per octave and a long segment
// widens no other centre's search (momwire#2508).
struct CellKey {
    int64_t i, j, k;
    bool operator==(const CellKey &o) const { return i == o.i && j == o.j && k == o.k; }
};
struct CellHash {
    size_t operator()(const CellKey &c) const {
        uint64_t h = (uint64_t)c.i * 0x9E3779B97F4A7C15ULL;
        h = (h ^ (uint64_t)c.j) * 0xC2B2AE3D27D4EB4FULL;
        h = (h ^ (uint64_t)c.k) * 0x165667B19E3779F9ULL;
        return (size_t)(h ^ (h >> 29));
    }
};
struct Level {
    double cell;
    std::unordered_map<CellKey, std::vector<int64_t>, CellHash> cells;
};
struct Search {
    const double *ctr = nullptr, *rad = nullptr;
    std::vector<Level> levels;
};

Search make_search(const double *ctr, const double *rad, int64_t n) {
    Search s;
    s.ctr = ctr;
    s.rad = rad;
    if (n == 0) return s;
    double rmin = rad[0];
    for (int64_t i = 1; i < n; ++i) rmin = std::min(rmin, rad[i]);
    if (!(rmin > 0.0)) rmin = 1.0;
    std::map<int64_t, std::vector<int64_t>> by;
    for (int64_t i = 0; i < n; ++i) {
        const double x = rad[i] > rmin ? std::floor(std::log2(rad[i] / rmin)) : 0.0;
        by[(int64_t)x].push_back(i);
    }
    for (auto &kv : by) {
        Level lv;
        double cell = 0.0;
        for (int64_t i : kv.second) cell = std::max(cell, rad[i]);
        lv.cell = cell > 0.0 ? cell : 1.0;
        for (int64_t i : kv.second) {
            const double *c = ctr + 3 * i;
            CellKey key{(int64_t)std::floor(c[0] / lv.cell), (int64_t)std::floor(c[1] / lv.cell),
                        (int64_t)std::floor(c[2] / lv.cell)};
            lv.cells[key].push_back(i);
        }
        s.levels.push_back(std::move(lv));
    }
    return s;
}

// The centres within their own radius of p, ascending.
void near(const Search &s, const double *p, std::vector<int64_t> &out) {
    out.clear();
    for (const Level &lv : s.levels) {
        // the cell range padded past the octave's radius, for its rounding
        const double r = lv.cell * (1.0 + 1e-6);
        int64_t lo[3], hi[3];
        for (int d = 0; d < 3; ++d) {
            lo[d] = (int64_t)std::floor((p[d] - r) / lv.cell);
            hi[d] = (int64_t)std::floor((p[d] + r) / lv.cell);
        }
        for (int64_t i = lo[0]; i <= hi[0]; ++i)
            for (int64_t j = lo[1]; j <= hi[1]; ++j)
                for (int64_t k = lo[2]; k <= hi[2]; ++k) {
                    auto it = lv.cells.find(CellKey{i, j, k});
                    if (it == lv.cells.end()) continue;
                    for (int64_t c : it->second) {
                        const double *m = s.ctr + 3 * c;
                        const double dx = p[0] - m[0], dy = p[1] - m[1], dz = p[2] - m[2];
                        if (dx * dx + dy * dy + dz * dz <= s.rad[c] * s.rad[c]) out.push_back(c);
                    }
                }
    }
    std::sort(out.begin(), out.end());
}

}  // namespace

Selected select_pairs(const double *X, const int64_t *O, int64_t P, const double *L, const double *T,
                      const double *H, const double *A, const int64_t *LB, const int64_t *LN, int64_t N,
                      const double *reach, double r_rho, double r_gap, double r_taper, double r_gap_max,
                      int n_threads) {
    std::vector<double> mid(3 * N);
    for (int64_t s = 0; s < N; ++s)
        for (int d = 0; d < 3; ++d) mid[3 * s + d] = L[3 * s + d] + 0.5 * H[s] * T[3 * s + d];
    const int64_t n_blocks = (P + BLOCK - 1) / BLOCK;
    std::vector<Selected> blocks((size_t)n_blocks);
    // each source's own reach (`_bend_exact_kernel.search_reach`)
    const Search g = make_search(mid.data(), reach, N);
    const int nt = resolve_threads(n_threads);
#pragma omp parallel num_threads(nt)
    {
        std::vector<int64_t> cand;
#pragma omp for schedule(dynamic, 1)
        for (int64_t bk = 0; bk < n_blocks; ++bk) {
            Selected &ob = blocks[(size_t)bk];
            const int64_t n1 = std::min(P, (bk + 1) * BLOCK);
            for (int64_t n = bk * BLOCK; n < n1; ++n) {
                const double *p = X + 3 * n;
                near(g, p, cand);
                const int64_t so = O[n];
                for (int64_t j : cand) {
                    if (LB[so] == LB[j] || LN[so] == LN[j]) continue;
                    const double *l = L + 3 * j, *t = T + 3 * j;
                    const double dx = p[0] - l[0], dy = p[1] - l[1], dz = p[2] - l[2];
                    const double z = dx * t[0] + dy * t[1] + dz * t[2];
                    const double gap = std::max(0.0, std::max(-z, z - H[j]));
                    if (!(gap < r_gap_max * A[j])) continue;
                    const double px = dx - z * t[0], py_ = dy - z * t[1], pz = dz - z * t[2];
                    const double rho = std::sqrt(px * px + py_ * py_ + pz * pz);
                    const double w = region_weight(rho, gap, A[j], r_rho, r_gap, r_taper, r_gap_max);
                    if (!(w > 0.0)) continue;
                    ob.po.push_back(n);
                    ob.pj.push_back(j);
                    ob.z.push_back(z);
                    ob.rho.push_back(rho);
                    ob.w.push_back(w);
                }
            }
        }
    }
    Selected out;
    for (const Selected &ob : blocks) {
        out.po.insert(out.po.end(), ob.po.begin(), ob.po.end());
        out.pj.insert(out.pj.end(), ob.pj.begin(), ob.pj.end());
        out.z.insert(out.z.end(), ob.z.begin(), ob.z.end());
        out.rho.insert(out.rho.end(), ob.rho.begin(), ob.rho.end());
        out.w.insert(out.w.end(), ob.w.begin(), ob.w.end());
    }
    return out;
}

// `_bend_exact_kernel_bs2.inside_weight`'s numpy reference, step for step:
// the runs near each node from their spans (`_run_spans`, each span's own
// reach), the (node, run) kept where the node is inside the run's extent and
// within a0 + b_run of its axis, then the least over the run's segments
// within `reach` (`inside_reach`) of the node.
void inside_weight(const double *X, const int64_t *O, int64_t P, const double *L, const double *T,
                   const double *H, const double *A, const int64_t *LB, const int64_t *LN, int64_t N,
                   const int64_t *RF, const double *RL, const double *RH, const double *SC, const double *SRD,
                   const int64_t *SR, int64_t S, const double *BR, const int64_t *LP, const int64_t *BL,
                   double reach, int n_threads, double *W) {
    std::vector<double> mid(3 * N);
    for (int64_t s = 0; s < N; ++s)
        for (int d = 0; d < 3; ++d) mid[3 * s + d] = L[3 * s + d] + 0.5 * H[s] * T[3 * s + d];
    const double r2 = reach * reach;
    const Search g = make_search(SC, SRD, S);
    const int nt = resolve_threads(n_threads);
#pragma omp parallel num_threads(nt)
    {
        std::vector<int64_t> cand, runs;
#pragma omp for schedule(dynamic, BLOCK)
        for (int64_t n = 0; n < P; ++n) {
            const double *p = X + 3 * n;
            near(g, p, cand);
            runs.clear();
            for (int64_t s : cand) runs.push_back(SR[s]);
            std::sort(runs.begin(), runs.end());
            runs.erase(std::unique(runs.begin(), runs.end()), runs.end());
            const int64_t so = O[n];
            double m = 1.0;
            for (int64_t ln : runs) {
                if (LN[so] == ln) continue;
                const int64_t r = RF[ln];
                const double *l = L + 3 * r, *t = T + 3 * r;
                const double dx = p[0] - l[0], dy = p[1] - l[1], dz = p[2] - l[2];
                const double z = dx * t[0] + dy * t[1] + dz * t[2];
                const double px = dx - z * t[0], py_ = dy - z * t[1], pz = dz - z * t[2];
                const double rho = std::sqrt(px * px + py_ * py_ + pz * pz);
                const double a0 = A[so];
                const double depth = std::min(z - RL[ln], RH[ln] - z);
                if (!(depth > 0.0 && a0 + BR[ln] - rho > 0.0)) continue;
                for (int64_t k = LP[ln]; k < LP[ln + 1]; ++k) {
                    const int64_t j = BL[k];
                    if (LB[so] == LB[j] || LN[so] == LN[j]) continue;
                    const double *mj = mid.data() + 3 * j;
                    const double ex = p[0] - mj[0], ey = p[1] - mj[1], ez = p[2] - mj[2];
                    if (!(ex * ex + ey * ey + ez * ez <= r2)) continue;
                    const double b = A[j];
                    const double v = 1.0 - smoothstep(depth / a0) * smoothstep((a0 + b - rho) / b);
                    m = std::min(m, v);
                }
            }
            W[n] = m;
        }
    }
}

// dJ[sp][p][q] = sum over the unordered segment pair's nodes of
// Wu[n][p] dN[q][n], into [q][p] where flip[n] (the node is on the pair's
// second segment), then for each (wing a of si, wing b of sj)
// v = cA td pa.dJ.pb + cP dpa.dJ.dpb, added at Z[m][n] AND at Z[n][m]: the
// correction is reciprocal by construction (momwire#2503; Wu carries the
// half). Single-threaded, in the plan's order: the sums are a function of
// the plan alone.
void assemble(const int64_t *SI, const int8_t *F, const double *W, int64_t P, int64_t nd, const cd *DN,
              const int64_t *I, const int64_t *J, const double *T, int64_t S, const int64_t *B, const double *PW,
              const double *DP, int64_t E, cd cA, cd cP, const int64_t *R, int64_t n_row_map, cd *Z, int64_t zr,
              int64_t zc, int64_t sr, int64_t sc) {
    std::vector<cd> dJ((size_t)S * nd * nd, cd(0.0, 0.0));
    for (int64_t n = 0; n < P; ++n) {
        cd *d = dJ.data() + (size_t)SI[n] * nd * nd;
        const int64_t sp = F[n] ? 1 : nd, sq = F[n] ? nd : 1;
        for (int64_t p = 0; p < nd; ++p) {
            const double w = W[n * nd + p];
            for (int64_t q = 0; q < nd; ++q) d[p * sp + q * sq] += w * DN[q * P + n];
        }
    }
    for (int64_t s = 0; s < S; ++s) {
        const cd *d = dJ.data() + (size_t)s * nd * nd;
        for (int64_t ea = 0; ea < E; ++ea) {
            const int64_t m = B[I[s] * E + ea];
            if (m < 0) continue;
            if (m >= zc) throw std::runtime_error("bend_bs2_assemble: column out of Z");
            const int64_t row_m = n_row_map ? R[m] : m;
            if (row_m >= zr) throw std::runtime_error("bend_bs2_assemble: row out of Z");
            const double *pa = PW + (I[s] * E + ea) * nd;
            const double *da = DP + (I[s] * E + ea) * nd;
            for (int64_t eb = 0; eb < E; ++eb) {
                const int64_t col = B[J[s] * E + eb];
                if (col < 0) continue;
                if (col >= zc) throw std::runtime_error("bend_bs2_assemble: column out of Z");
                const int64_t row_n = n_row_map ? R[col] : col;
                if (row_n >= zr) throw std::runtime_error("bend_bs2_assemble: row out of Z");
                if (row_m < 0 && row_n < 0) continue;
                const double *pb = PW + (J[s] * E + eb) * nd;
                const double *db = DP + (J[s] * E + eb) * nd;
                cd vA(0.0, 0.0), vP(0.0, 0.0);
                for (int64_t p = 0; p < nd; ++p)
                    for (int64_t q = 0; q < nd; ++q) {
                        vA += (pa[p] * pb[q]) * d[p * nd + q];
                        vP += (da[p] * db[q]) * d[p * nd + q];
                    }
                const cd v = cA * (T[s] * vA) + cP * vP;
                if (row_m >= 0) Z[row_m * sr + col * sc] += v;
                if (row_n >= 0) Z[row_n * sr + m * sc] += v;
            }
        }
    }
}

// ---- the plan: `_bend_exact_kernel_bs2._selected` / `build_plan` ---------

namespace {

// `_bend_exact_kernel_bs2`'s rules and weights, spelled the same.
constexpr int64_t NQ_OBS = 4;
constexpr double OBS_END_PANEL = 1.0;
constexpr double TOUCH_PANEL = 1.0 / 16.0;
constexpr double OBS_GROWTH = 2.0;
constexpr double TAPER_TAN0 = 1.0;
constexpr double TAPER_TAN1 = 2.0;
constexpr int64_t NQ_BASE = 8;
constexpr double BASE_GROWTH = 2.0;
constexpr double NP_PI = 3.141592653589793;

// `_vec3.dot3`
inline double dot3(const double *a, const double *b) { return (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]; }

// `_gl01(n)`
void gl01(int64_t n, std::vector<double> &t, std::vector<double> &w) {
    std::vector<double> x, ww;
    if (!razor::leggauss(n, x, ww)) throw std::logic_error("bend_exact_kernel: an untabled Gauss order");
    t.resize(x.size());
    w.resize(x.size());
    for (size_t i = 0; i < x.size(); i++) {
        t[i] = 0.5 * (x[i] + 1.0);
        w[i] = 0.5 * ww[i];
    }
}

// `_close_point_pairs(pts, tol)`: the pairs (p < q) of points within tol of
// each other. Numpy's window over the order along its oblique direction
// stops at the first offset with no pair within tol in projection, which,
// the projections sorted, is every pair whose projections are within tol;
// so this is that set, by a scan per point. Its order is irrelevant: every
// caller sorts or reduces it.
std::vector<std::pair<int64_t, int64_t>> close_point_pairs(const std::vector<double> &pts, double tol) {
    const int64_t n = (int64_t)pts.size() / 3;
    std::vector<std::pair<int64_t, int64_t>> out;
    if (n < 2) return out;
    double d[3] = {0.5772156649015329, 0.6180339887498949, 0.5333333333333333};
    const double dn = std::sqrt(dot3(d, d));
    for (double &v : d) v = v / dn;
    std::vector<double> proj((size_t)n);
    for (int64_t i = 0; i < n; i++) proj[(size_t)i] = dot3(&pts[3 * (size_t)i], d);
    std::vector<int64_t> order((size_t)n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return proj[a] < proj[b]; });
    const double tol2 = tol * tol;
    for (int64_t a = 0; a < n; a++) {
        const int64_t i = order[(size_t)a];
        for (int64_t b = a + 1; b < n; b++) {
            const int64_t j = order[(size_t)b];
            if (!(proj[(size_t)j] - proj[(size_t)i] <= tol)) break;
            double diff[3];
            for (int c = 0; c < 3; c++) diff[c] = pts[3 * (size_t)j + c] - pts[3 * (size_t)i + c];
            if (dot3(diff, diff) <= tol2) out.emplace_back(std::min(i, j), std::max(i, j));
        }
    }
    return out;
}

// `_runs`: per line, its first segment and its extent along that segment's
// axis from its start.
struct Runs {
    std::vector<int64_t> first;
    std::vector<double> lo, hi;
};
Runs runs(const double *L, const double *T, const std::vector<double> &H, const std::vector<int64_t> &line) {
    const int64_t n = (int64_t)H.size();
    int64_t n_line = 0;
    for (int64_t v : line) n_line = std::max(n_line, v + 1);
    Runs r;
    r.first.assign((size_t)n_line, -1);
    for (int64_t s = n - 1; s >= 0; s--) r.first[(size_t)line[(size_t)s]] = s;
    r.lo.assign((size_t)n_line, std::numeric_limits<double>::infinity());
    r.hi.assign((size_t)n_line, -std::numeric_limits<double>::infinity());
    for (int end = 0; end < 2; end++)
        for (int64_t s = 0; s < n; s++) {
            const int64_t f = r.first[(size_t)line[(size_t)s]];
            double e[3], d[3];
            for (int c = 0; c < 3; c++) {
                e[c] = end == 0 ? L[3 * s + c] : L[3 * s + c] + H[(size_t)s] * T[3 * s + c];
                d[c] = e[c] - L[3 * f + c];
            }
            const double zz = dot3(d, T + 3 * f);
            const size_t k = (size_t)line[(size_t)s];
            r.lo[k] = std::min(r.lo[k], zz);
            r.hi[k] = std::max(r.hi[k], zz);
        }
    return r;
}

// `run_joints`: (A, B, P, cos) for every ordered pair of runs with an end
// at a common point, bent by more than the taper's start; looked up by
// (A, B) through `key`, A * n_line + B, sorted.
struct Joints {
    int64_t n_line = 0;
    std::vector<int64_t> key;  // sorted
    std::vector<double> p, cos;
};
Joints run_joints(const double *L, const double *T, const std::vector<double> &H, const std::vector<int64_t> &line,
                  const Runs &r) {
    Joints J;
    J.n_line = (int64_t)r.first.size();
    std::vector<int64_t> used;
    for (int64_t k = 0; k < J.n_line; k++)
        if (r.first[(size_t)k] >= 0) used.push_back(k);
    const size_t nu = used.size();
    std::vector<double> ends(6 * nu), inward(6 * nu);
    std::vector<int64_t> run(2 * nu);
    for (size_t i = 0; i < nu; i++) {
        const int64_t f = r.first[(size_t)used[i]];
        for (int c = 0; c < 3; c++) {
            ends[3 * i + c] = L[3 * f + c] + r.lo[(size_t)used[i]] * T[3 * f + c];
            ends[3 * (nu + i) + c] = L[3 * f + c] + r.hi[(size_t)used[i]] * T[3 * f + c];
            inward[3 * i + c] = T[3 * f + c];
            inward[3 * (nu + i) + c] = -T[3 * f + c];
        }
        run[i] = run[nu + i] = used[i];
    }
    double hmin = H.empty() ? 0.0 : H[0];
    for (double v : H) hmin = std::min(hmin, v);
    struct Row {
        int64_t key;
        double p[3], cos;
    };
    std::vector<Row> rows;
    const double cut = 1.0 / std::sqrt(1.0 + TAPER_TAN0 * TAPER_TAN0);
    for (const auto &pq : close_point_pairs(ends, 1e-9 * hmin)) {
        if (run[(size_t)pq.first] == run[(size_t)pq.second]) continue;
        for (int o = 0; o < 2; o++) {
            const int64_t p = o == 0 ? pq.first : pq.second, q = o == 0 ? pq.second : pq.first;
            const double cs = -dot3(&inward[3 * (size_t)p], &inward[3 * (size_t)q]);
            // a joint under 45 degrees takes its whole weight (`touching_taper`)
            if (!(cs < cut)) continue;
            Row rw;
            rw.key = run[(size_t)p] * J.n_line + run[(size_t)q];
            for (int c = 0; c < 3; c++) rw.p[c] = ends[3 * (size_t)p + c];
            rw.cos = cs;
            rows.push_back(rw);
        }
    }
    std::stable_sort(rows.begin(), rows.end(), [](const Row &a, const Row &b) { return a.key < b.key; });
    for (const Row &rw : rows) {
        J.key.push_back(rw.key);
        J.p.insert(J.p.end(), rw.p, rw.p + 3);
        J.cos.push_back(rw.cos);
    }
    return J;
}

// `touching_taper(tan)`
inline double touching_taper(double tan) {
    double x = (tan - TAPER_TAN0) / (TAPER_TAN1 - TAPER_TAN0);
    x = std::min(std::max(x, 0.0), 1.0);
    const double c = std::cos(0.5 * NP_PI * x);
    return c * c;
}

// `joint_weight` for one (observer node, source) pair: the smallest share
// over the joints of the two segments' runs, 1 with none. A minimum, so the
// joints' order is irrelevant.
double joint_weight(const double *pt, int64_t oi, int64_t pj, const Joints &J, const double *A,
                    const std::vector<int64_t> &line) {
    double out = 1.0;
    if (J.key.empty()) return out;
    const int64_t key = line[(size_t)oi] * J.n_line + line[(size_t)pj];
    auto lo = std::lower_bound(J.key.begin(), J.key.end(), key);
    const double a0 = A[oi], b = A[pj];
    for (auto it = lo; it != J.key.end() && *it == key; ++it) {
        const size_t jj = (size_t)(it - J.key.begin());
        const double c = J.cos[jj];
        const double tan = c > 0.0 ? std::sqrt(std::max(0.0, 1.0 - c * c)) / c
                                   : std::numeric_limits<double>::infinity();
        const double half = std::sqrt(std::max(0.0, 1.0 - c) / std::max(1e-300, 1.0 + c));
        const double zone = 0.5 * (a0 + b) * half;
        double d[3];
        for (int k = 0; k < 3; k++) d[k] = pt[k] - J.p[3 * jj + k];
        const double dn = std::sqrt(dot3(d, d));
        const double nr = smoothstep((zone + a0 - dn) / a0);
        const double m = 1.0 - (1.0 - touching_taper(tan)) * nr;
        out = std::min(out, m);
    }
    return out;
}

// `region_weight`, numpy's spelling (`** REGION_TAPER` is numpy's square)
inline double region_weight_np(double rho, double gap, double a) {
    const double g = std::max(gap, REGION_GAP * a);
    const double x = REGION_GAP * a / g;
    const double r_b = REGION_RHO * a * (x * x);
    const double w = smoothstep((2.0 * r_b - rho) / r_b);
    return gap < REGION_GAP_MAX * a ? w : 0.0;
}

// `_panel_breaks(h, a)`
std::vector<double> panel_breaks(double h, double a) {
    const double s0 = OBS_END_PANEL * a;
    if (h <= 2.0 * s0) return {0.0, h};
    std::vector<double> steps;
    double acc = s0, s = s0;
    while (acc < 0.5 * h) {
        steps.push_back(acc);
        s *= OBS_GROWTH;
        acc += s;
    }
    std::vector<double> left{0.0};
    left.insert(left.end(), steps.begin(), steps.end());
    std::vector<double> out(left);
    out.push_back(0.5 * h);
    for (size_t i = left.size(); i-- > 0;) out.push_back(h - left[i]);
    return out;
}

// `_joint_breaks(h, a, ends)`, `ends` the bit mask (1 the start, 2 the end)
std::vector<double> joint_breaks(double h, double a, int64_t ends) {
    const bool e0 = (ends & 1) != 0, e1 = (ends & 2) != 0, both = e0 && e1;
    const double s0 = TOUCH_PANEL * std::min(a, h);
    const double lim = both ? 0.5 * h : h;
    std::vector<double> steps;
    double acc = s0, s = s0;
    while (acc < lim * (1.0 - 1e-12)) {
        steps.push_back(acc);
        s *= OBS_GROWTH;
        acc += s;
    }
    std::vector<double> left{0.0};
    left.insert(left.end(), steps.begin(), steps.end());
    std::vector<double> out;
    if (both) {
        out = left;
        out.push_back(0.5 * h);
        for (size_t i = left.size(); i-- > 0;) out.push_back(h - left[i]);
    } else if (e0) {
        out = left;
        out.push_back(h);
    } else {
        out.push_back(0.0);
        for (size_t i = steps.size(); i-- > 0;) out.push_back(h - steps[i]);
        out.push_back(h);
    }
    return out;
}

// `_grouped_rule(seg_h, seg_a, ends, owners)` over items with lengths h,
// radii a and end masks: each item's nodes together, items in order. The
// breaks are taken once per shape (h / a to 1e-9, numpy's round, and the
// mask) from that shape's first item, normalised by its length and scaled
// by each item's.
void grouped_rule(const std::vector<double> &h, const std::vector<double> &a, const std::vector<int64_t> &ends,
                  bool joint, std::vector<int64_t> &item, std::vector<double> &u, std::vector<double> &W) {
    std::vector<double> t, w;
    gl01(NQ_OBS, t, w);
    std::map<std::pair<double, int64_t>, size_t> shape;
    std::vector<std::vector<double>> nu, nw;
    std::vector<size_t> of(h.size());
    for (size_t i = 0; i < h.size(); i++) {
        const std::pair<double, int64_t> key(std::nearbyint((h[i] / a[i]) * 1e9) / 1e9, ends[i]);
        auto it = shape.find(key);
        if (it == shape.end()) {
            const double hh = h[i], aa = a[i];
            const std::vector<double> br = joint ? joint_breaks(hh, aa, ends[i]) : panel_breaks(hh, aa);
            std::vector<double> ug, wg;
            for (size_t p = 0; p + 1 < br.size(); p++) {
                const double lo = br[p], wd = br[p + 1] - br[p];
                for (size_t q = 0; q < t.size(); q++) {
                    ug.push_back((lo + wd * t[q]) / hh);
                    wg.push_back((wd * w[q]) / hh);
                }
            }
            it = shape.emplace(key, nu.size()).first;
            nu.push_back(std::move(ug));
            nw.push_back(std::move(wg));
        }
        of[i] = it->second;
    }
    item.clear();
    u.clear();
    W.clear();
    for (size_t i = 0; i < h.size(); i++) {
        const std::vector<double> &ug = nu[of[i]], &wg = nw[of[i]];
        for (size_t q = 0; q < ug.size(); q++) {
            item.push_back((int64_t)i);
            u.push_back(ug[q] * h[i]);
            W.push_back(wg[q] * h[i]);
        }
    }
}

// `touching(seg_l, seg_r, seg_h)`: each ordered pair of distinct segments
// sharing a node, with the observer's shared ends as a bit mask, sorted by
// (i, j).
struct Touch {
    std::vector<int64_t> i, j, mask;
};
Touch touching(const double *L, const double *R, int64_t n, double hmin) {
    std::vector<double> pts(6 * (size_t)n);
    std::copy(L, L + 3 * n, pts.begin());
    std::copy(R, R + 3 * n, pts.begin() + 3 * n);
    std::map<std::pair<int64_t, int64_t>, int64_t> m;
    for (const auto &pq : close_point_pairs(pts, 1e-9 * hmin)) {
        const int64_t si = pq.first % n, ei = pq.first / n, sj = pq.second % n, ej = pq.second / n;
        if (si == sj) continue;
        m[{si, sj}] |= int64_t(1) << ei;
        m[{sj, si}] |= int64_t(1) << ej;
    }
    Touch t;
    for (const auto &kv : m) {
        t.i.push_back(kv.first.first);
        t.j.push_back(kv.first.second);
        t.mask.push_back(kv.second);
    }
    return t;
}

// `_bend_exact_kernel.REACH_SLACK`: a search radius's relative margin over
// the bound it covers.
constexpr double REACH_SLACK = 1e-6;

// `_bend_exact_kernel.search_reach`: per source, the distance from its
// midpoint within which every observer with a nonzero weight lies, capped
// at the largest.
std::vector<double> search_reach(const std::vector<double> &H, const double *A) {
    const size_t n = H.size();
    std::vector<double> bound(n), out(n);
    double bmax = -std::numeric_limits<double>::infinity();
    for (size_t s = 0; s < n; s++) {
        bound[s] = 0.5 * H[s] + (REGION_GAP_MAX + 2 * REGION_RHO) * A[s];
        bmax = std::max(bmax, bound[s]);
    }
    for (size_t s = 0; s < n; s++) out[s] = std::min(bound[s] * (1.0 + REACH_SLACK), bmax);
    return out;
}

// `inside_weight`'s run spans and segment lists for the nodes on `own`
// (`_run_spans`, `by_line`, `line_ptr`, `inside_reach`), then the pass.
void inside_at(const double *pts, const int64_t *own, int64_t P, const double *L, const double *T,
               const std::vector<double> &H, const double *A, const std::vector<int64_t> &labels,
               const std::vector<int64_t> &line, const Runs &rn, int n_threads, double *out) {
    if (P == 0) return;
    const int64_t n = (int64_t)H.size(), R = (int64_t)rn.first.size();
    // `_run_spans`: each segment's interval on its run's axis, and each
    // opening between two intervals consecutive in lo
    std::vector<double> s0((size_t)n), s1((size_t)n);
    for (int64_t s = 0; s < n; s++) {
        const int64_t f = rn.first[(size_t)line[(size_t)s]];
        double d0[3], d1[3];
        for (int c = 0; c < 3; c++) {
            d0[c] = L[3 * s + c] - L[3 * f + c];
            d1[c] = (L[3 * s + c] + H[(size_t)s] * T[3 * s + c]) - L[3 * f + c];
        }
        const double z0 = dot3(d0, T + 3 * f), z1 = dot3(d1, T + 3 * f);
        s0[(size_t)s] = std::min(z0, z1);
        s1[(size_t)s] = std::max(z0, z1);
    }
    std::vector<int64_t> order((size_t)n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int64_t x, int64_t y) {
        if (line[(size_t)x] != line[(size_t)y]) return line[(size_t)x] < line[(size_t)y];
        return s0[(size_t)x] < s0[(size_t)y];
    });
    std::vector<int64_t> run;
    std::vector<double> lo, hi;
    for (int64_t s : order) {
        run.push_back(line[(size_t)s]);
        lo.push_back(s0[(size_t)s]);
        hi.push_back(s1[(size_t)s]);
    }
    for (size_t k = 0; k + 1 < order.size(); k++) {
        const int64_t a = order[k], b = order[k + 1];
        if (line[(size_t)b] == line[(size_t)a] && s0[(size_t)b] > s1[(size_t)a]) {
            run.push_back(line[(size_t)b]);
            lo.push_back(s1[(size_t)a]);
            hi.push_back(s0[(size_t)b]);
        }
    }
    std::vector<double> b_run((size_t)R, 0.0);
    for (int64_t s = 0; s < n; s++) b_run[(size_t)line[(size_t)s]] = std::max(b_run[(size_t)line[(size_t)s]], A[s]);
    double a0 = A[own[0]];
    for (int64_t k = 0; k < P; k++) a0 = std::max(a0, A[own[k]]);
    const int64_t S = (int64_t)run.size();
    std::vector<double> sc(3 * (size_t)S), sr((size_t)S);
    for (int64_t k = 0; k < S; k++) {
        const int64_t r = rn.first[(size_t)run[(size_t)k]];
        const double mid = 0.5 * (lo[(size_t)k] + hi[(size_t)k]);
        for (int c = 0; c < 3; c++) sc[3 * (size_t)k + c] = L[3 * r + c] + mid * T[3 * r + c];
        sr[(size_t)k] = (0.5 * (hi[(size_t)k] - lo[(size_t)k]) + a0 + b_run[(size_t)run[(size_t)k]]) *
                        (1.0 + REACH_SLACK);
    }
    std::vector<int64_t> by_line((size_t)n), line_ptr((size_t)R + 1, 0);
    std::iota(by_line.begin(), by_line.end(), 0);
    std::stable_sort(by_line.begin(), by_line.end(),
                     [&](int64_t x, int64_t y) { return line[(size_t)x] < line[(size_t)y]; });
    for (int64_t s = 0; s < n; s++) line_ptr[(size_t)line[(size_t)s] + 1]++;
    for (int64_t k = 0; k < R; k++) line_ptr[(size_t)k + 1] += line_ptr[(size_t)k];
    double hmax = H[0], amax = A[0];
    for (int64_t s = 0; s < n; s++) {
        hmax = std::max(hmax, H[(size_t)s]);
        amax = std::max(amax, A[s]);
    }
    const double reach = 0.5 * hmax + 3.0 * amax;  // `inside_reach`
    inside_weight(pts, own, P, L, T, H.data(), A, labels.data(), line.data(), n, rn.first.data(), rn.lo.data(),
                  rn.hi.data(), sc.data(), sr.data(), run.data(), S, b_run.data(), line_ptr.data(), by_line.data(),
                  reach, n_threads, out);
}

// `_selected`'s (observer node, source) pairs.
struct Pairs {
    std::vector<int64_t> oi, pj;
    std::vector<double> u, W, z, rho, w, seg_h;
};

Pairs selected(const double *L, const double *R, const double *T, const double *A, int64_t n, int n_threads) {
    Pairs out;
    out.seg_h.resize((size_t)n);
    for (int64_t s = 0; s < n; s++) {
        double d[3];
        for (int c = 0; c < 3; c++) d[c] = R[3 * s + c] - L[3 * s + c];
        out.seg_h[(size_t)s] = std::sqrt(dot3(d, d));
    }
    const std::vector<double> &H = out.seg_h;
    if (n == 0) return out;
    // `_bend_exact_kernel._owner_labels`
    const std::vector<double> vl(L, L + 3 * n), vr(R, R + 3 * n), vt(T, T + 3 * n), va(A, A + n);
    const std::vector<int64_t> labels = razor::coaxial_labels(vl, vr, vt, va);
    bool one_radius = true;
    double amax = A[0];
    for (int64_t s = 0; s < n; s++) {
        one_radius = one_radius && A[s] == A[0];
        amax = std::max(amax, A[s]);
    }
    const std::vector<int64_t> line =
        one_radius ? labels : razor::coaxial_labels(vl, vr, vt, std::vector<double>((size_t)n, amax));
    const Runs rn = runs(L, T, H, line);
    const Joints joints = run_joints(L, T, H, line, rn);
    // `observer_rule`: the plain nodes
    std::vector<int64_t> o_seg;
    std::vector<double> o_u, o_W;
    grouped_rule(H, va, std::vector<int64_t>((size_t)n, 0), false, o_seg, o_u, o_W);
    const int64_t n_obs = (int64_t)o_seg.size();
    std::vector<double> o_pt(3 * (size_t)n_obs);
    for (int64_t k = 0; k < n_obs; k++) {
        const int64_t s = o_seg[(size_t)k];
        for (int c = 0; c < 3; c++) o_pt[3 * (size_t)k + c] = L[3 * s + c] + o_u[(size_t)k] * T[3 * s + c];
    }
    const std::vector<double> reach = search_reach(H, A);
    const Selected sel = select_pairs(o_pt.data(), o_seg.data(), n_obs, L, T, H.data(), A, labels.data(),
                                      line.data(), n, reach.data(), REGION_RHO, REGION_GAP, REGION_TAPER,
                                      REGION_GAP_MAX, n_threads);
    // a node's inside weight is its own: taken at the paired nodes only
    std::vector<int64_t> paired(sel.po);
    std::sort(paired.begin(), paired.end());
    paired.erase(std::unique(paired.begin(), paired.end()), paired.end());
    std::vector<double> ins((size_t)n_obs, 1.0), p_pt(3 * paired.size()), p_ins(paired.size());
    std::vector<int64_t> p_seg(paired.size());
    for (size_t k = 0; k < paired.size(); k++) {
        p_seg[k] = o_seg[(size_t)paired[k]];
        for (int c = 0; c < 3; c++) p_pt[3 * k + c] = o_pt[3 * (size_t)paired[k] + c];
    }
    inside_at(p_pt.data(), p_seg.data(), (int64_t)paired.size(), L, T, H, A, labels, line, rn, n_threads,
              p_ins.data());
    for (size_t k = 0; k < paired.size(); k++) ins[(size_t)paired[k]] = p_ins[k];
    // the touching pairs, on the touching rule graded toward the shared node
    double hmin = H[0];
    for (double v : H) hmin = std::min(hmin, v);
    const Touch tc = touching(L, R, n, hmin);
    std::vector<int64_t> ti, tj, tm;
    for (size_t k = 0; k < tc.i.size(); k++) {
        const int64_t i = tc.i[k], j = tc.j[k];
        if (labels[(size_t)i] == labels[(size_t)j] || line[(size_t)i] == line[(size_t)j]) continue;
        ti.push_back(i);
        tj.push_back(j);
        tm.push_back(tc.mask[k]);
    }
    std::vector<int64_t> touch_key;
    for (size_t k = 0; k < ti.size(); k++) touch_key.push_back(ti[k] * n + tj[k]);
    std::sort(touch_key.begin(), touch_key.end());
    // the plain pairs a touching pair does not replace
    for (size_t k = 0; k < sel.po.size(); k++) {
        const int64_t node = sel.po[k], oi = o_seg[(size_t)node], pj = sel.pj[k];
        if (std::binary_search(touch_key.begin(), touch_key.end(), oi * n + pj)) continue;
        double w = sel.w[k] * ins[(size_t)node];
        w = w * joint_weight(&o_pt[3 * (size_t)node], oi, pj, joints, A, line);
        out.oi.push_back(oi);
        out.pj.push_back(pj);
        out.u.push_back(o_u[(size_t)node]);
        out.W.push_back(o_W[(size_t)node]);
        out.z.push_back(sel.z[k]);
        out.rho.push_back(sel.rho[k]);
        out.w.push_back(w);
    }
    if (ti.empty()) return out;
    std::vector<double> th(ti.size()), ta(ti.size());
    for (size_t k = 0; k < ti.size(); k++) {
        th[k] = H[(size_t)ti[k]];
        ta[k] = A[ti[k]];
    }
    std::vector<int64_t> item;
    std::vector<double> tu, tW;
    grouped_rule(th, ta, tm, true, item, tu, tW);
    const int64_t nt = (int64_t)item.size();
    std::vector<double> node(3 * (size_t)nt);
    std::vector<int64_t> node_oi((size_t)nt);
    for (int64_t k = 0; k < nt; k++) {
        const int64_t oi = ti[(size_t)item[(size_t)k]];
        node_oi[(size_t)k] = oi;
        for (int c = 0; c < 3; c++) node[3 * (size_t)k + c] = L[3 * oi + c] + tu[(size_t)k] * T[3 * oi + c];
    }
    std::vector<double> tins((size_t)nt);
    inside_at(node.data(), node_oi.data(), nt, L, T, H, A, labels, line, rn, n_threads, tins.data());
    for (int64_t k = 0; k < nt; k++) {
        const int64_t oi = node_oi[(size_t)k], pj = tj[(size_t)item[(size_t)k]];
        const double *tp = T + 3 * pj;
        double d[3], perp[3];
        for (int c = 0; c < 3; c++) d[c] = node[3 * (size_t)k + c] - L[3 * pj + c];
        const double z = dot3(d, tp);
        for (int c = 0; c < 3; c++) perp[c] = d[c] - z * tp[c];
        const double rho = std::sqrt(dot3(perp, perp));
        const double gap = std::max(0.0, std::max(-z, z - H[(size_t)pj]));
        double w = region_weight_np(rho, gap, A[pj]);
        w = w * tins[(size_t)k];
        w = w * joint_weight(&node[3 * (size_t)k], oi, pj, joints, A, line);
        if (!(w > 0.0)) continue;
        out.oi.push_back(oi);
        out.pj.push_back(pj);
        out.u.push_back(tu[(size_t)k]);
        out.W.push_back(tW[(size_t)k]);
        out.z.push_back(z);
        out.rho.push_back(rho);
        out.w.push_back(w);
    }
    return out;
}

// numpy's `pairwise_sum` over n complex terms (re, im apart, as numpy's
// complex add reduction takes them): sequential under 4 terms, eight
// accumulators (four terms' parts) to 64, halves at a multiple of 4 beyond.
void pairwise(const double *re, const double *im, int64_t n, double &rr, double &ri) {
    if (n < 4) {
        rr = -0.0;
        ri = -0.0;
        for (int64_t i = 0; i < n; i++) {
            rr += re[i];
            ri += im[i];
        }
    } else if (n <= 64) {
        double r[8] = {re[0], im[0], re[1], im[1], re[2], im[2], re[3], im[3]};
        int64_t i = 4;
        for (; i < n - (n % 4); i += 4) {
            r[0] += re[i];
            r[1] += im[i];
            r[2] += re[i + 1];
            r[3] += im[i + 1];
            r[4] += re[i + 2];
            r[5] += im[i + 2];
            r[6] += re[i + 3];
            r[7] += im[i + 3];
        }
        rr = (r[0] + r[2]) + (r[4] + r[6]);
        ri = (r[1] + r[3]) + (r[5] + r[7]);
        for (; i < n; i++) {
            rr += re[i];
            ri += im[i];
        }
    } else {
        int64_t n2 = n;  // numpy's n / 2 over the 2n doubles
        n2 -= n2 % 8;
        const int64_t h = n2 / 2;
        double ar, ai, br, bi;
        pairwise(re, im, h, ar, ai);
        pairwise(re + h, im + h, n - h, br, bi);
        rr = ar + br;
        ri = ai + bi;
    }
}

// `base_point_moments(c, h, a1, a0, b, k, nq, ek)` over the plan's distinct
// keys: (nq, U) C order. `M` and the kink column are the batch's, as numpy
// forms them (the rule's zero-width panels included: they place every row's
// terms where numpy's pairwise sum has them).
std::vector<cd> base_point_moments(const Plan &p, double k, bool ek, int n_threads) {
    const int64_t U = (int64_t)p.u_first.size(), nq = p.nd;
    std::vector<cd> out((size_t)(nq * U), cd(0.0, 0.0));
    if (U == 0) return out;
    std::vector<double> t, w;
    gl01(NQ_BASE, t, w);
    std::vector<double> c((size_t)U), h((size_t)U), a1((size_t)U), a0((size_t)U), b((size_t)U), v0((size_t)U);
    double longest = 0.0;
    bool any_kink = false;
    std::vector<double> kink((size_t)U, -1.0);
    for (int64_t i = 0; i < U; i++) {
        const int64_t f = p.u_first[(size_t)i];
        c[i] = p.c[f];
        h[i] = p.h[f];
        a1[i] = p.a1[f];
        a0[i] = p.a0[f];
        b[i] = p.b[f];
        v0[i] = std::min(std::max(-c[i], 0.0), h[i]);
        const double side = std::max(v0[i], h[i] - v0[i]) / a1[i];
        longest = i == 0 ? side : std::max(longest, side);
        if (ek) {
            const double d2 = b[i] * b[i] - a1[i] * a1[i];
            kink[i] = d2 > 0.0 ? std::sqrt(std::max(d2, 0.0)) : -1.0;
            any_kink = any_kink || kink[i] > 0.0;
        }
    }
    const int64_t M = std::max<int64_t>(1, (int64_t)std::ceil(std::log2(longest + 1.0)) + 1);
    const int nt = resolve_threads(n_threads);
#pragma omp parallel num_threads(nt)
    {
        std::vector<double> e, x, wx, re, im;
#pragma omp for schedule(dynamic, 16)
        for (int64_t i = 0; i < U; i++) {
            for (int sgn_i = 0; sgn_i < 2; sgn_i++) {
                const double sgn = sgn_i == 0 ? -1.0 : 1.0;
                const double side = sgn_i == 0 ? v0[i] : h[i] - v0[i];
                e.clear();
                for (int64_t m = 0; m <= M; m++) {
                    const double edge = a1[i] * (std::ldexp(1.0, (int)m) - 1.0) / (BASE_GROWTH - 1.0);
                    e.push_back(std::min(edge, side));
                }
                if (any_kink) {
                    e.push_back(kink[i] > 0.0 && kink[i] < side ? kink[i] : side);
                    std::sort(e.begin(), e.end());
                }
                x.clear();
                wx.clear();
                for (size_t pn = 0; pn + 1 < e.size(); pn++) {
                    const double lo = e[pn], wd = e[pn + 1] - e[pn];
                    for (size_t q = 0; q < t.size(); q++) {
                        x.push_back(lo + wd * t[q]);
                        wx.push_back(wd * w[q]);
                    }
                }
                const int64_t nx = (int64_t)x.size();
                re.assign((size_t)(nq * nx), 0.0);
                im.assign((size_t)(nq * nx), 0.0);
                for (int64_t j = 0; j < nx; j++) {
                    const double v = v0[i] + sgn * x[(size_t)j];
                    const double z = c[i] + v;
                    const double R = std::sqrt(z * z + a1[i] * a1[i]);
                    const cd G = bspline::close_pairs::kernel(R, a0[i], b[i], k, ek);
                    const double gr = G.real() * wx[(size_t)j], gi = G.imag() * wx[(size_t)j];
                    double vq = 1.0;
                    for (int64_t q = 0; q < nq; q++) {
                        re[(size_t)(q * nx + j)] = gr * vq;
                        im[(size_t)(q * nx + j)] = gi * vq;
                        vq = vq * v;
                    }
                }
                for (int64_t q = 0; q < nq; q++) {
                    double rr, ri;
                    pairwise(&re[(size_t)(q * nx)], &im[(size_t)(q * nx)], nx, rr, ri);
                    cd &o = out[(size_t)(q * U + i)];
                    o = cd(o.real() + rr, o.imag() + ri);
                }
            }
        }
    }
    return out;
}

// `_seg_wings(supp_seg, polys, n_seg)`: per segment its live (basis,
// polynomial) wings in the order of their flat index, padded to the most
// any segment has.
void seg_wings(const int64_t *supp_seg, const double *polys, int64_t nb, int64_t nd, int64_t n_seg, Plan &p) {
    const int64_t nw = nd;
    std::vector<std::vector<int64_t>> per((size_t)n_seg);
    for (int64_t f = 0; f < nb * nw; f++) {
        const int64_t s = supp_seg[f];
        if (s < 0) continue;
        bool live = false;
        for (int64_t q = 0; q < nd; q++) live = live || polys[f * nd + q] != 0.0;
        if (live) per[(size_t)s].push_back(f);
    }
    int64_t E = 0;
    for (const auto &v : per) E = std::max<int64_t>(E, (int64_t)v.size());
    p.E = E;
    p.basis.assign((size_t)(n_seg * E), -1);
    p.Pw.assign((size_t)(n_seg * E * nd), 0.0);
    p.dP.assign((size_t)(n_seg * E * nd), 0.0);
    for (int64_t s = 0; s < n_seg; s++)
        for (size_t slot = 0; slot < per[(size_t)s].size(); slot++) {
            const int64_t f = per[(size_t)s][slot], at = s * E + (int64_t)slot;
            p.basis[(size_t)at] = f / nw;
            for (int64_t q = 0; q < nd; q++) p.Pw[(size_t)(at * nd + q)] = polys[f * nd + q];
            for (int64_t q = 0; q + 1 < nd; q++)
                p.dP[(size_t)(at * nd + q)] = polys[f * nd + q + 1] * (double)(q + 1);
        }
}

}  // namespace

std::shared_ptr<const Plan> build_plan(const double *L, const double *R, const double *T, const double *A,
                                       int64_t n, const int64_t *supp_seg, const double *polys, int64_t n_basis,
                                       int64_t nd, int n_threads) {
    const Pairs s = selected(L, R, T, A, n, n_threads);
    auto p = std::make_shared<Plan>();
    const int64_t P = (int64_t)s.oi.size();
    p->nd = nd;
    p->n_pairs = P;
    p->n_basis = n_basis;
    p->c.resize((size_t)P);
    p->h.resize((size_t)P);
    p->a0.resize((size_t)P);
    p->a1.resize((size_t)P);
    p->b.resize((size_t)P);
    p->Wu.resize((size_t)(P * nd));
    p->flip.resize((size_t)P);
    std::vector<int64_t> sp_key((size_t)P);
    for (int64_t i = 0; i < P; i++) {
        const int64_t oi = s.oi[(size_t)i], pj = s.pj[(size_t)i];
        p->c[i] = -s.z[(size_t)i];
        p->h[i] = s.seg_h[(size_t)pj];
        p->a0[i] = A[oi];
        // NEC-2 Theory Manual p. 30's surface point, a0 the OBSERVER's radius
        p->a1[i] = std::hypot(s.rho[(size_t)i], p->a0[i]);
        p->b[i] = A[pj];
        // half each node pair's moments to the unordered segment pair
        // (momwire#2503); `u ** p` by products (numpy's float power may
        // differ in the last bit)
        const double half = 0.5 * (s.W[(size_t)i] * s.w[(size_t)i]);
        double up = 1.0;
        for (int64_t q = 0; q < nd; q++) {
            p->Wu[(size_t)(i * nd + q)] = half * up;
            up = q == 0 ? s.u[(size_t)i] : up * s.u[(size_t)i];
        }
        p->flip[(size_t)i] = oi > pj ? 1 : 0;
        sp_key[(size_t)i] = std::min(oi, pj) * n + std::max(oi, pj);
    }
    std::vector<int64_t> sp(sp_key);
    std::sort(sp.begin(), sp.end());
    sp.erase(std::unique(sp.begin(), sp.end()), sp.end());
    p->n_sp = (int64_t)sp.size();
    p->sp_inv.resize((size_t)P);
    for (int64_t i = 0; i < P; i++)
        p->sp_inv[(size_t)i] = std::lower_bound(sp.begin(), sp.end(), sp_key[(size_t)i]) - sp.begin();
    for (int64_t k : sp) {
        p->si.push_back(k / n);
        p->sj.push_back(k % n);
        p->td.push_back(dot3(T + 3 * (k / n), T + 3 * (k % n)));
    }
    seg_wings(supp_seg, polys, n_basis, nd, n, *p);
    // `_dedup`: one moment evaluation per quantised (c, h, a1, a0, b), the
    // first pair met with each key evaluated for all of them
    if (P > 0) {
        double hmax = p->h[0], amax = p->a1[0];
        for (int64_t i = 0; i < P; i++) {
            hmax = std::max(hmax, p->h[i]);
            amax = std::max({amax, p->a1[i], p->a0[i], p->b[i]});
        }
        const double q = 1e-11 * hmax, qa = 1e-11 * amax;
        std::map<std::array<int64_t, 5>, int64_t> seen;
        p->u_inv.resize((size_t)P);
        for (int64_t i = 0; i < P; i++) {
            const std::array<int64_t, 5> key{
                (int64_t)std::nearbyint(p->c[i] / q), (int64_t)std::nearbyint(p->h[i] / q),
                (int64_t)std::nearbyint(p->a1[i] / qa), (int64_t)std::nearbyint(p->a0[i] / qa),
                (int64_t)std::nearbyint(p->b[i] / qa)};
            auto it = seen.find(key);
            if (it == seen.end()) {
                it = seen.emplace(key, (int64_t)p->u_first.size()).first;
                p->u_first.push_back(i);
            }
            p->u_inv[(size_t)i] = it->second;
        }
    }
    return p;
}

namespace {
// `_bend_exact_kernel_bs2._PLAN_ENTRIES`
constexpr size_t PLAN_ENTRIES = 4;
std::mutex g_plans_mu;
std::list<std::pair<std::string, std::shared_ptr<const Plan>>> g_plans;  // most recent first
std::atomic<long long> g_built{0}, g_found{0};

template <class T>
void key_add(std::string &key, const T *p, int64_t n) {
    const int64_t bytes = n * (int64_t)sizeof(T);
    key.append(reinterpret_cast<const char *>(&bytes), sizeof(bytes));
    key.append(reinterpret_cast<const char *>(p), (size_t)bytes);
}
}  // namespace

std::shared_ptr<const Plan> plan_for(const double *L, const double *R, const double *T, const double *A, int64_t n,
                                     const int64_t *supp_seg, const double *polys, int64_t n_basis, int64_t nd,
                                     int n_threads) {
    std::string key;
    const int64_t shape[3] = {n, n_basis, nd};
    key_add(key, shape, 3);
    key_add(key, L, 3 * n);
    key_add(key, R, 3 * n);
    key_add(key, T, 3 * n);
    key_add(key, A, n);
    key_add(key, supp_seg, n_basis * nd);
    key_add(key, polys, n_basis * nd * nd);
    {
        std::lock_guard<std::mutex> lock(g_plans_mu);
        for (auto it = g_plans.begin(); it != g_plans.end(); ++it)
            if (it->first == key) {
                g_plans.splice(g_plans.begin(), g_plans, it);
                g_found++;
                return g_plans.front().second;
            }
    }
    // built outside the lock: two racing callers each build the same plan,
    // and either is the answer
    std::shared_ptr<const Plan> plan = build_plan(L, R, T, A, n, supp_seg, polys, n_basis, nd, n_threads);
    g_built++;
    std::lock_guard<std::mutex> lock(g_plans_mu);
    g_plans.emplace_front(std::move(key), plan);
    while (g_plans.size() > PLAN_ENTRIES) g_plans.pop_back();
    return plan;
}

void plan_counts(long long &built, long long &found) {
    built = g_built.load();
    found = g_found.load();
}

std::vector<cd> moment_difference(const Plan &p, double k, bool ek, int n_threads) {
    const int64_t U = (int64_t)p.u_first.size(), nq = p.nd, P = p.n_pairs;
    if (nq < 1 || nq > ekd::MAXND) throw std::logic_error("bend_exact_kernel: nq must be in [1, 6]");
    const mw::ek::PointRules pr = razor::point_rules();
    ekd::Rules R;
    R.xg = pr.xg;
    R.wg = pr.wg;
    R.xs = pr.xs;
    R.ws = pr.ws;
    R.wls = pr.wls;
    // `_bend_exact_kernel.pair_moments`: one radius where a1 equals a2
    std::vector<cd> exact((size_t)(nq * U));
    const int nt = resolve_threads(n_threads);
#pragma omp parallel for schedule(dynamic, 16) num_threads(nt)
    for (int64_t i = 0; i < U; i++) {
        const int64_t f = p.u_first[(size_t)i];
        cd M[ekd::MAXND];
        if (p.a1[f] == p.b[f])
            ekd::point_moments(p.c[f], p.h[f], (int)nq, p.b[f], k, R, M);
        else
            ekd::point_moments2(p.c[f], p.h[f], p.a1[f], p.b[f], k, (int)nq, R, M);
        for (int64_t q = 0; q < nq; q++) exact[(size_t)(q * U + i)] = M[q];
    }
    const std::vector<cd> base = base_point_moments(p, k, ek, n_threads);
    std::vector<cd> out((size_t)(nq * P));
    for (int64_t q = 0; q < nq; q++)
        for (int64_t i = 0; i < P; i++) {
            const size_t u = (size_t)(q * U + p.u_inv[(size_t)i]);
            out[(size_t)(q * P + i)] = exact[u] - base[u];
        }
    return out;
}

void apply(const Plan &p, const std::vector<cd> &dN, double omega, double eps, double mu, cd *Z) {
    if (p.n_sp == 0) return;
    // `1j * omega * mu` and `1.0 / (1j * omega * eps)`, CPython's complex
    // arithmetic
    const cd cA(0.0, omega * mu), cP(0.0, -1.0 / (omega * eps));
    assemble(p.sp_inv.data(), p.flip.data(), p.Wu.data(), p.n_pairs, p.nd, dN.data(), p.si.data(), p.sj.data(),
             p.td.data(), p.n_sp, p.basis.data(), p.Pw.data(), p.dP.data(), p.E, cA, cP, nullptr, 0, Z,
             p.n_basis, p.n_basis, p.n_basis, 1);
}

}  // namespace bend_bs2
}  // namespace mw
