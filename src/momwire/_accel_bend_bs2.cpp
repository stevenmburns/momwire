#include "_accel_common.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

// momwire#2497 (`bend_exact_kernel` on bs2, opt-in, reach 1): the plan's
// geometry passes, the numpy reference's in one loop each
// (`_bend_exact_kernel_bs2.select_pairs_bs2` and `inside_weight`):
//
// * `bend_bs2_select`: every (observer node, source segment) pair with a
//   nonzero region weight (`_bend_exact_kernel.region_weight`) whose two
//   segments share neither an owner label nor a line, in (node, source)
//   order, with the node's axial coordinate from the source's start, its
//   distance from the source axis and the weight.
// * `bend_bs2_inside`: per node, 1 less its depth inside another straight
//   run's side, the smallest over the runs near it.
//
// Candidates come from a uniform grid of segment midpoints with cells of
// the search reach, so the work is the pairs within reach, not the product
// of the counts. Geometry only; nodes go in fixed blocks of BLOCK, each
// block's output in node order and the blocks joined in order, so the
// result is a function of the inputs alone whatever the thread count. Its own TU so that no
// existing kernel's codegen can move with it (momwire#1187).

namespace bend_bs2_2497 {

static const int64_t BLOCK = 256;

// the point TU's rule: the OpenMP default, capped by a positive request
static int resolve_threads(int n_threads) {
    int nt = 1;
#ifdef _OPENMP
    nt = omp_get_max_threads();
    if (n_threads > 0) nt = std::min(nt, n_threads);
#else
    (void)n_threads;
#endif
    return nt;
}

using arr_d = py::array_t<double, py::array::c_style | py::array::forcecast>;
using arr_i = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;

static inline double smoothstep(double x) {
    x = x < 0.0 ? 0.0 : (x > 1.0 ? 1.0 : x);
    return x * x * (3.0 - 2.0 * x);
}

// razor2p's region weight, the numpy `region_weight`'s formula term for term.
static inline double region_weight(double rho, double gap, double a, double r_rho, double r_gap,
                                   double r_taper, double r_gap_max) {
    if (!(gap < r_gap_max * a)) return 0.0;
    const double g = std::max(gap, r_gap * a);
    const double r_b = r_rho * a * std::pow(r_gap * a / g, r_taper);
    return smoothstep((2.0 * r_b - rho) / r_b);
}

struct Grid {
    double lo[3];
    double cell;
    int64_t dim[3];
    std::unordered_map<int64_t, std::vector<int64_t>> cells;

    int64_t key(int64_t i, int64_t j, int64_t k) const { return (i * dim[1] + j) * dim[2] + k; }
    void coords(const double *p, int64_t c[3]) const {
        for (int d = 0; d < 3; ++d) {
            int64_t v = (int64_t)std::floor((p[d] - lo[d]) / cell);
            c[d] = v < 0 ? 0 : (v >= dim[d] ? dim[d] - 1 : v);
        }
    }
};

static Grid make_grid(const double *mid, int64_t n, double cell) {
    Grid g;
    double hi[3];
    for (int d = 0; d < 3; ++d) {
        g.lo[d] = mid[d];
        hi[d] = mid[d];
    }
    for (int64_t s = 0; s < n; ++s)
        for (int d = 0; d < 3; ++d) {
            g.lo[d] = std::min(g.lo[d], mid[3 * s + d]);
            hi[d] = std::max(hi[d], mid[3 * s + d]);
        }
    g.cell = cell > 0.0 ? cell : 1.0;
    for (int d = 0; d < 3; ++d) {
        g.dim[d] = (int64_t)std::floor((hi[d] - g.lo[d]) / g.cell) + 1;
        if (g.dim[d] < 1) g.dim[d] = 1;
    }
    for (int64_t s = 0; s < n; ++s) {
        int64_t c[3];
        g.coords(mid + 3 * s, c);
        g.cells[g.key(c[0], c[1], c[2])].push_back(s);
    }
    return g;
}

// The segments whose midpoints are within `reach` of p, ascending.
static void near(const Grid &g, const double *mid, const double *p, double reach,
                 std::vector<int64_t> &out) {
    out.clear();
    int64_t c[3];
    // a point outside the grid's box still finds the cells it can reach
    double q[3];
    for (int d = 0; d < 3; ++d) q[d] = p[d];
    int64_t lo[3], hi[3];
    for (int d = 0; d < 3; ++d) {
        lo[d] = (int64_t)std::floor((q[d] - reach - g.lo[d]) / g.cell);
        hi[d] = (int64_t)std::floor((q[d] + reach - g.lo[d]) / g.cell);
        lo[d] = std::max<int64_t>(lo[d], 0);
        hi[d] = std::min<int64_t>(hi[d], g.dim[d] - 1);
        if (lo[d] > hi[d]) return;
    }
    (void)c;
    const double r2 = reach * reach;
    for (int64_t i = lo[0]; i <= hi[0]; ++i)
        for (int64_t j = lo[1]; j <= hi[1]; ++j)
            for (int64_t k = lo[2]; k <= hi[2]; ++k) {
                auto it = g.cells.find(g.key(i, j, k));
                if (it == g.cells.end()) continue;
                for (int64_t s : it->second) {
                    const double *m = mid + 3 * s;
                    const double dx = p[0] - m[0], dy = p[1] - m[1], dz = p[2] - m[2];
                    if (dx * dx + dy * dy + dz * dz <= r2) out.push_back(s);
                }
            }
    std::sort(out.begin(), out.end());
}

static py::tuple select_py(arr_d pts, arr_i node_seg, arr_d seg_l, arr_d seg_t, arr_d seg_h,
                           arr_d seg_a, arr_i labels, arr_i line, double r_rho, double r_gap,
                           double r_taper, double r_gap_max, int n_threads) {
    const int64_t P = node_seg.size(), N = seg_h.size();
    if (pts.size() != 3 * P || seg_l.size() != 3 * N || seg_t.size() != 3 * N ||
        seg_a.size() != N || labels.size() != N || line.size() != N)
        throw std::runtime_error("bend_bs2_select: inconsistent shapes");
    const double *X = pts.data(), *L = seg_l.data(), *T = seg_t.data(), *H = seg_h.data(),
                 *A = seg_a.data();
    const int64_t *O = node_seg.data(), *LB = labels.data(), *LN = line.data();
    std::vector<double> mid(3 * N);
    double reach = 0.0;
    for (int64_t s = 0; s < N; ++s) {
        for (int d = 0; d < 3; ++d) mid[3 * s + d] = L[3 * s + d] + 0.5 * H[s] * T[3 * s + d];
        reach = std::max(reach, 0.5 * H[s] + (r_gap_max + 2.0 * r_rho) * A[s]);
    }
    const int64_t n_blocks = (P + BLOCK - 1) / BLOCK;
    struct Out {
        std::vector<int64_t> po, pj;
        std::vector<double> z, r, w;
    };
    std::vector<Out> blocks((size_t)n_blocks);
    {
        py::gil_scoped_release release;
        Grid g = make_grid(mid.data(), N, reach);
        const int nt = resolve_threads(n_threads);
#pragma omp parallel num_threads(nt)
        {
            std::vector<int64_t> cand;
#pragma omp for schedule(dynamic, 1)
            for (int64_t bk = 0; bk < n_blocks; ++bk) {
                Out &ob = blocks[(size_t)bk];
                const int64_t n1 = std::min(P, (bk + 1) * BLOCK);
                for (int64_t n = bk * BLOCK; n < n1; ++n) {
                    const double *p = X + 3 * n;
                    near(g, mid.data(), p, reach, cand);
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
                        const double w =
                            region_weight(rho, gap, A[j], r_rho, r_gap, r_taper, r_gap_max);
                        if (!(w > 0.0)) continue;
                        ob.po.push_back(n);
                        ob.pj.push_back(j);
                        ob.z.push_back(z);
                        ob.r.push_back(rho);
                        ob.w.push_back(w);
                    }
                }
            }
        }
    }
    std::vector<int64_t> po, pj;
    std::vector<double> zo, ro, wo;
    for (const Out &ob : blocks) {
        po.insert(po.end(), ob.po.begin(), ob.po.end());
        pj.insert(pj.end(), ob.pj.begin(), ob.pj.end());
        zo.insert(zo.end(), ob.z.begin(), ob.z.end());
        ro.insert(ro.end(), ob.r.begin(), ob.r.end());
        wo.insert(wo.end(), ob.w.begin(), ob.w.end());
    }
    const py::ssize_t M = (py::ssize_t)po.size();
    arr_i a_po(M), a_pj(M);
    arr_d a_z(M), a_r(M), a_w(M);
    std::copy(po.begin(), po.end(), a_po.mutable_data());
    std::copy(pj.begin(), pj.end(), a_pj.mutable_data());
    std::copy(zo.begin(), zo.end(), a_z.mutable_data());
    std::copy(ro.begin(), ro.end(), a_r.mutable_data());
    std::copy(wo.begin(), wo.end(), a_w.mutable_data());
    return py::make_tuple(a_po, a_pj, a_z, a_r, a_w);
}

static arr_d inside_py(arr_d pts, arr_i node_seg, arr_d seg_l, arr_d seg_t, arr_d seg_h,
                       arr_d seg_a, arr_i labels, arr_i line, arr_i run_first, arr_d run_lo,
                       arr_d run_hi, int n_threads) {
    const int64_t P = node_seg.size(), N = seg_h.size();
    if (pts.size() != 3 * P || seg_l.size() != 3 * N || seg_t.size() != 3 * N ||
        seg_a.size() != N || labels.size() != N || line.size() != N ||
        run_lo.size() != run_first.size() || run_hi.size() != run_first.size())
        throw std::runtime_error("bend_bs2_inside: inconsistent shapes");
    const double *X = pts.data(), *L = seg_l.data(), *T = seg_t.data(), *H = seg_h.data(),
                 *A = seg_a.data(), *RL = run_lo.data(), *RH = run_hi.data();
    const int64_t *O = node_seg.data(), *LB = labels.data(), *LN = line.data(),
                  *RF = run_first.data();
    arr_d out(P);
    double *W = out.mutable_data();
    std::vector<double> mid(3 * N);
    double hmax = 0.0, amax = 0.0;
    for (int64_t s = 0; s < N; ++s) {
        for (int d = 0; d < 3; ++d) mid[3 * s + d] = L[3 * s + d] + 0.5 * H[s] * T[3 * s + d];
        hmax = std::max(hmax, H[s]);
        amax = std::max(amax, A[s]);
    }
    // the numpy reference's reach: a node inside a segment's side is within
    // h/2 + a0 + b of its midpoint
    const double reach = 0.5 * hmax + 3.0 * amax;
    {
        py::gil_scoped_release release;
        Grid g = make_grid(mid.data(), N, reach);
        const int nt = resolve_threads(n_threads);
#pragma omp parallel num_threads(nt)
        {
          std::vector<int64_t> cand;
#pragma omp for schedule(dynamic, BLOCK)
          for (int64_t n = 0; n < P; ++n) {
            const double *p = X + 3 * n;
            near(g, mid.data(), p, reach, cand);
            const int64_t so = O[n];
            double m = 1.0;
            for (int64_t j : cand) {
                if (LB[so] == LB[j] || LN[so] == LN[j]) continue;
                const int64_t r = RF[LN[j]];
                const double *l = L + 3 * r, *t = T + 3 * r;
                const double dx = p[0] - l[0], dy = p[1] - l[1], dz = p[2] - l[2];
                const double z = dx * t[0] + dy * t[1] + dz * t[2];
                const double px = dx - z * t[0], py_ = dy - z * t[1], pz = dz - z * t[2];
                const double rho = std::sqrt(px * px + py_ * py_ + pz * pz);
                const double a0 = A[so], b = A[j];
                const double depth = std::min(z - RL[LN[j]], RH[LN[j]] - z);
                const double v = 1.0 - smoothstep(depth / a0) * smoothstep((a0 + b - rho) / b);
                m = std::min(m, v);
            }
            W[n] = m;
          }
        }
    }
    return out;
}

using cd = std::complex<double>;
using arr_c = py::array_t<cd, py::array::c_style | py::array::forcecast>;
using arr_i8 = py::array_t<int8_t, py::array::c_style | py::array::forcecast>;

// Z += the off-edge Galerkin assembly of the plan's pairs
// (`_bend_exact_kernel_bs2.apply`, whose numpy reference this is):
// dJ[sp][p][q] = sum over the unordered segment pair's nodes of
// Wu[n][p] dN[q][n], into [q][p] where flip[n] (the node is on the pair's
// second segment), then for each (wing a of si, wing b of sj)
// v = cA td pa.dJ.pb + cP dpa.dJ.dpb, added at Z[m][n] AND at Z[n][m]: the
// correction is reciprocal by construction (momwire#2503; Wu carries the
// half). Single-threaded, in the plan's order: the sums are a function of
// the plan alone.
static void assemble_py(arr_i sp_inv, arr_i8 flip, arr_d Wu, arr_c dN, arr_i si, arr_i sj,
                        arr_d td, arr_i basis, arr_d Pw, arr_d dPw, cd cA, cd cP,
                        arr_i row_of, py::array_t<cd> Z) {
    const int64_t P = sp_inv.size(), S = si.size();
    if (Wu.ndim() != 2 || Wu.shape(0) != P) throw std::runtime_error("bend_bs2_assemble: Wu");
    if (flip.size() != P) throw std::runtime_error("bend_bs2_assemble: flip");
    const int64_t nd = Wu.shape(1);
    if (dN.ndim() != 2 || dN.shape(0) != nd || dN.shape(1) != P)
        throw std::runtime_error("bend_bs2_assemble: dN");
    if (sj.size() != S || td.size() != S) throw std::runtime_error("bend_bs2_assemble: pairs");
    if (basis.ndim() != 2 || Pw.ndim() != 3 || dPw.ndim() != 3 || Pw.shape(2) != nd)
        throw std::runtime_error("bend_bs2_assemble: wings");
    const int64_t E = basis.shape(1);
    if (Z.ndim() != 2) throw std::runtime_error("bend_bs2_assemble: Z must be 2-D");
    const int64_t *SI = sp_inv.data(), *I = si.data(), *J = sj.data(), *B = basis.data(),
                  *R = row_of.data();
    const int8_t *F = flip.data();
    const int64_t n_row_map = row_of.size();
    const double *W = Wu.data(), *T = td.data(), *PW = Pw.data(), *DP = dPw.data();
    const cd *DN = dN.data();
    auto z = Z.mutable_unchecked<2>();
    const int64_t zr = Z.shape(0), zc = Z.shape(1);
    std::vector<cd> dJ((size_t)S * nd * nd, cd(0.0, 0.0));
    {
        py::gil_scoped_release release;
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
                    if (row_m >= 0) z(row_m, col) += v;
                    if (row_n >= 0) z(row_n, m) += v;
                }
            }
        }
    }
}

}  // namespace bend_bs2_2497

void register_bend_bs2(py::module_ &m) {
    using namespace bend_bs2_2497;
    m.def("bend_bs2_select", &select_py,
          "The (node, source) pairs with a nonzero region weight, unowned: "
          "(po, pj, z, rho, w) in (node, source) order. momwire#2497.",
          py::arg("pts"), py::arg("node_seg"), py::arg("seg_l"), py::arg("seg_t"),
          py::arg("seg_h"), py::arg("seg_a"), py::arg("labels"), py::arg("line"),
          py::arg("region_rho"), py::arg("region_gap"), py::arg("region_taper"),
          py::arg("region_gap_max"), py::arg("n_threads") = 0);
    m.def("bend_bs2_inside", &inside_py,
          "Per node: 1 less its depth inside another straight run's side. momwire#2497.",
          py::arg("pts"), py::arg("node_seg"), py::arg("seg_l"), py::arg("seg_t"),
          py::arg("seg_h"), py::arg("seg_a"), py::arg("labels"), py::arg("line"),
          py::arg("run_first"), py::arg("run_lo"), py::arg("run_hi"), py::arg("n_threads") = 0);
    m.def("bend_bs2_assemble", &assemble_py,
          "Z += the off-edge Galerkin assembly of the bend plan's pairs, both "
          "orientations of each (row_of empty: identity). momwire#2497, #2503.",
          py::arg("sp_inv"), py::arg("flip"), py::arg("Wu"), py::arg("dN"), py::arg("si"), py::arg("sj"),
          py::arg("td"), py::arg("basis"), py::arg("Pw"), py::arg("dPw"), py::arg("cA"),
          py::arg("cP"), py::arg("row_of"), py::arg("Z"));
    m.attr("bend_bs2_2497") = true;
    // The reciprocal assembly's signature (`flip`), which the Python side checks.
    m.attr("bend_bs2_2503") = true;
}
