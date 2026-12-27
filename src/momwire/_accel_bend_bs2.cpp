#include "_accel_common.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <map>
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
// Candidates come from sparse grids of centres, each centre with its own
// search radius (`Search`), so the work is the pairs within each source's
// own reach, not the product of the counts. Geometry only; nodes go in fixed blocks of BLOCK, each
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

static Search make_search(const double *ctr, const double *rad, int64_t n) {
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
static void near(const Search &s, const double *p, std::vector<int64_t> &out) {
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

static py::tuple select_py(arr_d pts, arr_i node_seg, arr_d seg_l, arr_d seg_t, arr_d seg_h,
                           arr_d seg_a, arr_i labels, arr_i line, arr_d reach, double r_rho,
                           double r_gap, double r_taper, double r_gap_max, int n_threads) {
    const int64_t P = node_seg.size(), N = seg_h.size();
    if (pts.size() != 3 * P || seg_l.size() != 3 * N || seg_t.size() != 3 * N ||
        seg_a.size() != N || labels.size() != N || line.size() != N || reach.size() != N)
        throw std::runtime_error("bend_bs2_select: inconsistent shapes");
    const double *X = pts.data(), *L = seg_l.data(), *T = seg_t.data(), *H = seg_h.data(),
                 *A = seg_a.data();
    const int64_t *O = node_seg.data(), *LB = labels.data(), *LN = line.data();
    std::vector<double> mid(3 * N);
    for (int64_t s = 0; s < N; ++s)
        for (int d = 0; d < 3; ++d) mid[3 * s + d] = L[3 * s + d] + 0.5 * H[s] * T[3 * s + d];
    const int64_t n_blocks = (P + BLOCK - 1) / BLOCK;
    struct Out {
        std::vector<int64_t> po, pj;
        std::vector<double> z, r, w;
    };
    std::vector<Out> blocks((size_t)n_blocks);
    {
        py::gil_scoped_release release;
        // each source's own reach (`_bend_exact_kernel.search_reach`)
        const Search g = make_search(mid.data(), reach.data(), N);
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

// `_bend_exact_kernel_bs2.inside_weight`'s numpy reference, step for step:
// the runs near each node from their spans (`_run_spans`, each span's own
// reach), the (node, run) kept where the node is inside the run's extent and
// within a0 + b_run of its axis, then the least over the run's segments
// within `reach` (`inside_reach`) of the node.
static arr_d inside_py(arr_d pts, arr_i node_seg, arr_d seg_l, arr_d seg_t, arr_d seg_h,
                       arr_d seg_a, arr_i labels, arr_i line, arr_i run_first, arr_d run_lo,
                       arr_d run_hi, arr_d span_c, arr_d span_r, arr_i span_run, arr_d b_run,
                       arr_i line_ptr, arr_i by_line, double reach, int n_threads) {
    const int64_t P = node_seg.size(), N = seg_h.size(), R = run_first.size(),
                  S = span_r.size();
    if (pts.size() != 3 * P || seg_l.size() != 3 * N || seg_t.size() != 3 * N ||
        seg_a.size() != N || labels.size() != N || line.size() != N || run_lo.size() != R ||
        run_hi.size() != R || span_c.size() != 3 * S || span_run.size() != S ||
        b_run.size() != R || line_ptr.size() != R + 1 || by_line.size() != N)
        throw std::runtime_error("bend_bs2_inside: inconsistent shapes");
    const double *X = pts.data(), *L = seg_l.data(), *T = seg_t.data(), *H = seg_h.data(),
                 *A = seg_a.data(), *RL = run_lo.data(), *RH = run_hi.data(),
                 *BR = b_run.data();
    const int64_t *O = node_seg.data(), *LB = labels.data(), *LN = line.data(),
                  *RF = run_first.data(), *SR = span_run.data(), *LP = line_ptr.data(),
                  *BL = by_line.data();
    for (int64_t s = 0; s < S; ++s)
        if (SR[s] < 0 || SR[s] >= R) throw std::runtime_error("bend_bs2_inside: span run");
    arr_d out(P);
    double *W = out.mutable_data();
    std::vector<double> mid(3 * N);
    for (int64_t s = 0; s < N; ++s)
        for (int d = 0; d < 3; ++d) mid[3 * s + d] = L[3 * s + d] + 0.5 * H[s] * T[3 * s + d];
    const double r2 = reach * reach;
    {
        py::gil_scoped_release release;
        const Search g = make_search(span_c.data(), span_r.data(), S);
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
          py::arg("reach"), py::arg("region_rho"), py::arg("region_gap"), py::arg("region_taper"),
          py::arg("region_gap_max"), py::arg("n_threads") = 0);
    m.def("bend_bs2_inside", &inside_py,
          "Per node: 1 less its depth inside another straight run's side. momwire#2497.",
          py::arg("pts"), py::arg("node_seg"), py::arg("seg_l"), py::arg("seg_t"),
          py::arg("seg_h"), py::arg("seg_a"), py::arg("labels"), py::arg("line"),
          py::arg("run_first"), py::arg("run_lo"), py::arg("run_hi"), py::arg("span_c"),
          py::arg("span_r"), py::arg("span_run"), py::arg("b_run"), py::arg("line_ptr"),
          py::arg("by_line"), py::arg("reach"), py::arg("n_threads") = 0);
    m.def("bend_bs2_assemble", &assemble_py,
          "Z += the off-edge Galerkin assembly of the bend plan's pairs, both "
          "orientations of each (row_of empty: identity). momwire#2497, #2503.",
          py::arg("sp_inv"), py::arg("flip"), py::arg("Wu"), py::arg("dN"), py::arg("si"), py::arg("sj"),
          py::arg("td"), py::arg("basis"), py::arg("Pw"), py::arg("dPw"), py::arg("cA"),
          py::arg("cP"), py::arg("row_of"), py::arg("Z"));
    m.attr("bend_bs2_2497") = true;
    // The reciprocal assembly's signature (`flip`), which the Python side checks.
    m.attr("bend_bs2_2503") = true;
    // Per-source reaches (`reach`, the inside pass's spans), momwire#2508.
    m.attr("bend_bs2_2508") = true;
}
