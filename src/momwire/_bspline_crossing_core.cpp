// momwire#1517 step 4b-2: bs2's crossing serve in C++ -- see
// `_bspline_crossing_core.h`. Every step names the `_crossing_fill.py`
// function it replays.
#include "_bspline_crossing_core.h"

#include "_bspline_pair_reuse_core.h"  // `reuse::KEY_BITS`: the triple key's bits (momwire#2237)
#include "_cpu_count.h"
#include "_crossing_shared_inline.h"
#include "_crossing_split_inline.h"
#include "_fma_inline.h"
#include "_near_interface_core.h"
#include "_near_interface_eval.h"
#include "_plan_cache.h"
#include "_razor_front_core.h"  // `leggauss`: `_quadrature.leggauss`'s frozen table
#include "_somm_grid_core.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <limits>
#include <cmath>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace mw {
namespace bspline {

namespace {

// momwire#2237 step 1b (`_crossing_fill._ROUTES`' two_radius_main_shared /
// two_radius_main_twice, and the rows the shared main's restricted memo
// held): which way each two-radius pair took its above block's main
// sandwich. `g_share_two_radius_main` false is TEST-ONLY: the two
// evaluations, which the bit-identity gate compares against.
std::atomic<int64_t> g_main_shared{0}, g_main_twice{0}, g_rows_held{0};
std::atomic<bool> g_share_two_radius_main{true};

// momwire#2237 step 6 (`_crossing_fill._ROUTES`' keyed_main_splits /
// keyed_declined / far_aca_blocks / far_dense_blocks and
// `_TRIPLE_KEY_STATS`): what the keyed main sandwiches did, per process.
std::atomic<int64_t> g_keyed{0}, g_declined{0}, g_far_aca{0}, g_far_dense{0};
std::atomic<int64_t> g_k_calls{0}, g_k_asked{0}, g_k_distinct{0}, g_k_classes{0}, g_k_merged{0},
    g_k_evaluated{0}, g_k_sample_rows{0}, g_k_sample_classes{0};
// TEST-ONLY false: a `pair_reuse` fill without the keyed cross family, every
// `main_split` exact (`_crossing_fill._KEYED_CROSS`).
std::atomic<bool> g_keyed_cross{true};
// momwire#2320: far blocks a restricted fill skipped (no kept row reads them,
// and every point they could sample was settled in the table).
std::atomic<int64_t> g_far_skipped{0};
// momwire#2338: the restricted fill's settled checks asked of a block's
// whole extent first (`range_settled`). `g_range_settled` false (TEST-ONLY)
// asks every point, as before; the counters prove which ran: far blocks and
// direct specs the extent answered, and those it left to the points.
std::atomic<bool> g_range_settled{true};
std::atomic<int64_t> g_far_range_skipped{0}, g_far_point_checks{0}, g_direct_range_skipped{0},
    g_direct_unread{0}, g_range_hits{0};

// momwire#2380: the serve's bookkeeping. `g_split_plans` false (TEST-ONLY)
// takes no split plan from the store and stores none; `g_serve_team` false
// (TEST-ONLY) runs the shipped serial bookkeeping (the key planes copied
// whole per direct group, the sandwich spec by spec, the self completions'
// end sums on one thread). The counters prove which ran.
std::atomic<bool> g_split_plans{true}, g_serve_team{true};
std::atomic<int64_t> g_plan_hits{0}, g_plan_recorded{0}, g_plan_stored{0}, g_plan_evicted{0}, g_plan_oversize{0},
    g_plan_ineligible{0}, g_team_groups{0};

namespace cx = mw::crossing;
using cd = std::complex<double>;
using cx::Cluster;
using cx::Spec;
using cx::aca_partial;
using cx::admissible;
using cx::block_tree;
using cx::build_tree;
using cx::dense_beats_aca;
using cx::nodes_of;
using cx::row_weights_of;
using cx::runs_of;
using cx::self_completions;
using cx::support_rows_of;
using nec5::replay::np_cmul;
using nec5::replay::np_cdiv;

constexpr double PLANE_TOL = 1e-12;        // `_PLANE_TOL`
constexpr double CORNER_RTOL = 1e-10;      // `_CORNER_RTOL`
constexpr double SAME_NODE_RHO = 1e-9;     // `_SAME_NODE_RHO`
constexpr int NEAR_Q = 4;                  // `_NEAR_Q`
constexpr double NEAR_GROWTH = 4.0;        // `_NEAR_GROWTH`
constexpr int NEAR_PANEL = 4;              // `_NEAR_GX, _NEAR_GW = leggauss(4)`
constexpr size_t CLUSTER_LEAF = 3;         // `_CLUSTER_LEAF_SEGS`
constexpr double ADM_ETA = 1.0;            // `_ADM_ETA`
constexpr double ACA_COST_GUARD = 48.0;    // `_ACA_COST_GUARD`
constexpr double ACA_RULE_COST = 16.0;     // `_ACA_RULE_COST` (momwire#1595)
constexpr int64_t DENSE_FAR_MAX_PAIRS = 600000;  // `_DENSE_FAR_MAX_PAIRS`
constexpr int64_t PAIR_GROUP_BUDGET = 600000;  // `_pair_groups(budget_pairs=)`
constexpr double ENDS_TO_NODES_MB = 48.0;  // `_ends_to_nodes(budget_mb=)`
constexpr int64_t ENDS_TO_NODES_BYTES_PER_PAIR = 112;
// `_near_interface`'s walk constants (`_sommerfeld_below`'s): the corner's
constexpr double LAM_MULT = 8.0;
constexpr int ADAPT_DEPTH = 16;
constexpr double DETOUR = 2.0;
constexpr int GAUSS_N = 24;

struct Raise {
    [[noreturn]] static void raise(const std::string &m) { throw FrontNotPorted("crossing-refusal: " + m); }
};

// CPython's complex product and quotient
inline cd py_prod(cd a, cd b) {
    return cd(a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real());
}
inline cd py_quot(cd a, cd b) { return somm_core::py_quot(a, b); }
inline cd c_add(cd a, cd b) { return cd(a.real() + b.real(), a.imag() + b.imag()); }
inline cd c_sub(cd a, cd b) { return cd(a.real() - b.real(), a.imag() - b.imag()); }

// What the shared end terms read off the context.
struct XCtx {
    double gz = 0;
    cd c1;
};

// The team cap: MOMWIRE_THREADS clamped to the CPUs the affinity mask
// allows, else one per physical core in the mask (`_cpu_count.h`). The block's
// values do not depend on it (`team`: disjoint outputs, serial order each).
int physical_threads() { return mw::cpu::pool_threads(); }

// The team the bookkeeping loops below use: the team cap held to what
// OpenMP would give, as `cx::team` holds it. No loop the team runs calls
// BLAS, so numpy's OpenBLAS pool is never entered from inside one.
int team_threads() {
#if defined(_OPENMP)
    return std::max(1, std::min(physical_threads(), omp_get_max_threads()));
#else
    return 1;
#endif
}
// The self completions' team: one when `g_serve_team` is off, which selects
// the shipped serial code rather than a team of one.
int serve_team() { return g_serve_team.load() ? team_threads() : 1; }

// The first exception a team's iterations raised, by iteration order: an
// exception may not leave an OpenMP region, and the lowest iteration's is
// the one the serial loop would have raised.
struct TeamError {
    std::mutex mu;
    std::exception_ptr e;
    std::ptrdiff_t at = std::numeric_limits<std::ptrdiff_t>::max();
    void set(std::ptrdiff_t i) {
        std::lock_guard<std::mutex> lock(mu);
        if (i < at) {
            at = i;
            e = std::current_exception();
        }
    }
    void rethrow() const {
        if (e) std::rethrow_exception(e);
    }
};

// ---------------------------------------------------------------------------
// The axes (`axis_data` with the B-spline basis's samples)

// `axis_data(ctx, seg_idx)` at the near knobs (q 4, panels G4, growth 4),
// `_basis_samples` / `_end_values` over the polynomials.
cx::Axis axis_of(const Geometry &g, const Basis &b, const std::vector<int64_t> &seg_idx, double gz, double a_wire) {
    const int nd = b.degree + 1;
    cx::Axis ax;
    ax.n_basis = b.n_basis;
    std::vector<double> xg, wg, gx, gw;
    razor::leggauss(NEAR_Q, xg, wg);
    razor::leggauss(NEAR_PANEL, gx, gw);
    std::vector<double> u_phys;
    std::map<int64_t, std::pair<int64_t, int64_t>> runs;
    for (int64_t s : seg_idx) {
        const double *sl = &g.seg_l[3 * static_cast<size_t>(s)];
        const double *sr = &g.seg_r[3 * static_cast<size_t>(s)];
        const double h = g.h_per_seg[static_cast<size_t>(s)];
        const double *tang = &g.tangents[3 * static_cast<size_t>(s)];
        const bool touch_lo = std::fabs(sl[2] - gz) < PLANE_TOL;
        const bool touch_hi = std::fabs(sr[2] - gz) < PLANE_TOL;
        std::vector<double> u, w;
        const int64_t factor = g.near_factor.empty() ? 1 : g.near_factor[static_cast<size_t>(s)];
        if (touch_lo || touch_hi) {
            cx::graded_u(h, !touch_lo, a_wire, NEAR_GROWTH, gx, gw, u, w);
        } else if (factor > 1) {
            // momwire#2354 follow-up: a plain segment near the other medium
            // takes the field form's raised order (`near_plane_factor`)
            std::vector<double> xr, wr;
            razor::leggauss(NEAR_Q * factor, xr, wr);
            for (size_t k = 0; k < xr.size(); k++) {
                u.push_back(h * (0.5 * (xr[k] + 1.0)));
                w.push_back(0.5 * h * wr[k]);
            }
        } else {
            for (size_t k = 0; k < xg.size(); k++) {
                const double tq = 0.5 * (xg[k] + 1.0);
                u.push_back(h * tq);
                w.push_back(0.5 * h * wg[k]);
            }
        }
        runs[s] = {static_cast<int64_t>(ax.w.size()), static_cast<int64_t>(u.size())};
        for (size_t k = 0; k < u.size(); k++) {
            const double t = u[k] / h;
            for (int q = 0; q < 3; q++) ax.nodes.push_back(sl[q] + t * (sr[q] - sl[q]));
            for (int q = 0; q < 3; q++) ax.t.push_back(tang[q]);
            ax.w.push_back(w[k]);
            ax.segof.push_back(s);
            u_phys.push_back(u[k]);
        }
    }
    // `_basis_samples`: every live wing at its segment's nodes; `seg_rows`
    std::vector<std::tuple<int64_t, int64_t, double>> tf, tfd;
    for (int64_t m = 0; m < b.n_basis; m++)
        for (int a = 0; a < nd; a++) {
            const double *c = &b.polys[static_cast<size_t>((m * nd + a) * nd)];
            bool live = false;
            for (int p = 0; p < nd; p++) live = live || c[p] != 0.0;
            if (!live) continue;
            const int64_t seg = b.supp_seg[static_cast<size_t>(m * nd + a)];
            auto it = runs.find(seg);
            if (it == runs.end()) continue;
            for (int64_t k = 0; k < it->second.second; k++) {
                const int64_t node = it->second.first + k;
                const double u = u_phys[static_cast<size_t>(node)];
                double fv = 0.0, fdv = 0.0;
                for (int p = 0; p < nd; p++) {
                    // `_upow` on an array: 1, u, u * u, then libm's pow
                    const double up = p == 0 ? 1.0 : p == 1 ? u : p == 2 ? u * u : std::pow(u, double(p));
                    fv = fv + c[p] * up;
                    if (p >= 1) {
                        const int q = p - 1;
                        const double uq = q == 0 ? 1.0 : q == 1 ? u : q == 2 ? u * u : std::pow(u, double(q));
                        fdv = fdv + (static_cast<double>(p) * c[p]) * uq;
                    }
                }
                tf.emplace_back(m, node, fv);
                tfd.emplace_back(m, node, fdv);
            }
            ax.seg_rows[seg].push_back(m);
        }
    for (auto &kv : ax.seg_rows) {
        std::sort(kv.second.begin(), kv.second.end());
        kv.second.erase(std::unique(kv.second.begin(), kv.second.end()), kv.second.end());
    }
    const int64_t n_nodes = static_cast<int64_t>(ax.w.size());
    ax.F = cx::to_csr(b.n_basis, n_nodes, tf);
    ax.Fd = cx::to_csr(b.n_basis, n_nodes, tfd);
    // the signed wire-end table (`_end_values`: Python float powers)
    std::set<int64_t> on_axis(seg_idx.begin(), seg_idx.end());
    for (size_t w = 0; w < g.per_wire.size(); w++) {
        const int64_t first = g.seg_offsets[w], last = g.seg_offsets[w + 1] - 1;
        if (!on_axis.count(first)) continue;
        for (int pass = 0; pass < 2; pass++) {
            const int64_t gs = pass == 0 ? first : last;
            const double hh = g.h_per_seg[static_cast<size_t>(gs)];
            const double u = pass == 0 ? 0.0 : hh;
            cx::End e;
            e.sign = pass == 0 ? -1.0 : 1.0;
            for (int q = 0; q < 3; q++) {
                const double l = g.seg_l[3 * static_cast<size_t>(gs) + q], r = g.seg_r[3 * static_cast<size_t>(gs) + q];
                e.pt[q] = l + (u / hh) * (r - l);
            }
            e.fv.assign(static_cast<size_t>(b.n_basis), 0.0);
            for (int a = 0; a < nd; a++)
                for (int64_t m = 0; m < b.n_basis; m++) {
                    if (b.supp_seg[static_cast<size_t>(m * nd + a)] != gs) continue;
                    const double *c = &b.polys[static_cast<size_t>((m * nd + a) * nd)];
                    bool live = false;
                    for (int p = 0; p < nd; p++) live = live || c[p] != 0.0;
                    if (!live) continue;
                    double acc = 0.0;
                    for (int p = 0; p < nd; p++) {
                        // a Python float's `u ** p`: 1.0, u, then CPython's pow
                        const double up = p == 0 ? 1.0 : p == 1 ? u : std::pow(u, double(p));
                        acc = acc + c[p] * up;
                    }
                    e.fv[static_cast<size_t>(m)] += acc;
                }
            bool any = false;
            for (double v : e.fv) any = any || v != 0.0;
            if (any) ax.ends.push_back(std::move(e));
        }
    }
    return ax;
}

// The admissibility partition, the ACA, the row weights and the self
// completions are `_crossing_split_inline.h`'s (shared with the
// Sinusoidal-Galerkin crossing serve, momwire#1718 S11b).

// `_axis_segment_tree`: boxes are the segments' endpoint extents
std::vector<Cluster> segment_tree(const Geometry &g, const std::vector<int64_t> &seg_idx) {
    std::vector<double> lo(3 * seg_idx.size()), hi(3 * seg_idx.size());
    for (size_t k = 0; k < seg_idx.size(); k++)
        for (int q = 0; q < 3; q++) {
            const double l = g.seg_l[3 * static_cast<size_t>(seg_idx[k]) + q],
                         r = g.seg_r[3 * static_cast<size_t>(seg_idx[k]) + q];
            lo[3 * k + q] = std::min(l, r);
            hi[3 * k + q] = std::max(l, r);
        }
    std::vector<int64_t> all(seg_idx.size());
    std::iota(all.begin(), all.end(), 0);
    std::vector<Cluster> out;
    build_tree(out, all, lo, hi, CLUSTER_LEAF);
    return out;
}

// `_sandwich_dense(A, B, iA, iB, K, k2sq, out=t)`: the left products and the
// five-term combine over the spec's tables (memo indices `K`, row a * |iB| +
// b), added into t at (rA, rB).
void sandwich(const cx::Axis &A, const cx::Axis &B, const Spec &sp, const uint32_t *K,
              const std::vector<cd> &KU, const std::vector<cd> &KX, const std::vector<cd> &KW,
              const std::vector<cd> &KV, cx::Held &t) {
    const size_t nB = sp.iB.size();
    const std::vector<int64_t> rA = support_rows_of(A, sp.iA), rB = support_rows_of(B, sp.iB);
    std::vector<int64_t> pc(rB.size());
    for (size_t j = 0; j < rB.size(); j++) pc[j] = t.col_of(rB[j]);
    const std::array<cx::CSR, 4> P = row_weights_of(A, sp.iA, rA), Q = row_weights_of(B, sp.iB, rB);
    static const int qsel[6] = {0, 1, 2, 3, 2, 3};
    std::vector<cd> Lrow(6 * nB);
    for (size_t i = 0; i < rA.size(); i++) {
        const int64_t pr = t.row_of(rA[i]);
        std::fill(Lrow.begin(), Lrow.end(), cd(0.0, 0.0));
        cd *L[6];
        for (int m = 0; m < 6; m++) L[m] = &Lrow[static_cast<size_t>(m) * nB];
        for (int pm = 0; pm < 3; pm++) {
            const cx::CSR &M = P[static_cast<size_t>(pm)];
            for (int64_t jj = M.indptr[i]; jj < M.indptr[i + 1]; jj++) {
                const double a = M.data[static_cast<size_t>(jj)];
                const uint32_t *kx = &K[static_cast<size_t>(M.indices[static_cast<size_t>(jj)]) * nB];
                if (pm < 2) {
                    cx::axpy_gather(L[pm], KU.data(), kx, a, nB);
                } else {
                    cx::axpy_gather(L[2], KX.data(), kx, a, nB);
                    cx::axpy_gather(L[3], KW.data(), kx, a, nB);
                }
            }
        }
        const cx::CSR &M = P[3];
        for (int64_t jj = M.indptr[i]; jj < M.indptr[i + 1]; jj++) {
            const double a = M.data[static_cast<size_t>(jj)];
            const uint32_t *kx = &K[static_cast<size_t>(M.indices[static_cast<size_t>(jj)]) * nB];
            cx::axpy_gather(L[4], KW.data(), kx, a, nB);
            cx::axpy_gather(L[5], KV.data(), kx, a, nB);
        }
        for (size_t j = 0; j < rB.size(); j++) {
            double tr[6], ti[6];
            for (int m = 0; m < 6; m++) {
                const cx::CSR &Mq = Q[static_cast<size_t>(qsel[m])];
                cx::csr_row_dot(Mq.indices.data(), Mq.data.data(), Mq.indptr[j], Mq.indptr[j + 1],
                                reinterpret_cast<const double *>(L[m]), tr[m], ti[m]);
            }
            const cd v(((((tr[0] + tr[1]) + tr[2]) + tr[3]) + tr[4]) - tr[5],
                       ((((ti[0] + ti[1]) + ti[2]) + ti[3]) + ti[4]) - ti[5]);
            cd &e = t.at(pr, pc[j]);
            e = c_add(e, v);
        }
    }
}

// The four key planes the direct sandwiches gather from (`key_plane` of U,
// V, W and k2 V + dzpW), grown with the memo. A memo only appends, and a
// value never changes once it lands, so the entries already held are the
// ones `key_plane` would copy again: each group copies only the values its
// table call added (momwire#2380), each entry by the same expression.
struct Planes {
    std::vector<cd> U, V, W, X;
    void grow(const ni_eval::Memo &memo, double k2sq, int nt) {
        const size_t old = U.size(), now = memo.size();
        if (now <= old) return;
        for (std::vector<cd> *p : {&U, &V, &W, &X}) p->resize(now);
        const std::ptrdiff_t lo = static_cast<std::ptrdiff_t>(old), hi = static_cast<std::ptrdiff_t>(now);
#if defined(_OPENMP)
        if (now - old < 4096) nt = 1;
        #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
#else
        (void)nt;
#endif
        for (std::ptrdiff_t j = lo; j < hi; j++) {
            const ni_eval::Six &s = memo.at(static_cast<uint32_t>(j));
            const cd v = s[static_cast<size_t>(cx::K_V)], d = s[static_cast<size_t>(cx::K_DZPW)];
            U[static_cast<size_t>(j)] = s[static_cast<size_t>(cx::K_U)];
            V[static_cast<size_t>(j)] = v;
            W[static_cast<size_t>(j)] = s[static_cast<size_t>(cx::K_W)];
            X[static_cast<size_t>(j)] = cd(k2sq * v.real() + d.real(), k2sq * v.imag() + d.imag());
        }
    }
};

// `sandwich` over a direct group's specs [start, stop), split by output row
// of t (momwire#2380). Within a spec each row of t is one row of rA (rA is a
// set) and each column one of rB, so an entry of t takes at most one term
// per spec; a row's specs run in spec order, so every entry takes its terms
// in the order the spec-by-spec loop adds them, and each term is that loop's
// left product and dot, element for element. Rows of t are disjoint between
// threads. The per-spec weights (`row_weights_of`) are read-only once built.
void sandwiches(const cx::Axis &A, const cx::Axis &B, const cx::Axis &Ac, const cx::Axis &Bc,
                const std::vector<Spec> &direct, size_t start, size_t stop, const uint32_t *K, const Planes &pl,
                cx::Held &t, int nt) {
    struct Side {
        std::vector<int64_t> pr, pc;
        std::array<cx::CSR, 4> P, Q;
        size_t off = 0, nB = 0;
    };
    const size_t ns = stop - start;
    std::vector<Side> sd(ns);
    size_t off = 0, nb_max = 0;
    for (size_t q = 0; q < ns; q++) {
        const Spec &sp = direct[start + q];
        sd[q].off = off;
        sd[q].nB = sp.iB.size();
        nb_max = std::max(nb_max, sp.iB.size());
        off += sp.iA.size() * sp.iB.size();
    }
#if defined(_OPENMP)
    if (off < 4096) nt = 1;
#endif
    TeamError err;
    const std::ptrdiff_t nsp = static_cast<std::ptrdiff_t>(ns);
#if defined(_OPENMP)
    #pragma omp parallel for schedule(dynamic) num_threads(nt) if (nt > 1)
#endif
    for (std::ptrdiff_t q = 0; q < nsp; q++) {
        try {
            const Spec &sp = direct[start + static_cast<size_t>(q)];
            const cx::Axis &SA = sp.coarse ? Ac : A, &SB = sp.coarse ? Bc : B;
            Side &s = sd[static_cast<size_t>(q)];
            const std::vector<int64_t> rA = support_rows_of(SA, sp.iA), rB = support_rows_of(SB, sp.iB);
            s.pc.resize(rB.size());
            for (size_t j = 0; j < rB.size(); j++) s.pc[j] = t.col_of(rB[j]);
            s.P = row_weights_of(SA, sp.iA, rA);
            s.Q = row_weights_of(SB, sp.iB, rB);
            s.pr.resize(rA.size());
            for (size_t i = 0; i < rA.size(); i++) s.pr[i] = t.row_of(rA[i]);
        } catch (...) {
            err.set(q);
        }
    }
    err.rethrow();
    // per row of t its (spec, row of rA) pairs, specs ascending (a counting sort)
    const size_t nr = t.rows.size();
    std::vector<size_t> at(nr + 1, 0);
    for (const Side &s : sd)
        for (int64_t p : s.pr) at[static_cast<size_t>(p) + 1]++;
    for (size_t r = 0; r < nr; r++) at[r + 1] += at[r];
    std::vector<std::pair<uint32_t, uint32_t>> work(at[nr]);
    {
        std::vector<size_t> fill(at.begin(), at.end() - 1);
        for (size_t q = 0; q < ns; q++)
            for (size_t i = 0; i < sd[q].pr.size(); i++)
                work[fill[static_cast<size_t>(sd[q].pr[i])]++] = {static_cast<uint32_t>(q), static_cast<uint32_t>(i)};
    }
    std::vector<int64_t> live;
    for (size_t r = 0; r < nr; r++)
        if (at[r + 1] > at[r]) live.push_back(static_cast<int64_t>(r));
    static const int qsel[6] = {0, 1, 2, 3, 2, 3};
    const std::ptrdiff_t nl = static_cast<std::ptrdiff_t>(live.size());
#if defined(_OPENMP)
    #pragma omp parallel num_threads(nt) if (nt > 1)
#endif
    {
        std::vector<cd> Lrow(6 * nb_max);
#if defined(_OPENMP)
        #pragma omp for schedule(dynamic)
#endif
        for (std::ptrdiff_t u = 0; u < nl; u++) {
            const int64_t pr = live[static_cast<size_t>(u)];
            for (size_t w = at[static_cast<size_t>(pr)]; w < at[static_cast<size_t>(pr) + 1]; w++) {
                const Side &s = sd[work[w].first];
                const size_t i = work[w].second, nB = s.nB;
                const uint32_t *Ks = K + s.off;
                std::fill(Lrow.begin(), Lrow.begin() + static_cast<std::ptrdiff_t>(6 * nB), cd(0.0, 0.0));
                cd *L[6];
                for (int m = 0; m < 6; m++) L[m] = &Lrow[static_cast<size_t>(m) * nB];
                for (int pm = 0; pm < 3; pm++) {
                    const cx::CSR &M = s.P[static_cast<size_t>(pm)];
                    for (int64_t jj = M.indptr[i]; jj < M.indptr[i + 1]; jj++) {
                        const double a = M.data[static_cast<size_t>(jj)];
                        const uint32_t *kx = &Ks[static_cast<size_t>(M.indices[static_cast<size_t>(jj)]) * nB];
                        if (pm < 2) {
                            cx::axpy_gather(L[pm], pl.U.data(), kx, a, nB);
                        } else {
                            cx::axpy_gather(L[2], pl.X.data(), kx, a, nB);
                            cx::axpy_gather(L[3], pl.W.data(), kx, a, nB);
                        }
                    }
                }
                const cx::CSR &M = s.P[3];
                for (int64_t jj = M.indptr[i]; jj < M.indptr[i + 1]; jj++) {
                    const double a = M.data[static_cast<size_t>(jj)];
                    const uint32_t *kx = &Ks[static_cast<size_t>(M.indices[static_cast<size_t>(jj)]) * nB];
                    cx::axpy_gather(L[4], pl.W.data(), kx, a, nB);
                    cx::axpy_gather(L[5], pl.V.data(), kx, a, nB);
                }
                for (size_t j = 0; j < s.pc.size(); j++) {
                    double tr[6], ti[6];
                    for (int m = 0; m < 6; m++) {
                        const cx::CSR &Mq = s.Q[static_cast<size_t>(qsel[m])];
                        cx::csr_row_dot(Mq.indices.data(), Mq.data.data(), Mq.indptr[j], Mq.indptr[j + 1],
                                        reinterpret_cast<const double *>(L[m]), tr[m], ti[m]);
                    }
                    const cd v(((((tr[0] + tr[1]) + tr[2]) + tr[3]) + tr[4]) - tr[5],
                               ((((ti[0] + ti[1]) + ti[2]) + ti[3]) + ti[4]) - ti[5]);
                    cd &e = t.at(pr, s.pc[j]);
                    e = c_add(e, v);
                }
            }
        }
    }
    g_team_groups++;
}

// `sandwich` for a restricted fill (momwire#2320): an entry (i, j) is formed
// only where row i or column j is kept, each with the square fill's sums --
// a kept row's left product over every column, any other row's over the
// columns a kept column's samples read (`kB`, per node of B), each element
// the same one product and one sum. `K` holds the indices of the points
// those entries read (`table_index_kept`).
void sandwich_kept(const cx::Axis &A, const cx::Axis &B, const Spec &sp, const uint32_t *K,
                   const std::vector<cd> &KU, const std::vector<cd> &KX, const std::vector<cd> &KW,
                   const std::vector<cd> &KV, cx::Held &t, const cx::Keep &keep, const std::vector<char> &kB) {
    const size_t nB = sp.iB.size();
    const std::vector<int64_t> rA = support_rows_of(A, sp.iA), rB = support_rows_of(B, sp.iB);
    bool any_col = false;
    for (int64_t r : rB) any_col = any_col || keep[static_cast<size_t>(r)];
    std::vector<size_t> bpos;
    for (size_t j = 0; j < nB; j++)
        if (kB[static_cast<size_t>(sp.iB[j])]) bpos.push_back(j);
    std::vector<int64_t> pc(rB.size());
    for (size_t j = 0; j < rB.size(); j++) pc[j] = t.col_of(rB[j]);
    const std::array<cx::CSR, 4> P = row_weights_of(A, sp.iA, rA), Q = row_weights_of(B, sp.iB, rB);
    static const int qsel[6] = {0, 1, 2, 3, 2, 3};
    std::vector<cd> Lrow(6 * nB);
    // `axpy_gather` on the columns `bpos` alone: each element's arithmetic
    auto gather = [&](cd *y, const std::vector<cd> &tab, const uint32_t *ix, double a, bool full) {
        if (full) {
            cx::axpy_gather(y, tab.data(), ix, a, nB);
            return;
        }
        double *yd = reinterpret_cast<double *>(y);
        const double *td = reinterpret_cast<const double *>(tab.data());
        for (size_t cc : bpos) {
            const size_t k = 2 * static_cast<size_t>(ix[cc]);
            yd[2 * cc] = yd[2 * cc] + a * td[k];
            yd[2 * cc + 1] = yd[2 * cc + 1] + a * td[k + 1];
        }
    };
    for (size_t i = 0; i < rA.size(); i++) {
        const bool full = keep[static_cast<size_t>(rA[i])] != 0;
        if (!full && !any_col) continue;
        const int64_t pr = t.row_of(rA[i]);
        std::fill(Lrow.begin(), Lrow.end(), cd(0.0, 0.0));
        cd *L[6];
        for (int m = 0; m < 6; m++) L[m] = &Lrow[static_cast<size_t>(m) * nB];
        for (int pm = 0; pm < 3; pm++) {
            const cx::CSR &M = P[static_cast<size_t>(pm)];
            for (int64_t jj = M.indptr[i]; jj < M.indptr[i + 1]; jj++) {
                const double a = M.data[static_cast<size_t>(jj)];
                const uint32_t *kx = &K[static_cast<size_t>(M.indices[static_cast<size_t>(jj)]) * nB];
                if (pm < 2) {
                    gather(L[pm], KU, kx, a, full);
                } else {
                    gather(L[2], KX, kx, a, full);
                    gather(L[3], KW, kx, a, full);
                }
            }
        }
        const cx::CSR &M = P[3];
        for (int64_t jj = M.indptr[i]; jj < M.indptr[i + 1]; jj++) {
            const double a = M.data[static_cast<size_t>(jj)];
            const uint32_t *kx = &K[static_cast<size_t>(M.indices[static_cast<size_t>(jj)]) * nB];
            gather(L[4], KW, kx, a, full);
            gather(L[5], KV, kx, a, full);
        }
        for (size_t j = 0; j < rB.size(); j++) {
            if (!full && !keep[static_cast<size_t>(rB[j])]) continue;
            double tr[6], ti[6];
            for (int m = 0; m < 6; m++) {
                const cx::CSR &Mq = Q[static_cast<size_t>(qsel[m])];
                cx::csr_row_dot(Mq.indices.data(), Mq.data.data(), Mq.indptr[j], Mq.indptr[j + 1],
                                reinterpret_cast<const double *>(L[m]), tr[m], ti[m]);
            }
            const cd v(((((tr[0] + tr[1]) + tr[2]) + tr[3]) + tr[4]) - tr[5],
                       ((((ti[0] + ti[1]) + ti[2]) + ti[3]) + ti[4]) - ti[5]);
            cd &e = t.at(pr, pc[j]);
            e = c_add(e, v);
        }
    }
}

bool tree_settled(const ni_eval::CrossingCheb &cheb, const cx::Axis &A, const std::vector<int64_t> &iA,
                  const cx::Axis &B, const std::vector<int64_t> &iB, double gz, double a_wire);

// `direct_groups` for a restricted fill (momwire#2320): the same groups and
// the same points, every one handed the table (`table_index_kept`), and the
// memo asked only those a kept entry reads -- a point whose A node or B node
// a kept row's support reads (`nodes_kept`).
template <class F>
void direct_groups_kept(cx::BlockEval &be, const std::vector<Spec> &direct, const cx::Axis &A, const cx::Axis &B,
                        const cx::Axis &Ac, const cx::Axis &Bc, const std::vector<char> &kA,
                        const std::vector<char> &kB, const std::vector<char> &kAc, const std::vector<char> &kBc,
                        double gz, double a_wire, int64_t budget, F &&group) {
    size_t start = 0;
    while (start < direct.size()) {
        size_t stop = start;
        int64_t run = 0;
        while (stop < direct.size()) {
            const int64_t n = static_cast<int64_t>(direct[stop].iA.size() * direct[stop].iB.size());
            if (run && run + n > budget) break;
            run += n;
            stop++;
        }
        // the group's points, spec after spec, row a * |iB| + b: each spec
        // at its offset, so any team forms the serial order's arrays
        std::vector<size_t> at(stop - start + 1, 0);
        for (size_t k = start; k < stop; k++) at[k - start + 1] = at[k - start] + direct[k].iA.size() * direct[k].iB.size();
        std::vector<double> re(at.back()), z(at.back()), zp(at.back());
        std::vector<char> sel(at.back()), pre(at.back(), 1);
        const std::ptrdiff_t ns = static_cast<std::ptrdiff_t>(stop - start);
        const int nt = cx::team(be, at.back());
        std::atomic<int64_t> unread{0}, skipped{0};
#if defined(_OPENMP)
        #pragma omp parallel for schedule(dynamic) num_threads(nt) if (nt > 1)
#else
        (void)nt;
#endif
        for (std::ptrdiff_t q = 0; q < ns; q++) {
            const Spec &sp = direct[start + static_cast<size_t>(q)];
            const cx::Axis &SA = sp.coarse ? Ac : A, &SB = sp.coarse ? Bc : B;
            const std::vector<char> &ka = sp.coarse ? kAc : kA, &kb = sp.coarse ? kBc : kB;
            size_t i = at[static_cast<size_t>(q)];
            // momwire#2338: a spec no kept entry reads (no kept node on either
            // side) hands the table its points only to build what they need;
            // when its extent is settled they need nothing, and are not formed.
            bool kept = false;
            for (int64_t ia : sp.iA) kept = kept || ka[static_cast<size_t>(ia)];
            for (int64_t ib : sp.iB) kept = kept || kb[static_cast<size_t>(ib)];
            if (!kept) {
                unread++;
                if (g_range_settled.load(std::memory_order_relaxed) &&
                    tree_settled(*be.memo.cheb, SA, sp.iA, SB, sp.iB, gz, a_wire)) {
                    skipped++;
                    const size_t e = at[static_cast<size_t>(q) + 1];
                    std::fill(sel.begin() + static_cast<std::ptrdiff_t>(i), sel.begin() + static_cast<std::ptrdiff_t>(e), 0);
                    std::fill(pre.begin() + static_cast<std::ptrdiff_t>(i), pre.begin() + static_cast<std::ptrdiff_t>(e), 0);
                    continue;
                }
            }
            for (int64_t ia : sp.iA)
                for (int64_t ib : sp.iB) {
                    const double *pa = &SA.nodes[3 * static_cast<size_t>(ia)];
                    const double *pb = &SB.nodes[3 * static_cast<size_t>(ib)];
                    const double rho = std::hypot(pa[0] - pb[0], pa[1] - pb[1]);
                    re[i] = std::hypot(rho, a_wire);
                    z[i] = pa[2] - gz;
                    zp[i] = pb[2] - gz;
                    sel[i] = ka[static_cast<size_t>(ia)] || kb[static_cast<size_t>(ib)];
                    i++;
                }
        }
        g_direct_unread += unread.load();
        g_direct_range_skipped += skipped.load();
        std::vector<uint32_t> K;
        cx::table_index_kept(be, re, z, zp, nullptr, sel, K, skipped.load() > 0 ? &pre : nullptr);
        group(start, stop, K);
        start = stop;
    }
}

// momwire#2338: whether every point (hypot(rho, a_wire), z - gz, z' - gz) of
// the nodes ia[0:na] on A against ib[0:nb] on B -- the points
// `aca_factors`, `direct_groups` and `block_settled` form for a spec -- is
// settled in the table, asked of a box bounding them
// (`CrossingCheb::settled_range`): true only when it is certain. Each
// coordinate's bounds come from the two sets' extents by the points' own
// operations (a correctly rounded difference is monotone in its operands),
// and the rho bounds are widened by 1e-12 relative, past any rounding of the
// two hypots. O(na + nb) plus at most `budget` candidate boxes.
bool range_settled(const ni_eval::CrossingCheb &cheb, const cx::Axis &A, const int64_t *ia, size_t na,
                   const cx::Axis &B, const int64_t *ib, size_t nb, double gz, double a_wire, size_t budget) {
    double alo[3], ahi[3], blo[3], bhi[3];
    for (int q = 0; q < 3; q++) {
        alo[q] = blo[q] = std::numeric_limits<double>::infinity();
        ahi[q] = bhi[q] = -std::numeric_limits<double>::infinity();
    }
    for (size_t k = 0; k < na; k++)
        for (int q = 0; q < 3; q++) {
            const double v = A.nodes[3 * static_cast<size_t>(ia[k]) + q];
            alo[q] = std::min(alo[q], v);
            ahi[q] = std::max(ahi[q], v);
        }
    for (size_t k = 0; k < nb; k++)
        for (int q = 0; q < 3; q++) {
            const double v = B.nodes[3 * static_cast<size_t>(ib[k]) + q];
            blo[q] = std::min(blo[q], v);
            bhi[q] = std::max(bhi[q], v);
        }
    double dlo[2], dhi[2];
    for (int q = 0; q < 2; q++) {
        dlo[q] = std::max(0.0, std::max(alo[q] - bhi[q], blo[q] - ahi[q]));
        dhi[q] = std::max(std::fabs(ahi[q] - blo[q]), std::fabs(bhi[q] - alo[q]));
    }
    const double lo[3] = {std::hypot(std::hypot(dlo[0], dlo[1]), a_wire) * (1.0 - 1e-12), alo[2] - gz, blo[2] - gz};
    const double hi[3] = {std::hypot(std::hypot(dhi[0], dhi[1]), a_wire) * (1.0 + 1e-12), ahi[2] - gz, bhi[2] - gz};
    return cheb.settled_range(lo, hi, budget);
}

// A sub-block at or under this many points is asked point by point.
constexpr size_t TREE_LEAF_POINTS = 256;

// `block_settled`'s answer for ia[0:na] x ib[0:nb], to the bit: a sub-block
// whose bounding box is settled (`range_settled`) is settled whole, a small
// one is asked point by point (`CrossingCheb::settled`, the reference's own
// test), and any other is halved on its longer side -- runs of consecutive
// node indices, so the halves tighten along the wires -- until one of those
// answers. True only when every point is settled; false at the first point
// that is not. `hits` counts the boxes that answered.
bool tree_settled_span(const ni_eval::CrossingCheb &cheb, const cx::Axis &A, const int64_t *ia, size_t na,
                       const cx::Axis &B, const int64_t *ib, size_t nb, double gz, double a_wire, int64_t &hits) {
    if (na == 0 || nb == 0) return true;
    if (na * nb <= TREE_LEAF_POINTS) {
        std::vector<double> re(nb), z(nb), zp(nb);
        for (size_t j = 0; j < nb; j++) zp[j] = B.nodes[3 * static_cast<size_t>(ib[j]) + 2] - gz;
        for (size_t i = 0; i < na; i++) {
            const double *pa = &A.nodes[3 * static_cast<size_t>(ia[i])];
            for (size_t j = 0; j < nb; j++) {
                const double *pb = &B.nodes[3 * static_cast<size_t>(ib[j])];
                re[j] = std::hypot(std::hypot(pa[0] - pb[0], pa[1] - pb[1]), a_wire);
                z[j] = pa[2] - gz;
            }
            if (!cheb.settled(re.data(), z.data(), zp.data(), nb)) return false;
        }
        return true;
    }
    if (range_settled(cheb, A, ia, na, B, ib, nb, gz, a_wire, std::max<size_t>(64, na * nb / 16))) {
        hits++;
        return true;
    }
    if (na >= nb) {
        const size_t h = na / 2;
        return tree_settled_span(cheb, A, ia, h, B, ib, nb, gz, a_wire, hits) &&
               tree_settled_span(cheb, A, ia + h, na - h, B, ib, nb, gz, a_wire, hits);
    }
    const size_t h = nb / 2;
    return tree_settled_span(cheb, A, ia, na, B, ib, h, gz, a_wire, hits) &&
           tree_settled_span(cheb, A, ia, na, B, ib + h, nb - h, gz, a_wire, hits);
}

bool tree_settled(const ni_eval::CrossingCheb &cheb, const cx::Axis &A, const std::vector<int64_t> &iA,
                  const cx::Axis &B, const std::vector<int64_t> &iB, double gz, double a_wire) {
    int64_t hits = 0;
    const bool out = tree_settled_span(cheb, A, iA.data(), iA.size(), B, iB.data(), iB.size(), gz, a_wire, hits);
    g_range_hits += hits;
    return out;
}

// One far block (`_main_split`'s ACA branch): per kernel a low-rank
// factorisation over the block's designed rows / columns (sampled once,
// through the fill's memo, cached across the four kernels), then the
// seven terms `P_i @ U_f @ V_f @ Q_j.T` added into t at (rA, rB).
// Whether every point of block `sp` (its whole (m, n) set, as `aca_factors`
// forms each sample) is settled in the table (`CrossingCheb::settled`): then
// no subset of them the factorisation could ask builds anything.
bool block_settled(const ni_eval::CrossingCheb &cheb, const cx::Axis &A, const cx::Axis &B, const Spec &sp,
                   double gz, double a_wire, int n_threads) {
    const size_t n = sp.iB.size();
    std::vector<double> zp(n);
    for (size_t j = 0; j < n; j++) zp[j] = B.nodes[3 * static_cast<size_t>(sp.iB[j]) + 2] - gz;
    const std::ptrdiff_t m = static_cast<std::ptrdiff_t>(sp.iA.size());
    std::atomic<bool> all{true};
#if defined(_OPENMP)
    int nt = std::max(1, std::min(omp_get_max_threads(), n_threads > 0 ? n_threads : omp_get_max_threads()));
    if (static_cast<size_t>(m) * n < 4096) nt = 1;
    #pragma omp parallel num_threads(nt) if (nt > 1)
#else
    (void)n_threads;
#endif
    {
        std::vector<double> re(n), z(n);
#if defined(_OPENMP)
        #pragma omp for schedule(static)
#endif
        for (std::ptrdiff_t i = 0; i < m; i++) {
            if (!all.load(std::memory_order_relaxed)) continue;
            const double *pa = &A.nodes[3 * static_cast<size_t>(sp.iA[static_cast<size_t>(i)])];
            for (size_t j = 0; j < n; j++) {
                const double *pb = &B.nodes[3 * static_cast<size_t>(sp.iB[j])];
                re[j] = std::hypot(std::hypot(pa[0] - pb[0], pa[1] - pb[1]), a_wire);
                z[j] = pa[2] - gz;
            }
            if (!cheb.settled(re.data(), z.data(), zp.data(), n)) all.store(false, std::memory_order_relaxed);
        }
    }
    return all.load();
}

// `keep` (momwire#2320, a restricted fill): a block a kept row or column
// reads is factored and formed whole, as the square fill forms it. Any other
// block is still factored -- its samples are table calls of the square fill,
// and what a call builds decides later calls' bits (`CrossingCheb::preload`)
// -- unless every point it could sample is already settled in the table,
// when no sample of it could build anything and it is skipped.
void far_block(const nec5::NumpyLinalg &np, const cx::Axis &A, const cx::Axis &B, const Spec &sp, cx::BlockEval &be,
               double gz, double a_wire, double k2sq, cx::Held &t, const cx::Keep *keep = nullptr) {
    const int64_t n = static_cast<int64_t>(sp.iB.size());
    const std::vector<int64_t> rA = support_rows_of(A, sp.iA), rB = support_rows_of(B, sp.iB);
    bool read = true;
    if (keep != nullptr) {
        read = false;
        for (const std::vector<int64_t> *rr : {&rA, &rB})
            for (int64_t r : *rr) read = read || (*keep)[static_cast<size_t>(r)];
        if (!read) {
            // momwire#2338: the same answer, asked of the block's extent
            // first (`tree_settled`); `g_range_settled` off asks every point
            const bool tree = g_range_settled.load(std::memory_order_relaxed);
            if (tree ? tree_settled(*be.memo.cheb, A, sp.iA, B, sp.iB, gz, a_wire)
                     : block_settled(*be.memo.cheb, A, B, sp, gz, a_wire, be.ev.n_threads)) {
                g_far_skipped++;
                if (tree) g_far_range_skipped++;
                return;
            }
            g_far_point_checks++;
        }
    }
    // Uf (m, r) and Vf (r, n), C order, per kernel
    std::array<std::vector<cd>, 4> Uf, Vf;
    std::array<int64_t, 4> rk{};
    cx::aca_factors(np, A, B, sp, be, gz, a_wire, Uf, Vf, rk);
    if (!read) return;
    const std::array<cx::CSR, 4> Pw = row_weights_of(A, sp.iA, rA), Qw = row_weights_of(B, sp.iB, rB);
    const int64_t nrA = static_cast<int64_t>(rA.size()), nrB = static_cast<int64_t>(rB.size());
    std::vector<int64_t> pr(rA.size()), pc(rB.size());
    for (size_t i = 0; i < rA.size(); i++) pr[i] = t.row_of(rA[i]);
    for (size_t j = 0; j < rB.size(); j++) pc[j] = t.col_of(rB[j]);
    std::map<std::pair<int, int>, std::vector<cd>> PU, VQ;  // VQ held as (|rB|, r): its transpose
    auto lr = [&](int pi, int q, int qi) {
        const int64_t r = rk[static_cast<size_t>(q)];
        auto pk = std::make_pair(pi, q);
        if (!PU.count(pk)) {
            // `Pw[pi] @ Uf`: scipy's csr_matvecs, the data promoted to complex
            std::vector<cd> y(static_cast<size_t>(nrA * r), cd(0.0, 0.0));
            const cx::CSR &M = Pw[static_cast<size_t>(pi)];
            for (int64_t i = 0; i < nrA; i++)
                for (int64_t jj = M.indptr[static_cast<size_t>(i)]; jj < M.indptr[static_cast<size_t>(i) + 1]; jj++) {
                    const double d = M.data[static_cast<size_t>(jj)];
                    const cd *x = &Uf[static_cast<size_t>(q)][static_cast<size_t>(M.indices[static_cast<size_t>(jj)] * r)];
                    for (int64_t k = 0; k < r; k++) {
                        cd &e = y[static_cast<size_t>(i * r + k)];
                        e = cd(e.real() + d * x[k].real(), e.imag() + d * x[k].imag());
                    }
                }
            PU[pk] = std::move(y);
        }
        auto vk = std::make_pair(q, qi);
        if (!VQ.count(vk)) {
            // `Vf @ Qw[qi].T` = (Qw[qi] @ Vf.T).T
            std::vector<cd> y(static_cast<size_t>(nrB * r), cd(0.0, 0.0));
            const cx::CSR &M = Qw[static_cast<size_t>(qi)];
            for (int64_t j = 0; j < nrB; j++)
                for (int64_t jj = M.indptr[static_cast<size_t>(j)]; jj < M.indptr[static_cast<size_t>(j) + 1]; jj++) {
                    const double d = M.data[static_cast<size_t>(jj)];
                    const int64_t c = M.indices[static_cast<size_t>(jj)];
                    for (int64_t k = 0; k < r; k++) {
                        const cd x = Vf[static_cast<size_t>(q)][static_cast<size_t>(k * n + c)];
                        cd &e = y[static_cast<size_t>(j * r + k)];
                        e = cd(e.real() + d * x.real(), e.imag() + d * x.imag());
                    }
                }
            VQ[vk] = std::move(y);
        }
        std::vector<cd> out(static_cast<size_t>(nrA * nrB));
        const std::vector<cd> &L = PU[pk], &R = VQ[vk];
        nec5::replay::np_matmul(np, nec5::Op{L.data(), nrA, r, r, 1}, nec5::Op{R.data(), r, nrB, 1, r}, out.data(), nrB, 1);
        return out;
    };
    // `_terms()`: U, U, k2 V, dzpW, W, W, -V
    const std::vector<cd> t0 = lr(0, 0, 0), t1 = lr(1, 0, 1), t2 = lr(2, 1, 2), t3 = lr(2, 3, 2), t4 = lr(2, 2, 3),
                          t5 = lr(3, 2, 2), t6 = lr(3, 1, 3);
    for (int64_t i = 0; i < nrA; i++)
        for (int64_t j = 0; j < nrB; j++) {
            const size_t q = static_cast<size_t>(i * nrB + j);
            cd s = c_add(t0[q], t1[q]);
            s = c_add(s, cd(k2sq * t2[q].real(), k2sq * t2[q].imag()));
            s = c_add(s, t3[q]);
            s = c_add(s, t4[q]);
            s = c_add(s, t5[q]);
            s = c_sub(s, t6[q]);
            cd &e = t.at(pr[static_cast<size_t>(i)], pc[static_cast<size_t>(j)]);
            e = c_add(e, s);
        }
}

// momwire#2380: a `main_split`'s geometry-only work -- the partition
// (`segment_tree`, `split_specs`) and its direct groups' memo claims -- held
// per geometry, process-wide, as `crossing_anchors`' `AnchorState` holds its
// anchors: the drop-in rebuilds the solver at every frequency, so a sweep
// asks the same plan once per frequency.
//
// What the plan replays is a function of its key alone:
// - the partition reads the segments' extents (seg_l, seg_r over a_idx and
//   b_idx), the four axes' node runs (`segof`) and the coarse axes' nodes
//   with the radius (`dense_beats_aca`); no wavenumber;
// - each direct point is (hypot(rho, a_wire), z - gz, z' - gz) of two axis
//   nodes, the groups are cut by the pair budget, and the memo is empty when
//   a `main_split` starts (every caller hands it a fresh BlockEval), so each
//   group's memo indices and fresh rows depend on the points alone: a
//   triple's index is its first appearance, and no value is read to decide
//   it. The values do depend on k: they are evaluated again (the table's
//   `serve` on the same rows, call for call, so it builds the same boxes).
// - the memo's triple index after the direct groups is then the same too,
//   and is restored whole before the far blocks, whose ACA samples ask the
//   memo by value-chosen pivots and so are NOT part of the plan.
// The key holds every input bit for bit (memcmp: -0.0 and +0.0 differ in
// z - gz). Not planned: a keyed fill (its class map), a restricted one, a
// fill without the table, and a memo that is not empty.
struct SplitKey {
    std::vector<int64_t> ints;
    std::vector<double> reals;
    bool operator==(const SplitKey &o) const {
        return ints.size() == o.ints.size() && reals.size() == o.reals.size() &&
               std::memcmp(ints.data(), o.ints.data(), ints.size() * sizeof(int64_t)) == 0 &&
               std::memcmp(reals.data(), o.reals.data(), reals.size() * sizeof(double)) == 0;
    }
    size_t bytes() const { return ints.capacity() * sizeof(int64_t) + reals.capacity() * sizeof(double); }
};

SplitKey split_key(const Geometry &g, const cx::Axis &A, const cx::Axis &B, const cx::Axis &Ac, const cx::Axis &Bc,
                   const std::vector<int64_t> &a_idx, const std::vector<int64_t> &b_idx, double gz, double a_wire) {
    SplitKey k;
    k.reals = {gz, a_wire};
    for (const std::vector<int64_t> *idx : {&a_idx, &b_idx}) {
        k.ints.push_back(static_cast<int64_t>(idx->size()));
        k.ints.insert(k.ints.end(), idx->begin(), idx->end());
        for (int64_t s : *idx) {
            const double *l = &g.seg_l[3 * static_cast<size_t>(s)], *r = &g.seg_r[3 * static_cast<size_t>(s)];
            k.reals.insert(k.reals.end(), l, l + 3);
            k.reals.insert(k.reals.end(), r, r + 3);
        }
    }
    for (const cx::Axis *ax : {&A, &B, &Ac, &Bc}) {
        k.ints.push_back(static_cast<int64_t>(ax->segof.size()));
        k.ints.insert(k.ints.end(), ax->segof.begin(), ax->segof.end());
        k.ints.push_back(static_cast<int64_t>(ax->nodes.size()));
        k.reals.insert(k.reals.end(), ax->nodes.begin(), ax->nodes.end());
    }
    return k;
}

struct SplitPlan {
    SplitKey key;
    std::vector<Spec> direct, far_aca;
    // per direct group: one past its last spec, its K, its fresh rows (x3)
    std::vector<size_t> group_end, k_end, row_end;
    std::vector<uint32_t> K;
    std::vector<double> rows;
    ni_eval::TripleIndex keys;
    size_t bytes() const {
        size_t b = key.bytes() + K.capacity() * sizeof(uint32_t) + rows.capacity() * sizeof(double) + keys.bytes() +
                   3 * group_end.capacity() * sizeof(size_t);
        for (const std::vector<Spec> *v : {&direct, &far_aca})
            for (const Spec &s : *v) b += sizeof(Spec) + (s.iA.capacity() + s.iB.capacity()) * sizeof(int64_t);
        return b;
    }
};

// The plans held, most recently used first, within SPLIT_PLAN_BYTES: a sweep
// of one deck holds its few `main_split`s (one per radius group and side);
// a new deck's plans push out the oldest. A plan larger than the budget is
// not held. Plans are immutable once stored and shared out by pointer, so a
// reader keeps one alive across an eviction and concurrent serves never see
// one change. A plan is about 50 bytes per direct point the fill asks
// (its indices, its fresh rows and the triple index they fill): 76 MB on 32
// sloping radials, 83 MB on a 1.5M-row private deck, Rocketlake avx2.
constexpr size_t SPLIT_PLAN_BYTES = size_t(256) << 20;
std::atomic<size_t> g_plan_budget{SPLIT_PLAN_BYTES};  // TEST-ONLY smaller

// The store's tail goes once the plans pass the budget (`trim`, keep 0): the
// plan just stored fits, so it is never the one dropped.
using PlanStore = PlanCache<SplitPlan>;

PlanStore &plan_store() {
    static PlanStore s;
    return s;
}

std::shared_ptr<const SplitPlan> find_plan(const SplitKey &k) {
    PlanStore &s = plan_store();
    std::lock_guard<std::mutex> lock(s.mu);
    std::shared_ptr<const SplitPlan> p = s.find([&](const PlanStore::Entry &x) { return x.plan->key == k; });
    if (p) g_plan_hits++;
    return p;
}

void store_plan(std::shared_ptr<const SplitPlan> p) {
    const size_t b = p->bytes();
    PlanStore &s = plan_store();
    std::lock_guard<std::mutex> lock(s.mu);
    const size_t budget = g_plan_budget.load();
    if (b > budget) {
        g_plan_oversize++;
        return;
    }
    // a concurrent serve of the same geometry may have stored it first
    if (s.contains([&](const PlanStore::Entry &x) { return x.plan->key == p->key; })) return;
    s.push_front(NoPlanTag(), std::move(p), b);
    g_plan_stored++;
    g_plan_evicted += static_cast<int64_t>(s.trim(budget, 0));
}

// Clears `be.fresh` however the recording ends.
struct FreshLog {
    cx::BlockEval &be;
    FreshLog(cx::BlockEval &b, std::vector<double> &rows) : be(b) { be.fresh = &rows; }
    ~FreshLog() { be.fresh = nullptr; }
};

// `_main_split(ctx, a_idx, b_idx, A, B, ..., support=)` without the
// restriction: the partition, the direct groups through one memo, c1 *
// t_main, on the support `rows` x `cols` (`live_rows`) alone.
// `Ac` / `Bc` are the coarse axes (`axis_data(coarse=True)`): the dense ones
// at one radius, rebuilt at the block's radius at a two-radius node -- the
// same segments, so the same live rows (a coarse write off them throws).
cx::Held main_split(const Geometry &g, const cx::Axis &A, const cx::Axis &B, const cx::Axis &Ac,
                    const cx::Axis &Bc, const std::vector<int64_t> &a_idx, const std::vector<int64_t> &b_idx,
                    cx::BlockEval &be, double gz, double k_p, cd c1, double a_wire,
                    const nec5::NumpyLinalg &np, const std::vector<int64_t> &rows,
                    const std::vector<int64_t> &cols, const cx::Keep *keep = nullptr) {
    // Under `pair_reuse` (momwire#2237 step 6, `_main_split` under
    // `CrossingContext.cross_keyed`), read from the fill's active features:
    // decided
    // on the near specs before any far block is routed (`_keyed_pays`; a
    // declined fill is the exact one, bit for bit), then one class map for
    // this call, the far blocks routed on keyed rho, the direct groups and
    // the ACA samples asked by representative (`be.keys`), and no sheets.
    // A restricted fill (`keep`, momwire#2320) is never keyed: a class map's
    // representatives are the asked points', so asking fewer moves bits (its
    // caller declines it, `bspline_crossing_cheb`).
    const bool keyed_on = keep == nullptr && ni_eval::active_features().pair_reuse && g_keyed_cross.load();
    std::unique_ptr<triple_keys::TripleKeyMap> keys;
    // The split plan (momwire#2380): a stored one replaces the partition and
    // the direct groups' claims; a fill that could hold one and finds none
    // records its own.
    std::shared_ptr<const SplitPlan> plan;
    std::shared_ptr<SplitPlan> rec;
    if (keep == nullptr && !keyed_on && be.memo.cheb != nullptr && be.memo.size() == 0 &&
        be.memo.keys().size() == 0 && g_split_plans.load()) {
        SplitKey key = split_key(g, A, B, Ac, Bc, a_idx, b_idx, gz, a_wire);
        plan = find_plan(key);
        if (!plan) {
            rec = std::make_shared<SplitPlan>();
            rec->key = std::move(key);
        }
    } else {
        g_plan_ineligible++;
    }
    std::vector<Spec> direct_own, far_own;
    std::vector<Spec> &direct_out = rec ? rec->direct : direct_own, &far_out = rec ? rec->far_aca : far_own;
    if (!plan) {
        const std::vector<Cluster> TA = segment_tree(g, a_idx), TB = segment_tree(g, b_idx);
        cx::split_specs(TA, TB, A, B, Ac, Bc, a_idx, b_idx, a_wire, direct_out, far_out,
                        [&](const std::vector<Spec> &near) {
                            if (!keyed_on) return 0;
                            int64_t rows_s = 0, classes_s = 0;
                            const bool pays =
                                cx::keyed_pays(near, A, B, gz, a_wire, reuse::KEY_BITS, &rows_s, &classes_s);
                            g_k_sample_rows += rows_s;
                            g_k_sample_classes += classes_s;
                            if (!pays) {
                                g_declined++;
                                return 0;
                            }
                            keys.reset(new triple_keys::TripleKeyMap(reuse::KEY_BITS));
                            g_keyed++;
                            return reuse::KEY_BITS;
                        },
                        physical_threads());
    }
    const std::vector<Spec> &direct = plan ? plan->direct : direct_out, &far_aca = plan ? plan->far_aca : far_out;
    for (const Spec &sp : direct)
        if (sp.coarse) g_far_dense++;
    g_far_aca += static_cast<int64_t>(far_aca.size());
    if (keys) {
        // A keyed fill plans no sheets (`_main_split`): the empty plan, the
        // one `MOMWIRE_NEAR_INTERFACE_SHEET=0` gives, so the representatives
        // take the all-exact reference's route -- and so do the ends after
        // this, through the same memo.
        be.memo.plan = ni_eval::SheetPlan();
        be.memo.have_plan = true;
    } else if (be.memo.cheb != nullptr) {
        // `crossing_cheb`: the table takes every fresh row, so no sheet is
        // read and the census is not run.
        be.memo.plan = ni_eval::SheetPlan();
        be.memo.have_plan = true;
    } else {
        cx::plan_sheets(be, direct, A, B, Ac, Bc, gz, k_p, a_wire);
    }
    // The class map serves this call's tables only; the ends ask exactly.
    struct Unkey {
        cx::BlockEval &be;
        ~Unkey() {
            be.keys = nullptr;
            const cx::KeyedTally t = be.tally;
            be.tally = cx::KeyedTally();
            g_k_calls += t.calls;
            g_k_asked += t.asked;
            g_k_distinct += t.distinct;
            g_k_classes += t.classes;
            g_k_merged += t.merged;
            g_k_evaluated += t.evaluated;
        }
    } unkey{be};
    be.keys = keys.get();
    cx::Held t(rows, cols, A.n_basis, B.n_basis);
    const double k2sq = k_p * k_p;
    if (keep != nullptr) {
        const std::vector<char> kA = cx::nodes_kept(A, *keep), kB = cx::nodes_kept(B, *keep),
                                kAc = cx::nodes_kept(Ac, *keep), kBc = cx::nodes_kept(Bc, *keep);
        // momwire#2338: the key planes grown by each group's new memo rows
        // (`Planes`, the square fill's since #2380; the memo is append-only
        // and X is the same k2sq V + DZPW), not copied whole per group
        Planes kp;
        const int kp_nt = team_threads();
        direct_groups_kept(be, direct, A, B, Ac, Bc, kA, kB, kAc, kBc, gz, a_wire, PAIR_GROUP_BUDGET,
                           [&](size_t start, size_t stop, const std::vector<uint32_t> &K) {
            kp.grow(be.memo, k2sq, kp_nt);
            size_t off = 0;
            for (size_t k = start; k < stop; k++) {
                const bool co = direct[k].coarse;
                sandwich_kept(co ? Ac : A, co ? Bc : B, direct[k], &K[off], kp.U, kp.X, kp.W, kp.V, t, *keep,
                              co ? kBc : kB);
                off += direct[k].iA.size() * direct[k].iB.size();
            }
        });
        if (!far_aca.empty() && (np.ddot == nullptr || np.zdotc_sub == nullptr))
            throw FrontNotPorted("no BLAS for the crossing ACA");
        for (const Spec &sp : far_aca) far_block(np, Ac, Bc, sp, be, gz, a_wire, k2sq, t, keep);
        for (cd &v : t.v) v = np_cmul(c1, v);
        return t;
    }
    // a direct group's sandwiches, once its table call has landed
    const bool team_on = g_serve_team.load();
    const int nt = team_threads();
    Planes planes;
    auto group = [&](size_t start, size_t stop, const uint32_t *K) {
        if (team_on) {
            planes.grow(be.memo, k2sq, nt);
            sandwiches(A, B, Ac, Bc, direct, start, stop, K, planes, t, nt);
            return;
        }
        const std::vector<cd> KU = cx::key_plane(be.memo, cx::K_U), KV = cx::key_plane(be.memo, cx::K_V),
                              KW = cx::key_plane(be.memo, cx::K_W), KD = cx::key_plane(be.memo, cx::K_DZPW);
        std::vector<cd> KX(KV.size());
        for (size_t j = 0; j < KX.size(); j++)
            KX[j] = cd(k2sq * KV[j].real() + KD[j].real(), k2sq * KV[j].imag() + KD[j].imag());
        size_t off = 0;
        for (size_t k = start; k < stop; k++) {
            sandwich(direct[k].coarse ? Ac : A, direct[k].coarse ? Bc : B, direct[k], &K[off], KU, KX, KW, KV, t);
            off += direct[k].iA.size() * direct[k].iB.size();
        }
    };
    if (plan) {
        // the recorded groups: each one's fresh rows to the table, as its
        // `designed_index` call handed them (`vals`, then appended), then its
        // sandwiches on the recorded indices; the triple index last, as the
        // groups left it, before anything asks the memo by value
        size_t s0 = 0, k0 = 0, r0 = 0;
        for (size_t gi = 0; gi < plan->group_end.size(); gi++) {
            const size_t m = (plan->row_end[gi] - r0) / 3;
            if (m) {
                std::vector<ni_eval::Six> vals(m);
                be.memo.cheb->serve(&plan->rows[r0], m, vals.data());
                be.memo.append_values(vals.data(), m);
            }
            group(s0, plan->group_end[gi], &plan->K[k0]);
            s0 = plan->group_end[gi];
            k0 = plan->k_end[gi];
            r0 = plan->row_end[gi];
        }
        be.memo.keys() = plan->keys;
    } else if (rec) {
        g_plan_recorded++;
        {
            const FreshLog log(be, rec->rows);
            cx::direct_groups(be, direct, A, B, Ac, Bc, gz, a_wire, PAIR_GROUP_BUDGET,
                              [&](size_t start, size_t stop, const std::vector<uint32_t> &K) {
                rec->group_end.push_back(stop);
                rec->K.insert(rec->K.end(), K.begin(), K.end());
                rec->k_end.push_back(rec->K.size());
                rec->row_end.push_back(rec->rows.size());
                group(start, stop, K.data());
            });
        }
        rec->keys = be.memo.keys();
        store_plan(rec);
    } else {
        cx::direct_groups(be, direct, A, B, Ac, Bc, gz, a_wire, PAIR_GROUP_BUDGET,
                          [&](size_t start, size_t stop, const std::vector<uint32_t> &K) { group(start, stop, K.data()); });
    }
    // the large far blocks: coarse axes, low-rank ACA per kernel
    if (!far_aca.empty() && (np.ddot == nullptr || np.zdotc_sub == nullptr))
        throw FrontNotPorted("no BLAS for the crossing ACA");
    for (const Spec &sp : far_aca) far_block(np, Ac, Bc, sp, be, gz, a_wire, k2sq, t);
    for (cd &v : t.v) v = np_cmul(c1, v);
    return t;
}

// `_corner_terms`: every in-plane end pair, -sig_a sig_b c1 V(rho_eff) times
// the outer product of the two ends' values, into E_r.
// `keep` (momwire#2320, a restricted fill): a pair whose two ends' live rows
// both miss the kept rows writes only entries no kept row reads, and is
// skipped; every other pair adds its terms in the square loop's order.
struct Corner {
    const cx::Axis *R, *C;
    double gz, a_wire, k_p;
    cd k_m, c1;
    const cx::Keep *keep = nullptr;
    void operator()(std::vector<cd> &E_r, const std::vector<int64_t> &posLA, int64_t nC) const {
        std::map<double, cd> v_at;
        std::vector<double> gx, gw;
        razor::leggauss(GAUSS_N, gx, gw);
        auto corner_v = [&](double rho) {
            const double key = rho < SAME_NODE_RHO ? 0.0 : rho;
            auto it = v_at.find(key);
            if (it != v_at.end()) return it->second;
            const double r_eff = key == 0.0 ? a_wire : std::hypot(rho, a_wire);
            const double z0 = 0.0, zp0 = 0.0;
            std::complex<double> six[6];
            ni_core::six_batch(k_p, k_m, &r_eff, &z0, &zp0, 1, CORNER_RTOL, LAM_MULT, ADAPT_DEPTH, DETOUR, gx.data(),
                               gw.data(), GAUSS_N, six);
            v_at[key] = six[1];
            return six[1];
        };
        // momwire#2338: each column end's `end_kept` once (an O(n_basis) scan),
        // not once per pair
        std::vector<char> b_kept;
        if (keep != nullptr)
            for (const cx::End &eb : C->ends) b_kept.push_back(cx::end_kept(eb, *keep));
        for (const cx::End &ea : R->ends) {
            if (std::fabs(ea.pt[2] - gz) > 1e-12) continue;
            const bool a_kept = keep != nullptr && cx::end_kept(ea, *keep);
            for (size_t ib = 0; ib < C->ends.size(); ib++) {
                const cx::End &eb = C->ends[ib];
                if (std::fabs(eb.pt[2] - gz) > 1e-12) continue;
                if (keep != nullptr && !a_kept && !b_kept[ib]) continue;
                const double rho = std::hypot(ea.pt[0] - eb.pt[0], ea.pt[1] - eb.pt[1]);
                const cd v = corner_v(rho);
                const cd scale = py_prod(py_prod(cd((-ea.sign) * eb.sign, 0.0), c1), v);
                for (size_t i = 0; i < ea.fv.size(); i++) {
                    if (ea.fv[i] == 0.0) continue;
                    cd *row = &E_r[static_cast<size_t>(posLA[i]) * static_cast<size_t>(nC)];
                    for (size_t j = 0; j < eb.fv.size(); j++) {
                        if (eb.fv[j] == 0.0) continue;
                        row[j] = c_add(row[j], np_cmul(scale, cd(ea.fv[i] * eb.fv[j], 0.0)));
                    }
                }
            }
        }
    }
};

// `_axis_live_rows(ax)`: every basis row a cross-block write on this axis
// can reach -- the rows live on any of its nodes (`support_rows_of` over the
// whole axis, the union of every block's rA / rB) and the rows its end table
// touches (`add_end_terms`' LA / LB, the corner's). An exact superset, by the
// same argument as `support_rows_of`'s.
std::vector<int64_t> live_rows(const cx::Axis &ax) {
    std::vector<int64_t> every(ax.w.size());
    std::iota(every.begin(), every.end(), 0);
    std::set<int64_t> s;
    for (int64_t r : support_rows_of(ax, every)) s.insert(r);
    for (const cx::End &e : ax.ends)
        for (size_t i = 0; i < e.fv.size(); i++)
            if (e.fv[i] != 0.0) s.insert(static_cast<int64_t>(i));
    return std::vector<int64_t>(s.begin(), s.end());
}

// `Z -= t_ab; Z -= t_ba_t.T` (`_fold_pair`) for two blocks held on one
// support: every entry of the first fold, then every entry of the second,
// the order the two whole-matrix passes had. The entries off the support
// subtracted the block's exact +0, which is the identity on every double
// (-0 - +0 is -0), so skipping them moves no bit. In place: no slab, no
// temporary. Z's element (r, c) at r * ds0 + c * ds1.
void fold_pair(cd *Z, int64_t ds0, int64_t ds1, const cx::Held &t_ab, const cx::Held &t_ba_t) {
    if (t_ab.rows != t_ba_t.rows || t_ab.cols != t_ba_t.cols)
        throw std::logic_error("crossing fold: the two blocks are held on different supports");
    const std::vector<int64_t> &R = t_ab.rows, &C = t_ab.cols;
    const size_t nc = C.size();
    for (size_t p = 0; p < R.size(); p++) {
        const cd *v = &t_ab.v[p * nc];
        for (size_t q = 0; q < nc; q++) {
            cd &z = Z[static_cast<size_t>(R[p] * ds0 + C[q] * ds1)];
            z = c_sub(z, v[q]);
        }
    }
    for (size_t q = 0; q < nc; q++)
        for (size_t p = 0; p < R.size(); p++) {
            cd &z = Z[static_cast<size_t>(C[q] * ds0 + R[p] * ds1)];
            z = c_sub(z, t_ba_t.v[p * nc + q]);
        }
}

// `fold_pair` into a restricted fill's rows (momwire#2320): `zrow[r]` is basis
// row r's row of Z, -1 for a row it does not keep. Each kept entry takes
// its two folds in the square fold's order (the first pass, then the second).
void fold_pair_kept(cd *Z, int64_t ds0, int64_t ds1, const int64_t *zrow, const cx::Held &t_ab,
                    const cx::Held &t_ba_t) {
    if (t_ab.rows != t_ba_t.rows || t_ab.cols != t_ba_t.cols)
        throw std::logic_error("crossing fold: the two blocks are held on different supports");
    const std::vector<int64_t> &R = t_ab.rows, &C = t_ab.cols;
    const size_t nc = C.size();
    for (size_t p = 0; p < R.size(); p++) {
        const int64_t zr = zrow[R[p]];
        if (zr < 0) continue;
        const cd *v = &t_ab.v[p * nc];
        for (size_t q = 0; q < nc; q++) {
            cd &z = Z[static_cast<size_t>(zr * ds0 + C[q] * ds1)];
            z = c_sub(z, v[q]);
        }
    }
    for (size_t q = 0; q < nc; q++) {
        const int64_t zr = zrow[C[q]];
        if (zr < 0) continue;
        for (size_t p = 0; p < R.size(); p++) {
            cd &z = Z[static_cast<size_t>(zr * ds0 + R[p] * ds1)];
            z = c_sub(z, t_ba_t.v[p * nc + q]);
        }
    }
}

}  // namespace

namespace {

// `crossing_serve` with `cheb` the fill's table (`crossing_cheb`) or null,
// into Z at strides (ds0, ds1). Every block is formed before the first fold
// into Z, so a table that declines (`CrossingCheb::Declined`, thrown by a
// memo's fresh rows) leaves Z untouched.
void serve(cd *Z, int64_t ds0, int64_t ds1, const Geometry &g, const Basis &b, double a_wire, const BuriedMedium &bm,
           double ground_z, double omega, double mu, double eps, const std::vector<int64_t> &a_idx,
           const std::vector<int64_t> &b_idx, const nec5::NumpyLinalg &np, CrossingStages *stages, double a_above,
           double a_below, const std::vector<double> *wire_radius, ni_eval::CrossingCheb *cheb,
           const cx::Keep *keep = nullptr, const int64_t *zrow = nullptr, bool detached = false) {
    const int64_t n = b.n_basis;
    const double gz = ground_z;
    const cx::Axis A = axis_of(g, b, a_idx, gz, a_wire), B = axis_of(g, b, b_idx, gz, a_wire);
    // `_c1_moment`: -1j * omega * mu / (4.0 * pi), CPython's arithmetic
    const cd c1 = py_quot(py_prod(py_prod(cd(-0.0, -1.0), cd(omega, 0.0)), cd(mu, 0.0)), cd(4.0 * M_PI, 0.0));
    XCtx xc{gz, c1};
    // The cross blocks on their live support (`_live_support`, momwire#1941):
    // above rows x below rows, never (n, n) -- the live rows are the mast's
    // and the radials', the rest of the block is exact zeros.
    const std::vector<int64_t> rows = live_rows(A), cols = live_rows(B);
    if (a_below > 0.0) {
        // A TWO-RADIUS node (`cross_complete_blocks_two_radius`, antennaknobs
        // plan U5): the below rows' block at `a_below` (one-radius, read by
        // column), the above rows' main sandwich and source ends at
        // `a_above`, their point tests at the node and the corner at
        // `a_below`; `Z -= t_above; Z -= t_below.T`.
        // `below_line_groups`: the below segments by their wire's radius, when
        // some below wire is not at `a_below` (momwire#2192); ascending radius,
        // as numpy's `unique`
        std::vector<std::pair<double, std::vector<int64_t>>> groups;
        std::vector<double> r_node;  // `below_node_radii`, over B's nodes
        // `above_line_groups` / `above_node_radii` (momwire#2354): a detached
        // deck's above wires at several radii, off `a_above`
        std::vector<std::pair<double, std::vector<int64_t>>> groups_a;
        std::vector<double> ra_node;
        if (wire_radius != nullptr) {
            auto r_of = [&](int64_t s) {
                const auto it = std::upper_bound(g.seg_offsets.begin(), g.seg_offsets.end(), s);
                return (*wire_radius)[static_cast<size_t>(it - g.seg_offsets.begin() - 1)];
            };
            bool spread = false;
            for (int64_t s : b_idx) spread = spread || r_of(s) != a_below;
            if (spread) {
                std::map<double, std::vector<int64_t>> by_r;
                for (int64_t s : b_idx) by_r[r_of(s)].push_back(s);
                for (auto &kv : by_r) groups.emplace_back(kv.first, std::move(kv.second));
                r_node.reserve(B.segof.size());
                for (int64_t s : B.segof) r_node.push_back(r_of(s));
            }
            // a detached deck only: at a node every above row takes `a_above`
            bool spread_a = false;
            if (detached)
                for (int64_t s : a_idx) spread_a = spread_a || r_of(s) != a_above;
            if (spread_a) {
                std::map<double, std::vector<int64_t>> by_r;
                for (int64_t s : a_idx) by_r[r_of(s)].push_back(s);
                for (auto &kv : by_r) groups_a.emplace_back(kv.first, std::move(kv.second));
                ra_node.reserve(A.segof.size());
                for (int64_t s : A.segof) ra_node.push_back(r_of(s));
            }
        }
        // One main sandwich for both blocks at one radius (momwire#2237 step
        // 1b, `_crossing_fill._shared_main_keys`): with every below wire at
        // `a_below` (`groups` empty) and `a_above == a_below`, the below
        // block's `main_split` and the above block's are the same call -- the
        // same axes, coarse axes, partition, sheet plan, each through a fresh
        // memo -- so the above block takes the below one's main. What it
        // cannot take is the below memo as is: that memo then serves the
        // below block's own ends, and a memo's contents decide which rows are
        // fresh, which decides bits. So the above block's source ends get
        // `memo_restricted`: the below memo, as the main left it, restricted
        // to the very points those ends ask (`end_loop_points`, the loop's
        // own formation) -- the same hits with the same values, the same
        // fresh rows, as the above block's own memo would have given. An end
        // that refuses declines the share (the below block's ends raise that
        // refusal first, in its own words, as before).
        const bool share =
            groups.empty() && groups_a.empty() && a_above == a_below && g_share_two_radius_main.load();
        std::unique_ptr<cx::BlockEval> be_shared;
        std::unique_ptr<cx::Held> main_shared;
        cx::Held t_below = !groups.empty() ? [&] {
            // `_below_block_per_radius`: the below rows' own ends (point
            // tests at the node and the hub) and the corner at `a_below` on
            // the whole axis, then per radius group the main sandwich and the
            // above ends seen from that group's line, at the group's radius
            cx::BlockEval be;
            be.memo.cheb = cheb;
            be.ev.k_p = bm.k_p;
            be.ev.k_m = bm.k_m;
            be.ev.n_threads = physical_threads();
            cx::Held t(rows, cols, A.n_basis, B.n_basis);
            const Corner corner{&A, &B, gz, a_below, bm.k_p, bm.k_m, c1, keep};
            cx::add_end_terms<Raise>(xc, be, a_below, A, B, true, t, corner, false, true, keep);
            for (const auto &gr : groups) {
                const double r = gr.first;
                cx::BlockEval be_r;
                be_r.memo.cheb = cheb;
                be_r.ev.k_p = bm.k_p;
                be_r.ev.k_m = bm.k_m;
                be_r.ev.n_threads = physical_threads();
                const cx::Axis B_r = axis_of(g, b, gr.second, gz, a_wire);
                const cx::Axis Ac = axis_of(g, b, a_idx, gz, r), Bc = axis_of(g, b, gr.second, gz, r);
                cx::Held part = main_split(g, A, B_r, Ac, Bc, a_idx, gr.second, be_r, gz, bm.k_p, c1, r, np, rows,
                                           cols, keep);
                cx::add_end_terms<Raise>(xc, be_r, r, A, B_r, true, part, cx::NoCorner(), true, false, keep);
                for (size_t i = 0; i < t.v.size(); i++) t.v[i] = c_add(t.v[i], part.v[i]);
            }
            return t;
        }() : [&] {
            // `cross_complete_block_split(ctx_below)`: its own memo, its
            // coarse axes at `a_below`
            cx::BlockEval be;
            be.memo.cheb = cheb;
            be.ev.k_p = bm.k_p;
            be.ev.k_m = bm.k_m;
            be.ev.n_threads = physical_threads();
            const cx::Axis Ac = axis_of(g, b, a_idx, gz, a_below), Bc = axis_of(g, b, b_idx, gz, a_below);
            cx::Held t = main_split(g, A, B, Ac, Bc, a_idx, b_idx, be, gz, bm.k_p, c1, a_below, np, rows, cols, keep);
            if (share) {
                // the above block's source-end loop's points: `add_end_terms`'
                // column loop (B's ends against A's line, below the plane)
                std::vector<double> re, z, zp;
                bool promised = true;
                try {
                    cx::end_loop_points<Raise>(xc, be, a_above, B.ends, A, false, re, z, zp);
                } catch (const FrontNotPorted &) {
                    promised = false;
                }
                if (promised) {
                    be_shared.reset(new cx::BlockEval);
                    be_shared->ev = be.ev;
                    be_shared->memo.cheb = cheb;
                    g_rows_held += static_cast<int64_t>(cx::memo_restricted(be.memo, re, z, zp, be_shared->memo));
                    main_shared.reset(new cx::Held(t));
                }
            }
            const Corner corner{&A, &B, gz, a_below, bm.k_p, bm.k_m, c1, keep};
            cx::add_end_terms<Raise>(xc, be, a_below, A, B, true, t, corner, true, true, keep);
            return t;
        }();
        cx::Held t_above = [&] {
            cx::BlockEval be;
            be.memo.cheb = cheb;
            be.ev.k_p = bm.k_p;
            be.ev.k_m = bm.k_m;
            be.ev.n_threads = physical_threads();
            if (!groups_a.empty()) {
                // `_above_block_per_radius` (momwire#2354): per above radius
                // group, the main sandwich and the source ends seen from that
                // group's line, at the group's radius, each from zeros into a
                // running total from zeros
                cx::Held t(rows, cols, A.n_basis, B.n_basis);
                for (const auto &gr : groups_a) {
                    const double r = gr.first;
                    cx::BlockEval be_r;
                    be_r.memo.cheb = cheb;
                    be_r.ev.k_p = bm.k_p;
                    be_r.ev.k_m = bm.k_m;
                    be_r.ev.n_threads = physical_threads();
                    const cx::Axis A_r = axis_of(g, b, gr.second, gz, a_wire);
                    const cx::Axis Ac = axis_of(g, b, gr.second, gz, r), Bc = axis_of(g, b, b_idx, gz, r);
                    cx::Held part = main_split(g, A_r, B, Ac, Bc, gr.second, b_idx, be_r, gz, bm.k_p, c1, r, np, rows,
                                               cols, keep);
                    cx::add_end_terms<Raise>(xc, be_r, r, A_r, B, true, part, cx::NoCorner(), false, true, keep);
                    for (size_t i = 0; i < t.v.size(); i++) t.v[i] = c_add(t.v[i], part.v[i]);
                }
                // ... the test ends and the corner at `a_below`, a fresh memo
                cx::BlockEval be2;
                be2.memo.cheb = cheb;
                be2.ev.k_p = bm.k_p;
                be2.ev.k_m = bm.k_m;
                be2.ev.n_threads = physical_threads();
                const Corner corner{&A, &B, gz, a_below, bm.k_p, bm.k_m, c1, keep};
                cx::add_end_terms<Raise>(xc, be2, a_below, A, B, true, t, corner, true, false, keep);
                return t;
            }
            cx::Held t = main_shared ? std::move(*main_shared) : [&] {
                g_main_twice++;
                const cx::Axis Ac = axis_of(g, b, a_idx, gz, a_above), Bc = axis_of(g, b, b_idx, gz, a_above);
                return main_split(g, A, B, Ac, Bc, a_idx, b_idx, be, gz, bm.k_p, c1, a_above, np, rows, cols,
                                  keep);
            }();
            if (main_shared) g_main_shared++;
            main_shared.reset();
            // the source ends at `a_above` (no corner, no test ends) ...
            cx::add_end_terms<Raise>(xc, be_shared ? *be_shared : be, a_above, A, B, true, t, cx::NoCorner(), false,
                                     true, keep);
            be_shared.reset();
            // ... the test ends and the corner at `a_below`, a fresh memo
            cx::BlockEval be2;
            be2.memo.cheb = cheb;
            be2.ev.k_p = bm.k_p;
            be2.ev.k_m = bm.k_m;
            be2.ev.n_threads = physical_threads();
            const Corner corner{&A, &B, gz, a_below, bm.k_p, bm.k_m, c1, keep};
            cx::add_end_terms<Raise>(xc, be2, a_below, A, B, true, t, corner, true, false, keep);
            return t;
        }();
        if (stages) stages->t_ab = t_above.dense();
        // `Z -= t_above; Z -= t_below.T`
        if (zrow != nullptr) {
            fold_pair_kept(Z, ds0, ds1, zrow, t_above, t_below);
            self_completions(Z, ds0, ds1, B, A, bm, a_wire, gz, omega, eps, np, a_above, a_below,
                             r_node.empty() ? nullptr : &r_node, zrow, ra_node.empty() ? nullptr : &ra_node);
            return;
        }
        fold_pair(Z, ds0, ds1, t_above, t_below);
        const std::vector<double> *rb = r_node.empty() ? nullptr : &r_node;
        const std::vector<double> *ra = ra_node.empty() ? nullptr : &ra_node;
        if (stages) {
            std::vector<cd> only(static_cast<size_t>(n * n), cd(0.0, 0.0));
            self_completions(only.data(), n, 1, B, A, bm, a_wire, gz, omega, eps, np, a_above, a_below, rb, nullptr,
                             ra, serve_team());
            stages->completions = only;
        }
        self_completions(Z, ds0, ds1, B, A, bm, a_wire, gz, omega, eps, np, a_above, a_below, rb, nullptr, ra,
                         serve_team());
        return;
    }
    cx::BlockEval be;
    be.memo.cheb = cheb;
    be.ev.k_p = bm.k_p;
    be.ev.k_m = bm.k_m;
    be.ev.n_threads = physical_threads();
    cx::Held t = main_split(g, A, B, A, B, a_idx, b_idx, be, gz, bm.k_p, c1, a_wire, np, rows, cols, keep);
    if (stages) stages->t_main = t.dense();
    const Corner corner{&A, &B, gz, a_wire, bm.k_p, bm.k_m, c1, keep};
    cx::add_end_terms<Raise>(xc, be, a_wire, A, B, true, t, corner, true, true, keep);
    if (zrow != nullptr) {
        fold_pair_kept(Z, ds0, ds1, zrow, t, t);
        self_completions(Z, ds0, ds1, B, A, bm, a_wire, gz, omega, eps, np, 0.0, 0.0, nullptr, zrow);
        return;
    }
    if (stages) stages->t_ab = t.dense();
    // `Z -= t_ab; Z -= t_ab.T`
    fold_pair(Z, ds0, ds1, t, t);
    if (stages) {
        std::vector<cd> only(static_cast<size_t>(n * n), cd(0.0, 0.0));
        self_completions(only.data(), n, 1, B, A, bm, a_wire, gz, omega, eps, np, 0.0, 0.0, nullptr, nullptr, nullptr,
                         serve_team());
        stages->completions = only;
    }
    self_completions(Z, ds0, ds1, B, A, bm, a_wire, gz, omega, eps, np, 0.0, 0.0, nullptr, nullptr, nullptr,
                     serve_team());
}

}  // namespace

void crossing_serve(std::vector<cdouble> &Z, const Geometry &g, const Basis &b, double a_wire, const BuriedMedium &bm,
                    double ground_z, double omega, double mu, double eps, const std::vector<int64_t> &a_idx,
                    const std::vector<int64_t> &b_idx, const nec5::NumpyLinalg &np, CrossingStages *stages,
                    double a_above, double a_below, const std::vector<double> *wire_radius, bool detached) {
    const int64_t n = b.n_basis;
    if (ni_eval::active_features().crossing_cheb &&
        crossing_serve_cheb(Z.data(), n, 1, g, b, a_wire, bm, ground_z, omega, mu, eps, a_idx, b_idx, np, stages,
                            a_above, a_below, wire_radius, 0, nullptr, nullptr, nullptr, detached))
        return;
    serve(Z.data(), n, 1, g, b, a_wire, bm, ground_z, omega, mu, eps, a_idx, b_idx, np, stages, a_above, a_below,
          wire_radius, nullptr, nullptr, nullptr, detached);
}

ni_eval::ChebSize cheb_size(const Geometry &g, const std::vector<int64_t> &a_idx, const std::vector<int64_t> &b_idx,
                            double ground_z, double a_wire) {
    auto axis = [&](const std::vector<int64_t> &seg_idx) {
        ni_eval::ChebAxisSize size;
        for (int64_t s : seg_idx)
            cx::near_axis_size(g.seg_l[3 * static_cast<size_t>(s) + 2], g.seg_r[3 * static_cast<size_t>(s) + 2],
                               g.h_per_seg[static_cast<size_t>(s)], ground_z, a_wire, size);
        return size;
    };
    return ni_eval::ChebSize(axis(a_idx), axis(b_idx));
}

std::vector<int64_t> near_plane_factor(const Geometry &g, const std::vector<char> &below, double ground_z) {
    if (below.size() != g.h_per_seg.size()) throw std::invalid_argument("near_plane_factor: one flag per segment");
    // feed_break's halved segments read as their parent (momwire#2407)
    std::vector<std::pair<int64_t, int64_t>> halves;
    for (size_t w = 0; w < g.per_wire.size() && w < g.seg_offsets.size(); w++)
        for (int64_t k : g.per_wire[w].inserted_knots)
            halves.emplace_back(g.seg_offsets[w] + k - 1, g.seg_offsets[w] + k);
    return cx::near_plane_factor(g.seg_l.data(), g.seg_r.data(), g.h_per_seg.data(), below, ground_z, &halves);
}

bool crossing_serve_cheb(cdouble *Z, int64_t ds0, int64_t ds1, const Geometry &g, const Basis &b, double a_wire,
                         const BuriedMedium &bm, double ground_z, double omega, double mu, double eps,
                         const std::vector<int64_t> &a_idx, const std::vector<int64_t> &b_idx,
                         const nec5::NumpyLinalg &np, CrossingStages *stages, double a_above, double a_below,
                         const std::vector<double> *wire_radius, uintptr_t cancel_flag, bool *small,
                         const std::vector<char> *keep, const int64_t *zrow, bool detached) {
    if ((keep == nullptr) != (zrow == nullptr) || (keep != nullptr && stages != nullptr))
        throw std::invalid_argument("crossing_serve_cheb: a restricted serve takes keep and zrow, and no stages");
    // the size scope: a serve too small to repay a table keeps the shipped
    // route, before any table work
    if (!ni_eval::crossing_cheb_in_scope(cheb_size(g, a_idx, b_idx, ground_z, a_wire))) {
        if (small) *small = true;
        return false;
    }
#if defined(__APPLE__)
    // macOS: numpy there bundles no OpenBLAS, so the Python route declines
    // the table ("no-blas") before it reaches this serve; the executable
    // declines with it, so exe == Python on every Apple build
    ni_eval::crossing_cheb_declined();
    return false;
#endif
    double a_max = std::max(a_wire, std::max(a_above, a_below));
    if (wire_radius != nullptr)
        for (double r : *wire_radius) a_max = std::max(a_max, r);
    // the table's box: the above segments' ends (a_idx), the below ones' (b_idx)
    const std::array<double, 3> e = cx::cheb_extents(ground_z, a_max, [&](const auto &point) {
        for (int s = 0; s < 2; s++)
            for (int64_t seg : s ? b_idx : a_idx)
                for (const double *p :
                     {&g.seg_l[3 * static_cast<size_t>(seg)], &g.seg_r[3 * static_cast<size_t>(seg)]})
                    point(s, p);
    });
    ni_eval::Evaluator ev;
    ev.k_p = bm.k_p;
    ev.k_m = bm.k_m;
    ev.n_threads = physical_threads();
    ev.cancel_flag = cancel_flag;
    ni_eval::CrossingCheb cheb(ev, e[0], e[1], e[2]);
    if (!cheb.ok()) {
        ni_eval::crossing_cheb_declined();
        return false;
    }
    try {
        serve(Z, ds0, ds1, g, b, a_wire, bm, ground_z, omega, mu, eps, a_idx, b_idx, np, stages, a_above, a_below,
              wire_radius, &cheb, keep, zrow, detached);
    } catch (const ni_eval::CrossingCheb::Declined &) {
        ni_eval::crossing_cheb_declined();
        return false;
    }
    cheb.finish();
    return true;
}

CrossTripleRoutes cross_triple_routes() {
    CrossTripleRoutes r;
    r.keyed_main_splits = g_keyed.load();
    r.keyed_declined = g_declined.load();
    r.far_aca_blocks = g_far_aca.load();
    r.far_dense_blocks = g_far_dense.load();
    r.calls = g_k_calls.load();
    r.asked = g_k_asked.load();
    r.distinct = g_k_distinct.load();
    r.classes = g_k_classes.load();
    r.merged = g_k_merged.load();
    r.evaluated = g_k_evaluated.load();
    r.sample_rows = g_k_sample_rows.load();
    r.sample_classes = g_k_sample_classes.load();
    return r;
}

void reset_cross_triple_routes() {
    for (std::atomic<int64_t> *a : {&g_keyed, &g_declined, &g_far_aca, &g_far_dense, &g_k_calls, &g_k_asked,
                                    &g_k_distinct, &g_k_classes, &g_k_merged, &g_k_evaluated, &g_k_sample_rows,
                                    &g_k_sample_classes})
        *a = 0;
}

TwoRadiusRoutes two_radius_routes() { return {g_main_shared.load(), g_main_twice.load(), g_rows_held.load()}; }

void reset_two_radius_routes() {
    g_main_shared = 0;
    g_main_twice = 0;
    g_rows_held = 0;
}

bool set_share_two_radius_main(bool on) { return g_share_two_radius_main.exchange(on); }

bool set_keyed_cross(bool on) { return g_keyed_cross.exchange(on); }

ServeBookkeeping serve_bookkeeping(bool reset) {
    ServeBookkeeping r;
    {
        PlanStore &s = plan_store();
        std::lock_guard<std::mutex> lock(s.mu);
        r.plans_held = static_cast<int64_t>(s.size());
        r.plan_bytes = static_cast<int64_t>(s.bytes());
    }
    r.plan_budget = static_cast<int64_t>(g_plan_budget.load());
    r.plan_hits = g_plan_hits.load();
    r.plan_recorded = g_plan_recorded.load();
    r.plan_stored = g_plan_stored.load();
    r.plan_evicted = g_plan_evicted.load();
    r.plan_oversize = g_plan_oversize.load();
    r.plan_ineligible = g_plan_ineligible.load();
    r.team_groups = g_team_groups.load();
    r.team_end_sums = cx::ends_to_nodes_teams().load();
    r.team = team_threads();
    r.far_skipped = g_far_skipped.load();
    r.far_range_skipped = g_far_range_skipped.load();
    r.far_point_checks = g_far_point_checks.load();
    r.direct_unread = g_direct_unread.load();
    r.direct_range_skipped = g_direct_range_skipped.load();
    r.aca_early = cx::dense_beats_aca_early_count().load();
    r.range_hits = g_range_hits.load();
    if (reset) {
        for (std::atomic<int64_t> *a : {&g_plan_hits, &g_plan_recorded, &g_plan_stored, &g_plan_evicted,
                                        &g_plan_oversize, &g_plan_ineligible, &g_team_groups, &g_far_skipped,
                                        &g_far_range_skipped, &g_far_point_checks, &g_direct_unread,
                                        &g_direct_range_skipped, &g_range_hits})
            a->store(0);
        cx::ends_to_nodes_teams().store(0);
        cx::dense_beats_aca_early_count().store(0);
    }
    return r;
}

void clear_split_plans() {
    PlanStore &s = plan_store();
    std::lock_guard<std::mutex> lock(s.mu);
    s.clear();
}

bool set_split_plans(bool on) { return g_split_plans.exchange(on); }

int64_t set_split_plan_budget(int64_t bytes) {
    return static_cast<int64_t>(g_plan_budget.exchange(bytes < 0 ? SPLIT_PLAN_BYTES : static_cast<size_t>(bytes)));
}

bool set_serve_team(bool on) { return g_serve_team.exchange(on); }

bool set_range_settled(bool on) { return g_range_settled.exchange(on); }

bool set_dense_beats_aca_early(bool on) { return cx::dense_beats_aca_early().exchange(on); }

}  // namespace bspline
}  // namespace mw
