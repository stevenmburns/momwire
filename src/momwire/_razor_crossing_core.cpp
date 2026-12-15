// razor2p's crossing blocks in C++: see `_razor_crossing_core.h`. Every
// step names the `_crossing_fill.py` / razor.py function it replays.
#include "_razor_crossing_core.h"
#include "_cpu_count.h"
#include "_crossing_shared_inline.h"
#include "_fma_inline.h"

#include "_near_interface_eval.h"
#include "_somm_below_grid_core.h"
#include "_somm_grid_core.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <utility>
#include <set>
#include <stdexcept>
#include <mutex>
#include <thread>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace mw {
namespace razor {

namespace {

using ni_eval::Six;
using namespace mw::crossing;
using mw::crossing::End;  // the axis end record, not the front's wire end

[[noreturn]] void raise_value(const std::string &m) {
    throw FrontError(FrontErrorKind::value_error, m, true);
}

// The shared pieces' ValueError: razor's FrontError.
struct RazorPolicy {
    [[noreturn]] static void raise(const std::string &m) { raise_value(m); }
};
double on_plane_side(double z, bool above, const char *what) { return crossing::on_plane_side<RazorPolicy>(z, above, what); }

// The crossing context's medium (`buried_medium`) and constants.
struct Ctx {
    const Front *f;
    double gz, omega, mu, eps;
    cd eps_t, eps_m, k_m, c2, a_m;
    double k_p;
    cd c1;
    // `AxisGeometry`: seg_l = seg_p0, seg_r = seg_p0 + h t (full geometry).
    std::vector<double> seg_r;
    // `BasisPolynomials`: per basis and wing, (c0, c1).
    std::vector<double> polys;  // (n_basis, 2, 2)
    // `near_factor` (momwire#2354 follow-up): per segment, the factor on
    // `axis_data`'s plain Gauss order on a detached deck; empty: none.
    std::vector<int64_t> near_factor;
};

Ctx make_ctx(const Front &f) {
    Ctx c;
    c.f = &f;
    c.gz = f.ground_z;
    c.omega = f.omega;
    c.mu = MU;
    c.eps = EPS;
    c.k_p = f.k;
    // `_ground_refl.eps_tilde`, `buried_medium`: CPython complex arithmetic.
    c.eps_t = cd(f.ground_eps_r_, (-f.ground_sigma_) / (f.omega * EPS));
    c.eps_m = py_prod(cd(EPS, 0.0), c.eps_t);
    c.k_m = somm_below::k_medium(c.eps_t, f.k);
    c.c2 = somm_core::py_quot(cd(c.eps_t.real() - 1.0, c.eps_t.imag() - 0.0),
                              cd(c.eps_t.real() + 1.0, c.eps_t.imag() + 0.0));
    c.a_m = somm_core::py_quot(cd(1.0 - c.eps_t.real(), 0.0 - c.eps_t.imag()),
                               cd(1.0 + c.eps_t.real(), 0.0 + c.eps_t.imag()));
    // `_c1_moment`: -1j * omega * mu / (4.0 * pi)
    const cd m1j(-0.0, -1.0);
    const cd a = py_prod(py_prod(m1j, cd(f.omega, 0.0)), cd(MU, 0.0));
    c.c1 = somm_core::py_quot(a, cd(4.0 * M_PI, 0.0));
    const size_t ns = static_cast<size_t>(f.n_seg);
    c.seg_r.resize(3 * ns);
    for (size_t g = 0; g < ns; g++)
        for (int k = 0; k < 3; k++) c.seg_r[3 * g + k] = f.seg_p0[3 * g + k] + f.seg_h[g] * f.seg_t[3 * g + k];
    const size_t n = static_cast<size_t>(f.n_basis);
    c.polys.assign(4 * n, 0.0);
    for (size_t m = 0; m < n; m++)
        for (int j = 0; j < 2; j++) {
            const int64_t seg = f.wing_seg[2 * m + j];
            const double h = f.seg_h[static_cast<size_t>(seg)];
            const double sig = f.wing_sigma[2 * m + j];
            if (f.wing_rise.p[2 * m + j]) {
                c.polys[4 * m + 2 * j] = 0.0;
                c.polys[4 * m + 2 * j + 1] = sig / h;
            } else {
                c.polys[4 * m + 2 * j] = sig;
                c.polys[4 * m + 2 * j + 1] = (-sig) / h;
            }
        }
    return c;
}

// ---------------------------------------------------------------------------
// Axes

// An end's nonzero basis values (what `End::fv` holds densely), ascending
// row order: razor's axes keep them here and leave `fv` empty (momwire#1541:
// a path-tested axis carries two ends per basis, and two dense n_basis rows
// per basis were 16 n_basis^2 bytes, a whole Z, on the below axis).
struct EndNz {
    std::vector<int64_t> idx;
    std::vector<double> val;
};
// An axis with its ends' values sparse, `nz[e]` for `ends[e]`.
struct RAxis : Axis {
    std::vector<EndNz> nz;
};

// `_path_test_rows` + `path_test_axis`: one record per row -- its path's
// points (the two wing centroids, or one half with the knot), tangents,
// weights, and the T2 endpoints.
struct Rec {
    int64_t m;
    std::vector<double> pts, tans, wts;
    std::vector<int64_t> seg;
    double before[3], after[3];
};

RAxis path_test_axis(int64_t n_basis, const std::vector<Rec> &recs) {
    RAxis ax;
    ax.n_basis = n_basis;
    ax.path_tested = true;
    std::vector<std::tuple<int64_t, int64_t, double>> trip;
    int64_t off = 0;
    for (const Rec &r : recs) {
        const size_t q = r.wts.size();
        ax.nodes.insert(ax.nodes.end(), r.pts.begin(), r.pts.end());
        ax.t.insert(ax.t.end(), r.tans.begin(), r.tans.end());
        ax.w.insert(ax.w.end(), r.wts.begin(), r.wts.end());
        for (size_t k = 0; k < q; k++) trip.emplace_back(r.m, off + static_cast<int64_t>(k), 1.0);
        off += static_cast<int64_t>(q);
        ax.segof.insert(ax.segof.end(), r.seg.begin(), r.seg.end());
        // Each end's fv is one 1.0 at the record's own row: kept sparse
        // (`EndNz`), not as two dense n_basis rows per record (momwire#1541).
        End b, a;
        std::copy(r.before, r.before + 3, b.pt);
        b.sign = -1.0;
        std::copy(r.after, r.after + 3, a.pt);
        a.sign = +1.0;
        ax.ends.push_back(b);
        ax.ends.push_back(a);
        EndNz nz;
        nz.idx.push_back(r.m);
        nz.val.push_back(1.0);
        ax.nz.push_back(nz);
        ax.nz.push_back(nz);
    }
    ax.F = to_csr(n_basis, off, trip);
    ax.Fd = to_csr(n_basis, off, {});
    return ax;
}

// `_crossing_path_axis(geom, tents, side)`: the medium's own tents whole,
// each crossing tent's live half (the knot its shared endpoint).
RAxis crossing_path_axis(const Front &f, const std::vector<std::pair<int64_t, int>> &tents, bool below) {
    std::vector<char> mine(static_cast<size_t>(f.n_seg), 0);
    for (int64_t w = 0; w < f.n_wires; w++)
        if ((f.media_below[static_cast<size_t>(w)] != 0) == below)
            for (int64_t g = f.seg_offsets[w]; g < f.seg_offsets[w + 1]; g++) mine[static_cast<size_t>(g)] = 1;
    std::set<int64_t> crossing;
    for (const auto &t : tents) crossing.insert(t.first);
    auto cent = [&](int64_t s, double *o) {
        const double half = 0.5 * f.seg_h[static_cast<size_t>(s)];
        for (int k = 0; k < 3; k++) o[k] = f.seg_p0[3 * s + k] + half * f.seg_t[3 * s + k];
    };
    std::vector<Rec> recs;
    for (int64_t m = 0; m < f.n_basis; m++) {
        const int64_t sa = f.wing_seg[2 * m], sb = f.wing_seg[2 * m + 1];
        int halves = -1;  // -1 none, 0 both, 1 A, 2 B
        if (crossing.count(m)) {
            const int alive = mine[static_cast<size_t>(sa)] ? 0 : 1;
            halves = alive == 0 ? 1 : 2;
        } else if (mine[static_cast<size_t>(sa)]) {
            halves = 0;
        }
        if (halves < 0) continue;
        Rec r;
        r.m = m;
        double ca[3], cb[3], knot[3];
        cent(sa, ca);
        cent(sb, cb);
        {
            const double along = f.wing_rise.p[2 * m] ? f.seg_h[static_cast<size_t>(sa)] : 0.0;
            for (int k = 0; k < 3; k++) knot[k] = f.seg_p0[3 * sa + k] + along * f.seg_t[3 * sa + k];
        }
        const double ga = f.wing_sigma[2 * m], gb = f.wing_sigma[2 * m + 1];
        auto push = [&](const double *p, double g, int64_t s) {
            r.pts.insert(r.pts.end(), p, p + 3);
            for (int k = 0; k < 3; k++) r.tans.push_back(g * f.seg_t[3 * s + k]);
            r.wts.push_back(0.5 * f.seg_h[static_cast<size_t>(s)]);
            r.seg.push_back(s);
        };
        if (halves == 0) {
            push(ca, ga, sa);
            push(cb, gb, sb);
            std::copy(ca, ca + 3, r.before);
            std::copy(cb, cb + 3, r.after);
        } else if (halves == 1) {
            push(ca, ga, sa);
            std::copy(ca, ca + 3, r.before);
            std::copy(knot, knot + 3, r.after);
        } else {
            push(cb, gb, sb);
            std::copy(knot, knot + 3, r.before);
            std::copy(cb, cb + 3, r.after);
        }
        recs.push_back(std::move(r));
    }
    return path_test_axis(f.n_basis, recs);
}

// `axis_data(ctx, seg_idx, grade_near_plane=True, growth=2.0, panel_order=8,
// q=12)` with razor's tent polynomials.
RAxis axis_data(const Ctx &c, const std::vector<int64_t> &seg_idx, double a_wire) {
    const Front &f = *c.f;
    RAxis ax;
    ax.n_basis = f.n_basis;
    std::vector<double> xg, wg, gx, gw;
    leggauss(12, xg, wg);
    leggauss(8, gx, gw);
    const double growth = 2.0;
    std::vector<double> u_phys;
    std::map<int64_t, std::pair<int64_t, int64_t>> runs;  // seg -> (start, count)
    for (int64_t g : seg_idx) {
        const double *sl = &f.seg_p0[3 * g];
        const double *sr = &c.seg_r[3 * g];
        const double h = f.seg_h[static_cast<size_t>(g)];
        const double *tang = &f.seg_t[3 * g];
        const bool touch_lo = std::fabs(sl[2] - c.gz) < PLANE_TOL;
        const bool touch_hi = std::fabs(sr[2] - c.gz) < PLANE_TOL;
        const double d_lo = std::fabs(sl[2] - c.gz), d_hi = std::fabs(sr[2] - c.gz);
        std::vector<double> u, w;
        const int64_t factor = c.near_factor.empty() ? 1 : c.near_factor[static_cast<size_t>(g)];
        if (touch_lo || touch_hi) {
            graded_u(h, !touch_lo, a_wire, growth, gx, gw, u, w);
        } else if (std::max(d_lo, d_hi) > 2.0 * std::min(d_lo, d_hi)) {
            const double d = std::min(d_lo, d_hi);
            graded_u(h, !(d_lo <= d_hi), std::max(d, a_wire), growth, gx, gw, u, w);
        } else if (factor > 1) {
            // momwire#2354 follow-up: a plain segment near the other medium
            // takes the field form's raised order (`near_plane_factor`)
            std::vector<double> xr, wr;
            leggauss(12 * factor, xr, wr);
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
        runs[g] = {static_cast<int64_t>(ax.w.size()), static_cast<int64_t>(u.size())};
        for (size_t k = 0; k < u.size(); k++) {
            const double s = u[k] / h;
            for (int q = 0; q < 3; q++) ax.nodes.push_back(sl[q] + s * (sr[q] - sl[q]));
            for (int q = 0; q < 3; q++) ax.t.push_back(tang[q]);
            ax.w.push_back(w[k]);
            ax.segof.push_back(g);
            u_phys.push_back(u[k]);
        }
    }
    // `_basis_samples`: every live wing's polynomial and derivative at its
    // segment's nodes; `seg_rows`.
    std::vector<std::tuple<int64_t, int64_t, double>> tf, tfd;
    for (int64_t m = 0; m < f.n_basis; m++)
        for (int j = 0; j < 2; j++) {
            const double c0 = c.polys[static_cast<size_t>(4 * m + 2 * j)];
            const double c1 = c.polys[static_cast<size_t>(4 * m + 2 * j + 1)];
            if (!(c0 != 0.0 || c1 != 0.0)) continue;
            const int64_t seg = f.wing_seg[2 * m + j];
            auto it = runs.find(seg);
            if (it == runs.end()) continue;
            for (int64_t k = 0; k < it->second.second; k++) {
                const int64_t node = it->second.first + k;
                const double u = u_phys[static_cast<size_t>(node)];
                double fv = 0.0;
                fv += c0 * 1.0;
                fv += c1 * u;
                double fdv = 0.0;
                fdv += (1.0 * c1) * 1.0;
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
    ax.F = to_csr(f.n_basis, n_nodes, tf);
    ax.Fd = to_csr(f.n_basis, n_nodes, tfd);
    // The ends table (`_end_values`): every wire whose first segment is on
    // the axis, its two ends where some basis is nonzero.
    std::set<int64_t> on_axis(seg_idx.begin(), seg_idx.end());
    for (int64_t w = 0; w < f.n_wires; w++) {
        const int64_t first = f.seg_offsets[w], last = f.seg_offsets[w + 1] - 1;
        if (!on_axis.count(first)) continue;
        for (int pass = 0; pass < 2; pass++) {
            const int64_t gseg = pass == 0 ? first : last;
            const double hh = f.seg_h[static_cast<size_t>(gseg)];
            const double u = pass == 0 ? 0.0 : hh;
            End e;
            e.sign = pass == 0 ? -1.0 : 1.0;
            for (int q = 0; q < 3; q++)
                e.pt[q] = f.seg_p0[3 * gseg + q] + (u / hh) * (c.seg_r[3 * gseg + q] - f.seg_p0[3 * gseg + q]);
            e.fv.assign(static_cast<size_t>(f.n_basis), 0.0);
            bool any = false;
            for (int j = 0; j < 2; j++)
                for (int64_t m = 0; m < f.n_basis; m++) {
                    if (f.wing_seg[2 * m + j] != gseg) continue;
                    const double c0 = c.polys[static_cast<size_t>(4 * m + 2 * j)];
                    const double c1 = c.polys[static_cast<size_t>(4 * m + 2 * j + 1)];
                    if (!(c0 != 0.0 || c1 != 0.0)) continue;
                    double acc = 0.0;
                    acc = acc + c0 * 1.0;
                    acc = acc + c1 * u;
                    e.fv[static_cast<size_t>(m)] += acc;
                }
            for (double v : e.fv) any |= v != 0.0;
            if (any) {
                // Kept sparse (`EndNz`): the entries the folds read, in
                // ascending row order, each `fv != 0.0`.
                EndNz nz;
                for (size_t m = 0; m < e.fv.size(); m++)
                    if (e.fv[m] != 0.0) {
                        nz.idx.push_back(static_cast<int64_t>(m));
                        nz.val.push_back(e.fv[m]);
                    }
                std::vector<double>().swap(e.fv);
                ax.ends.push_back(std::move(e));
                ax.nz.push_back(std::move(nz));
            }
        }
    }
    return ax;
}

// One cross block, compact (momwire#1541): only the entries the fold
// `Z[rows, cols] -= t` reads, row-major (|rows| x |cols|). `rpos` / `cpos`
// map a basis to its local row / column (-1: not folded). Every kept entry
// sees the operations the whole (n x n) block gave it, in the same order;
// the rest were computed and dropped, so leaving them out moves no bit.
struct Block {
    std::vector<int64_t> rpos, cpos;
    std::vector<int64_t> rows, cols;  // local index -> basis
    std::vector<cd> v;
    void shape(int64_t n_basis, const std::vector<int64_t> &r, const std::vector<int64_t> &cc) {
        rows = r;
        cols = cc;
        rpos.assign(static_cast<size_t>(n_basis), -1);
        cpos.assign(static_cast<size_t>(n_basis), -1);
        for (size_t i = 0; i < rows.size(); i++) rpos[static_cast<size_t>(rows[i])] = static_cast<int64_t>(i);
        for (size_t j = 0; j < cols.size(); j++) cpos[static_cast<size_t>(cols[j])] = static_cast<int64_t>(j);
        v.assign(rows.size() * cols.size(), cd(0.0, 0.0));
    }
    cd *at(int64_t r_basis, int64_t c_basis) {
        const int64_t r = rpos[static_cast<size_t>(r_basis)], q = cpos[static_cast<size_t>(c_basis)];
        if (r < 0 || q < 0) return nullptr;
        return &v[static_cast<size_t>(r) * cols.size() + static_cast<size_t>(q)];
    }
};

// The main sandwich's node pairs per window (momwire#1541): the grid tables
// are formed a window of A's nodes at a time, never over the whole grid.
constexpr size_t SANDWICH_WINDOW_PAIRS = size_t(1) << 21;
// Up to this many node pairs, pass 1 keeps every pair's memo index (4 bytes
// a pair, 16 MB at the cap) and pass 2 reads them instead of forming each
// pair's triple again and finding it (momwire#1956: the second `pair_row`
// and lookup were about half the block's bookkeeping). Over it, pass 2
// re-finds them a window at a time, as before.
constexpr size_t SANDWICH_KEEP_PAIRS = size_t(1) << 22;

// One (A node, B node) pair's table row, as the whole-grid fill formed it.
inline void pair_row(const Ctx &c, double a_wire, const Axis &A, const Axis &B, size_t a, size_t b,
                     double *row) {
    const double rho = std::hypot(A.nodes[3 * a] - B.nodes[3 * b], A.nodes[3 * a + 1] - B.nodes[3 * b + 1]);
    row[0] = std::hypot(rho, a_wire);
    row[1] = A.nodes[3 * a + 2] - c.gz;
    row[2] = B.nodes[3 * b + 2] - c.gz;
}

// `designed_index`'s claim over one window of the grid's rows (labels off),
// continued across windows: `rows` gathers the fresh distinct triples in
// first-appearance order over every window so far (the order one call over
// the whole grid claims them), each at index `base` + its place there, and
// `nan_rows` is the call's NaN dedup. Nothing is evaluated here:
// `claim_finish` evaluates the whole list as the one call would, because a
// triple's value can depend on which others share its exact-rho column
// (`_chunked_tables`' argument), so the evaluation must see the same set.
//
// `idx` (when given, n entries): each point's index, the one the claim
// stored or found for its triple, which is what `Memo::find` (then the NaN
// dedup's `find`) answers for it afterwards: the evaluation only fills
// values, so no key moves (momwire#1956).
void claim_window(BlockEval &be, uint32_t base, const double *re, const double *z, const double *zp,
                  size_t n, ni_eval::TripleIndex &nan_rows, std::vector<double> &rows,
                  uint32_t *idx = nullptr) {
    using ni_eval::TripleIndex;
    TripleIndex &keys = be.memo.keys();
    auto claim = [&](size_t i) {
        const double row[3] = {re[i], z[i], zp[i]};
        const uint32_t next = base + static_cast<uint32_t>(rows.size() / 3);
        bool ins = false;
        const bool nan = std::isnan(row[0]) || std::isnan(row[1]) || std::isnan(row[2]);
        const uint32_t v = nan ? nan_rows.find_or_insert(row, next, ins) : keys.find_or_insert(row, next, ins);
        if (ins) rows.insert(rows.end(), row, row + 3);
        return v;
    };
    int nt = 1;
#if defined(_OPENMP)
    nt = team(be, n);
    nt = std::min(nt, omp_get_max_threads());
    if (n < 16384) nt = 1;
    if (nt > 1) {
        // As `designed_index`: each chunk's points deduplicated on their own,
        // then claimed in chunk order at their first appearance, which is the
        // serial walk's order. No memo lookup first (momwire#1541): a triple
        // an earlier window claimed is found by the claim itself, once per
        // chunk-distinct triple rather than once per point.
        // With `idx`, each point first holds its chunk-local index, then
        // the index its chunk's first appearance claimed.
        std::vector<std::vector<size_t>> first(static_cast<size_t>(nt));
        #pragma omp parallel for schedule(static, 1) num_threads(nt)
        for (int ch = 0; ch < nt; ch++) {
            const size_t i0 = n * static_cast<size_t>(ch) / static_cast<size_t>(nt);
            const size_t i1 = n * static_cast<size_t>(ch + 1) / static_cast<size_t>(nt);
            TripleIndex li;
            li.reserve((i1 - i0) / 8);
            std::vector<size_t> &fc = first[static_cast<size_t>(ch)];
            for (size_t i = i0; i < i1; i++) {
                const double row[3] = {re[i], z[i], zp[i]};
                bool ins = false;
                const uint32_t local = li.find_or_insert(row, static_cast<uint32_t>(fc.size()), ins);
                if (ins) fc.push_back(i);
                if (idx) idx[i] = local;
            }
        }
        std::vector<std::vector<uint32_t>> claimed(static_cast<size_t>(nt));
        for (int ch = 0; ch < nt; ch++) {
            std::vector<uint32_t> &cl = claimed[static_cast<size_t>(ch)];
            cl.reserve(first[static_cast<size_t>(ch)].size());
            for (size_t i : first[static_cast<size_t>(ch)]) cl.push_back(claim(i));
        }
        if (idx) {
            #pragma omp parallel for schedule(static, 1) num_threads(nt)
            for (int ch = 0; ch < nt; ch++) {
                const size_t i0 = n * static_cast<size_t>(ch) / static_cast<size_t>(nt);
                const size_t i1 = n * static_cast<size_t>(ch + 1) / static_cast<size_t>(nt);
                const std::vector<uint32_t> &cl = claimed[static_cast<size_t>(ch)];
                for (size_t i = i0; i < i1; i++) idx[i] = cl[idx[i]];
            }
        }
        return;
    }
#else
    (void)nt;
#endif
    for (size_t i = 0; i < n; i++) {
        const uint32_t v = claim(i);
        if (idx) idx[i] = v;
    }
}

// Pass 1's claim over the WHOLE grid by its structure (momwire#1956), when
// that is cheap: `claim_window` over every window, the same calls in the same
// order, without forming or hashing every pair's triple.
//
// A pair's triple is (hypot(rho, a), z, z'), rho from the two nodes' (x, y):
// so A nodes sharing (x, y) (a vertical wire's) share every pair's rho, and
// the triple is a function of (A's z class, the key (re, z') of A's (x, y)
// group against B's node). The keys are found once per (group, B node), the
// z classes once per A node, and the walk over the grid in row-major order
// reads a dense table of (z class, key) instead of a hash. A table entry is
// claimed at its first appearance, from that pair's own row, so the memo
// sees `claim_window`'s find_or_insert of each distinct triple's first pair,
// in first-appearance order, and nothing else: the same keys, indices,
// fresh rows and NaN dedup, bit for bit. The z classes and the keys compare
// as the memo does (each component's `x + 0.0` bits), and a group's members
// differ at most in the sign of a zero coordinate, which `hypot` does not
// see, so a (z class, key) entry is exactly one of the memo's triples.
//
// False (nothing claimed) when the structure does not pay: fewer than two A
// nodes a group, or a table over SANDWICH_KEEP_PAIRS entries; the caller then
// claims window by window. `idx` as `claim_window`'s, over the whole grid.
bool claim_grouped(const Ctx &c, BlockEval &be, double a_wire, const Axis &A, const Axis &B, uint32_t base,
                   ni_eval::TripleIndex &nan_rows, std::vector<double> &rows, uint32_t *idx) {
    using ni_eval::TripleIndex;
    const size_t nA = A.n_nodes(), nB = B.n_nodes();
    if (nA == 0 || nB == 0) return false;
    // A's (x, y) groups (first node of each) and z classes, keyed as the
    // memo keys its components.
    std::vector<uint32_t> ga(nA), za(nA);
    std::vector<size_t> grep;
    size_t n_z = 0;
    {
        TripleIndex gi, zi;
        for (size_t a = 0; a < nA; a++) {
            bool ins = false;
            const double kxy[3] = {A.nodes[3 * a], A.nodes[3 * a + 1], 0.0};
            ga[a] = gi.find_or_insert(kxy, static_cast<uint32_t>(grep.size()), ins);
            if (ins) grep.push_back(a);
            const double kz[3] = {A.nodes[3 * a + 2] - c.gz, 0.0, 0.0};
            za[a] = zi.find_or_insert(kz, static_cast<uint32_t>(n_z), ins);
            if (ins) n_z++;
        }
    }
    const size_t G = grep.size();
    if (2 * G > nA || G * nB > SANDWICH_KEEP_PAIRS) return false;
    // Each (group, B node)'s key (re, z'), as `pair_row` forms them.
    std::vector<uint32_t> kid(G * nB);
    size_t n_k = 0;
    {
        std::vector<double> re(G * nB);
        const std::ptrdiff_t ng = static_cast<std::ptrdiff_t>(G);
        const int nt = team(be, G * nB);
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
#else
        (void)nt;
#endif
        for (std::ptrdiff_t g = 0; g < ng; g++) {
            const size_t a = grep[static_cast<size_t>(g)];
            for (size_t b = 0; b < nB; b++) {
                double row[3];
                pair_row(c, a_wire, A, B, a, b, row);
                re[static_cast<size_t>(g) * nB + b] = row[0];
            }
        }
        TripleIndex ki;
        ki.reserve(G * nB / 4);
        for (size_t g = 0; g < G; g++)
            for (size_t b = 0; b < nB; b++) {
                bool ins = false;
                const double k3[3] = {re[g * nB + b], B.nodes[3 * b + 2] - c.gz, 0.0};
                kid[g * nB + b] = ki.find_or_insert(k3, static_cast<uint32_t>(n_k), ins);
                if (ins) n_k++;
            }
        if (n_z * n_k > SANDWICH_KEEP_PAIRS) return false;
    }
    // The walk, in `claim_window`'s order (a * nB + b).
    TripleIndex &keys = be.memo.keys();
    std::vector<uint32_t> tab(n_z * n_k, TripleIndex::NONE);
    for (size_t a = 0; a < nA; a++) {
        const uint32_t *kr = &kid[static_cast<size_t>(ga[a]) * nB];
        uint32_t *tr = &tab[static_cast<size_t>(za[a]) * n_k];
        uint32_t *ir = idx ? idx + a * nB : nullptr;
        for (size_t b = 0; b < nB; b++) {
            uint32_t &t = tr[kr[b]];
            if (t == TripleIndex::NONE) {
                double row[3];
                pair_row(c, a_wire, A, B, a, b, row);
                const uint32_t next = base + static_cast<uint32_t>(rows.size() / 3);
                bool ins = false;
                const bool nan = std::isnan(row[0]) || std::isnan(row[1]) || std::isnan(row[2]);
                t = nan ? nan_rows.find_or_insert(row, next, ins) : keys.find_or_insert(row, next, ins);
                if (ins) rows.insert(rows.end(), row, row + 3);
            }
            if (ir) ir[b] = t;
        }
    }
    return true;
}

// The rows one evaluation batch takes (whole exact-rho columns, so a batch
// can run over by its last column).
constexpr size_t EVAL_BATCH_ROWS = size_t(1) << 18;

// The claimed rows evaluated and appended to the memo, as `designed_index`
// ends: their values written straight into the memo's own storage, and
// evaluated a batch of whole exact-rho COLUMNS at a time (momwire#1541), not
// in one call over every row, whose internals held several copies of the
// values beside the memo's.
//
// Why a batch of whole columns is the one call's bits: every row is either
// served from a sheet or by the column twin. A sheet row is interpolated at
// its own point from a sheet grown by whole strips, each new cell evaluated
// as its own columns, so how far a call grows it moves no cell. A twin row
// is its exact-rho column's: the column's rule (its cache key, from the
// column's own members' smallest z - z') and its members' own sums, so the
// column moves no bit wherever its members sit, as long as they arrive
// together and in their order. Batches take the columns in the one call's
// first-seen order, each column's members in claim order. With
// momwire#1860 L5 (`crossing_table`) on, a call decides from its own row
// count whether it takes the table, so the rows stay ONE call.
void claim_finish(BlockEval &be, std::vector<double> &rows, size_t room) {
    const size_t m = rows.size() / 3;
    if (m == 0) return;
    Six *vals = be.memo.grow_values(m, room);
    const ni_eval::SheetPlan *plan = be.memo.have_plan ? &be.memo.plan : nullptr;
    if (m <= EVAL_BATCH_ROWS || ni_eval::active_features().crossing_table) {
        ni_eval::evaluate_fresh(be.ev, rows.data(), m, nullptr, plan, be.memo.cache.get(), vals);
        std::vector<double>().swap(rows);
        return;
    }
    // The columns (exact rho, -0.0 == 0.0) in first-seen order, and each
    // row's: members chained in claim order.
    std::vector<uint32_t> head, tail, next(m, ni_eval::TripleIndex::NONE);
    {
        ni_eval::TripleIndex col_of;  // keyed (rho, 0, 0): `x + 0.0` bits
        for (size_t i = 0; i < m; i++) {
            const double key[3] = {rows[3 * i], 0.0, 0.0};
            bool ins = false;
            const uint32_t c = col_of.find_or_insert(key, static_cast<uint32_t>(head.size()), ins);
            if (ins) {
                head.push_back(static_cast<uint32_t>(i));
                tail.push_back(static_cast<uint32_t>(i));
            } else {
                next[tail[c]] = static_cast<uint32_t>(i);
                tail[c] = static_cast<uint32_t>(i);
            }
        }
    }
    std::vector<uint32_t>().swap(tail);
    std::vector<double> sub;
    std::vector<uint32_t> at;
    std::vector<Six> got;
    size_t c = 0;
    while (c < head.size()) {
        sub.clear();
        at.clear();
        for (; c < head.size() && at.size() < EVAL_BATCH_ROWS; c++)
            for (uint32_t i = head[c]; i != ni_eval::TripleIndex::NONE; i = next[i]) {
                sub.insert(sub.end(), &rows[3 * static_cast<size_t>(i)], &rows[3 * static_cast<size_t>(i)] + 3);
                at.push_back(i);
            }
        got.resize(at.size());
        ni_eval::evaluate_fresh(be.ev, sub.data(), at.size(), nullptr, plan, be.memo.cache.get(), got.data());
        for (size_t k = 0; k < at.size(); k++) vals[at[k]] = got[k];
    }
    std::vector<double>().swap(rows);
}

// y[c] += a * key(tab[ix[c]]): `axpy_gather` over one key of the memo's
// values read in place (momwire#1541: no plane copies of them), the same
// product and sum per part.
void axpy_gather_key(cd *__restrict y, const Six *__restrict tab, int key, const uint32_t *__restrict ix,
                     double a, size_t n) {
    double *__restrict yd = reinterpret_cast<double *>(y);
    const double *__restrict td = reinterpret_cast<const double *>(tab) + 2 * key;
    for (size_t cc = 0; cc < n; cc++) {
        const size_t k = 2 * static_cast<size_t>(ni_eval::N_KEYS) * static_cast<size_t>(ix[cc]);
        yd[2 * cc] = yd[2 * cc] + a * td[k];
        yd[2 * cc + 1] = yd[2 * cc + 1] + a * td[k + 1];
    }
}

// The same over `k2 V + dzpW`, each part formed as the plane held it.
void axpy_gather_x(cd *__restrict y, const Six *__restrict tab, double k2sq, const uint32_t *__restrict ix,
                   double a, size_t n) {
    double *__restrict yd = reinterpret_cast<double *>(y);
    const double *__restrict tv = reinterpret_cast<const double *>(tab) + 2 * K_V;
    const double *__restrict tx = reinterpret_cast<const double *>(tab) + 2 * K_DZPW;
    for (size_t cc = 0; cc < n; cc++) {
        const size_t k = 2 * static_cast<size_t>(ni_eval::N_KEYS) * static_cast<size_t>(ix[cc]);
        const double xr = k2sq * tv[k] + tx[k], xi = k2sq * tv[k + 1] + tx[k + 1];
        yd[2 * cc] = yd[2 * cc] + a * xr;
        yd[2 * cc + 1] = yd[2 * cc + 1] + a * xi;
    }
}

// `_main_sandwich(ctx, A, B, ...)` with the plan: the (nA basis x nB basis)
// block of the five-term contraction, times c1 (zero outside rA x rB, then
// times c1 as numpy multiplies the whole block), written into `T`: entry
// (A row, B row) at T(A row, B row), or at T(B row, A row) when `transposed`
// (the reversed block, `_main_sandwich(ctx, Q, P).T`).
//
// momwire#1541: the grid tables are never held whole. Pass 1 forms them a
// window of A's nodes at a time and only CLAIMS each window's fresh triples
// (`claim_window`), so the memo ends holding the triples, in the order, the
// whole-grid `designed_index` gave it, and their values from the same one
// evaluation. Pass 2 forms, a window of rA's rows at a time, only the table
// rows (A nodes) those rows read, each pair's index found in the memo, and
// contracts each row as before. The memo, its key planes and every
// contracted entry are therefore the whole-grid route's bits.
void main_sandwich(const Ctx &c, BlockEval &be, double a_wire, const Axis &A, const Axis &B, Block &T,
                   bool transposed, size_t room) {
    const size_t nA = A.n_nodes(), nB = B.n_nodes();
    // The sheet plan, once per fill, from the node pairs.
    {
        std::vector<double> pa(A.nodes), pb(B.nodes);
        for (size_t i = 0; i < nA; i++) pa[3 * i + 2] -= c.gz;
        for (size_t i = 0; i < nB; i++) pb[3 * i + 2] -= c.gz;
        be.memo.plan = ni_eval::sheet_plan(c.k_p, c.k_m, {ni_eval::NodePair{pa.data(), nA, pb.data(), nB}}, a_wire);
        be.memo.have_plan = true;
    }
    const size_t per = std::max<size_t>(1, SANDWICH_WINDOW_PAIRS / std::max<size_t>(1, nB));
    ni_eval::TripleIndex nan_rows;
    // Every pair's memo index from pass 1 (row-major, a * nB + b), or empty.
    const bool keep = nA * nB <= SANDWICH_KEEP_PAIRS;
    std::vector<uint32_t> kept(keep ? nA * nB : 0);
    // Pass 1: every pair's triple claimed, window by window, in row-major
    // grid order (a * nB + b), then the one evaluation.
    {
        const uint32_t base = static_cast<uint32_t>(be.memo.size());
        std::vector<double> fresh, re, z, zp;
        const bool grouped = claim_grouped(c, be, a_wire, A, B, base, nan_rows, fresh, keep ? kept.data() : nullptr);
        for (size_t a0 = 0; a0 < nA && !grouped; a0 += per) {
            const size_t a1 = std::min(nA, a0 + per), m = (a1 - a0) * nB;
            re.resize(m);
            z.resize(m);
            zp.resize(m);
            const std::ptrdiff_t na = static_cast<std::ptrdiff_t>(a1 - a0);
            const int nt = team(be, m);
#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
#else
            (void)nt;
#endif
            for (std::ptrdiff_t ap = 0; ap < na; ap++) {
                const size_t a = a0 + static_cast<size_t>(ap);
                for (size_t b = 0; b < nB; b++) {
                    const size_t q = static_cast<size_t>(ap) * nB + b;
                    double row[3];
                    pair_row(c, a_wire, A, B, a, b, row);
                    re[q] = row[0];
                    z[q] = row[1];
                    zp[q] = row[2];
                }
            }
            claim_window(be, base, re.data(), z.data(), zp.data(), m, nan_rows, fresh,
                         keep ? kept.data() + a0 * nB : nullptr);
        }
        std::vector<double>().swap(re);
        std::vector<double>().swap(z);
        std::vector<double>().swap(zp);
        // The end terms append their own fresh values after these: room for
        // as many as they have pairs, at most this evaluation's count again
        // (the capacity a doubling would have taken, without its copy).
        claim_finish(be, fresh, std::min(room, fresh.size() / 3));
    }
    const double k2sq = c.k_p * c.k_p;
    const std::vector<int64_t> rA = support_rows(A), rB = support_rows(B);
    const std::array<CSR, 4> P = row_weights(A, rA), Q = row_weights(B, rB);
    // The four keys the contraction reads, gathered from the memo's values
    // in place (they were copied into one plane each); `k2 V + dzpW` is a
    // function of the value alone, formed as its plane was.
    const Six *MV = be.memo.size() ? &be.memo.at(0) : nullptr;
    // Pass 2, a window of rA's rows at a time: the A nodes those rows read
    // (their four weight rows' columns), each one's table row of memo
    // indices, then each row's left products (`left_products_gathered`'s
    // sums, six (nB) rows) into the thread's own buffer and `combine_rows`
    // against Q's rows: ((((T0 + T1) + T2) + T3) + T4) - T5.
    static const int qsel[6] = {0, 1, 2, 3, 2, 3};
    const size_t nr = rA.size();
    std::vector<int64_t> slot(nA, -1);
    std::vector<size_t> need;
    std::vector<uint32_t> K;
    size_t i0 = 0;
    while (i0 < nr) {
        // The window: rows while their nodes fit (at least one row); with
        // `kept`, every row at once, reading A node a's indices at a * nB.
        need.clear();
        size_t i1 = i0;
        if (keep) i1 = nr;
        while (i1 < nr) {
            size_t added = 0;
            for (int pm = 0; pm < 4; pm++) {
                const CSR &M = P[static_cast<size_t>(pm)];
                for (int64_t jj = M.indptr[i1]; jj < M.indptr[i1 + 1]; jj++) {
                    const size_t node = static_cast<size_t>(M.indices[static_cast<size_t>(jj)]);
                    if (slot[node] < 0) {
                        slot[node] = static_cast<int64_t>(need.size());
                        need.push_back(node);
                        added++;
                    }
                }
            }
            i1++;
            if (i1 > i0 + 1 && need.size() > per) {
                // This row overflowed the window: hand it to the next one.
                for (size_t k = need.size() - added; k < need.size(); k++) slot[need[k]] = -1;
                need.resize(need.size() - added);
                i1--;
                break;
            }
            if (need.size() >= per) break;
        }
        // The window's table rows: each pair's memo index (a NaN row's from
        // the claim's own NaN dedup, as `designed_index` answered it).
        if (!keep) K.resize(need.size() * nB);
        if (!keep) {
            const std::ptrdiff_t nnp = static_cast<std::ptrdiff_t>(need.size());
            const int nt = team(be, need.size() * nB);
#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
#else
            (void)nt;
#endif
            for (std::ptrdiff_t u = 0; u < nnp; u++) {
                const size_t a = need[static_cast<size_t>(u)];
                uint32_t *kr = &K[static_cast<size_t>(u) * nB];
                for (size_t b = 0; b < nB; b++) {
                    double row[3];
                    pair_row(c, a_wire, A, B, a, b, row);
                    uint32_t ix = be.memo.find(row);
                    if (ix == ni_eval::TripleIndex::NONE) ix = nan_rows.find(row);
                    kr[b] = ix;
                }
            }
        }
        if (std::find(K.begin(), K.end(), ni_eval::TripleIndex::NONE) != K.end())
            throw std::runtime_error("razor crossing: a table pair missing from the memo (momwire#1541)");
        // A's node `node`'s table row: its kept indices, or the window's.
        const uint32_t *Kb = keep ? kept.data() : K.data();
        const auto row_of = [&](int64_t node) -> const uint32_t * {
            const size_t at = keep ? static_cast<size_t>(node) : static_cast<size_t>(slot[static_cast<size_t>(node)]);
            return &Kb[at * nB];
        };
        const std::ptrdiff_t w0 = static_cast<std::ptrdiff_t>(i0), w1 = static_cast<std::ptrdiff_t>(i1);
        const int nt = team(be, (i1 - i0) * nB);
#if defined(_OPENMP)
        #pragma omp parallel num_threads(nt) if (nt > 1)
#else
        (void)nt;
#endif
        {
        std::vector<cd> Lrow(6 * nB);
#if defined(_OPENMP)
        #pragma omp for schedule(dynamic)
#endif
        for (std::ptrdiff_t ip = w0; ip < w1; ip++) {
            const size_t i = static_cast<size_t>(ip);
            std::fill(Lrow.begin(), Lrow.end(), cd(0.0, 0.0));
            cd *L[6];
            for (int m = 0; m < 6; m++) L[m] = &Lrow[static_cast<size_t>(m) * nB];
            for (int pm = 0; pm < 3; pm++) {
                const CSR &M = P[static_cast<size_t>(pm)];
                for (int64_t jj = M.indptr[i]; jj < M.indptr[i + 1]; jj++) {
                    const double a = M.data[static_cast<size_t>(jj)];
                    const uint32_t *kx = row_of(M.indices[static_cast<size_t>(jj)]);
                    if (pm < 2) {
                        axpy_gather_key(L[pm], MV, K_U, kx, a, nB);
                    } else {
                        axpy_gather_x(L[2], MV, k2sq, kx, a, nB);
                        axpy_gather_key(L[3], MV, K_W, kx, a, nB);
                    }
                }
            }
            const CSR &M = P[3];
            for (int64_t jj = M.indptr[i]; jj < M.indptr[i + 1]; jj++) {
                const double a = M.data[static_cast<size_t>(jj)];
                const uint32_t *kx = row_of(M.indices[static_cast<size_t>(jj)]);
                axpy_gather_key(L[4], MV, K_W, kx, a, nB);
                axpy_gather_key(L[5], MV, K_V, kx, a, nB);
            }
            for (size_t j = 0; j < rB.size(); j++) {
                cd *dst = transposed ? T.at(rB[j], rA[i]) : T.at(rA[i], rB[j]);
                if (dst == nullptr) continue;
                double tr[6], ti[6];
                for (int m = 0; m < 6; m++) {
                    const CSR &Mq = Q[static_cast<size_t>(qsel[m])];
                    csr_row_dot(Mq.indices.data(), Mq.data.data(), Mq.indptr[j], Mq.indptr[j + 1],
                                reinterpret_cast<const double *>(L[m]), tr[m], ti[m]);
                }
                *dst = cd(((((tr[0] + tr[1]) + tr[2]) + tr[3]) + tr[4]) - tr[5],
                          ((((ti[0] + ti[1]) + ti[2]) + ti[3]) + ti[4]) - ti[5]);
            }
        }
        }
        for (size_t node : need) slot[node] = -1;
        i0 = i1;
    }
    {
        const std::ptrdiff_t nt2 = static_cast<std::ptrdiff_t>(T.v.size());
        const int ntc = team(be, T.v.size());
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) num_threads(ntc) if (ntc > 1)
#else
        (void)ntc;
#endif
        for (std::ptrdiff_t q = 0; q < nt2; q++) T.v[static_cast<size_t>(q)] = np_cmul(T.v[static_cast<size_t>(q)], c.c1);
    }
}

// The team cap: MOMWIRE_THREADS clamped to the CPUs the affinity mask
// allows, else one per physical core in the mask (`_cpu_count.h`). The block's
// values do not depend on it (`team`: disjoint outputs, serial order each).
int n_physical_threads() { return mw::cpu::pool_threads(); }

// The (end, line node) pairs `add_end_terms_kept(R, C)` asks tables of: a
// bound on the fresh values it adds to the block's memo.
size_t end_pairs(const RAxis &R, const RAxis &C) {
    return R.ends.size() * C.n_nodes() + C.ends.size() * R.n_nodes();
}

// ---------------------------------------------------------------------------
// The opt-in feature `crossing_cheb`: the cross blocks from one crossing table
// a fill builds (`ni_eval::CrossingCheb`), contracted directly -- every (test
// node, source node) pair read from the table and folded into its row's sums
// at once: no triple memo, no claim, no sheet plan.
//
// The quadrature is the shipped one but in one place: a source segment whose
// centre is CHEB_FAR or more of its own lengths from the test point takes
// CHEB_NQ plain Gauss nodes instead of its graded ones. The grading serves a
// source near a crossing node or the interface; across a far segment the
// kernel is smooth. Measured on the invented 32-radial deck: 3 nodes on a
// 0.15 m segment reach 7.8e-10 (key-scaled) on every pair at D/L >= 13, and
// Zin at (FAR 6, NQ 3) sits 1.5e-11 from (FAR 26, NQ 4), 1.1e-11 on the
// 64-radial deck.
constexpr double CHEB_FAR = 6.0;
constexpr int CHEB_NQ = 3;

// The fill's cancel flag, read inside a parallel loop: a loop that sees it
// skips its remaining work and, past the region (an exception may not leave
// one), throws the column twin's own abort.
inline bool cheb_cancelled(uintptr_t flag) {
    const volatile int32_t *p = reinterpret_cast<const volatile int32_t *>(flag);
    return p != nullptr && *p != 0;
}
// The end loop's batch, in ends: two basis-length vectors an end are what it
// holds at once.
constexpr size_t CHEB_END_BATCH = 256;

// The table's extents (rho_eff, z, d): every row the cross blocks and the node
// charges form pairs a point of an above segment with one of a below segment
// (quadrature nodes, wire ends, T2 endpoints, crossing nodes), so the
// segments' endpoints bound the horizontal distance, the height and the
// depth; the largest radius is folded into rho as the rows fold theirs.
std::array<double, 3> cheb_extents(const Ctx &c) {
    const Front &f = *c.f;
    double lo[2][2], hi[2][2];
    for (int s = 0; s < 2; s++)
        for (int a = 0; a < 2; a++) {
            lo[s][a] = HUGE_VAL;
            hi[s][a] = -HUGE_VAL;
        }
    double z = 0.0, d = 0.0, a_max = 0.0;
    for (int64_t w = 0; w < f.n_wires; w++) {
        const int s = f.media_below[static_cast<size_t>(w)] != 0;
        a_max = std::max(a_max, f.radius_per_wire[static_cast<size_t>(w)]);
        for (int64_t g = f.seg_offsets[w]; g < f.seg_offsets[w + 1]; g++)
            for (const double *p : {&f.seg_p0[3 * g], &c.seg_r[3 * g]}) {
                for (int a = 0; a < 2; a++) {
                    lo[s][a] = std::min(lo[s][a], p[a]);
                    hi[s][a] = std::max(hi[s][a], p[a]);
                }
                if (s)
                    d = std::max(d, c.gz - p[2]);
                else
                    z = std::max(z, p[2] - c.gz);
            }
    }
    double span[2];
    for (int a = 0; a < 2; a++)
        span[a] = std::max(std::fabs(hi[0][a] - lo[1][a]), std::fabs(hi[1][a] - lo[0][a]));
    // one part in 1e9 over, so a row on the boundary is inside
    const double pad = 1.0 + 1e-9;
    return {std::hypot(std::hypot(span[0], span[1]), a_max) * pad, z * pad, d * pad};
}

// The source axis with CHEB_NQ Gauss nodes on every segment of `seg_idx`
// (no grading, no ends), its nodes, tangents, weights, segments and basis
// samples (F, Fd) formed as `axis_data` forms the graded axis's.
RAxis axis_coarse(const Ctx &c, const std::vector<int64_t> &seg_idx) {
    const Front &f = *c.f;
    RAxis ax;
    ax.n_basis = f.n_basis;
    std::vector<double> xg, wg;
    leggauss(CHEB_NQ, xg, wg);
    std::vector<double> u_phys;
    std::map<int64_t, std::pair<int64_t, int64_t>> runs;  // seg -> (start, count)
    for (int64_t g : seg_idx) {
        const double *sl = &f.seg_p0[3 * g];
        const double *sr = &c.seg_r[3 * g];
        const double h = f.seg_h[static_cast<size_t>(g)];
        const double *tang = &f.seg_t[3 * g];
        runs[g] = {static_cast<int64_t>(ax.w.size()), static_cast<int64_t>(CHEB_NQ)};
        for (int k = 0; k < CHEB_NQ; k++) {
            const double u = h * 0.5 * (xg[static_cast<size_t>(k)] + 1.0);
            const double s = u / h;
            for (int q = 0; q < 3; q++) ax.nodes.push_back(sl[q] + s * (sr[q] - sl[q]));
            for (int q = 0; q < 3; q++) ax.t.push_back(tang[q]);
            ax.w.push_back(0.5 * h * wg[static_cast<size_t>(k)]);
            ax.segof.push_back(g);
            u_phys.push_back(u);
        }
    }
    std::vector<std::tuple<int64_t, int64_t, double>> tf, tfd;
    for (int64_t m = 0; m < f.n_basis; m++)
        for (int j = 0; j < 2; j++) {
            const double c0 = c.polys[static_cast<size_t>(4 * m + 2 * j)];
            const double c1 = c.polys[static_cast<size_t>(4 * m + 2 * j + 1)];
            if (!(c0 != 0.0 || c1 != 0.0)) continue;
            const int64_t seg = f.wing_seg[2 * m + j];
            auto it = runs.find(seg);
            if (it == runs.end()) continue;
            for (int64_t k = 0; k < it->second.second; k++) {
                const int64_t node = it->second.first + k;
                tf.emplace_back(m, node, c0 + c1 * u_phys[static_cast<size_t>(node)]);
                tfd.emplace_back(m, node, c1);
            }
            ax.seg_rows[seg].push_back(m);
        }
    const int64_t n_nodes = static_cast<int64_t>(ax.w.size());
    ax.F = to_csr(f.n_basis, n_nodes, tf);
    ax.Fd = to_csr(f.n_basis, n_nodes, tfd);
    return ax;
}

// A source segment's runs on the graded line and on the coarse one (each
// contiguous: `axis_data` and `axis_coarse` lay a segment's nodes out
// together), its centre and its length.
struct SegRun {
    int64_t f0, fn, c0, cn;
    double ctr[3], h;
};

std::vector<SegRun> seg_runs(const Ctx &c, const Axis &S, const Axis &Sc) {
    const Front &f = *c.f;
    std::vector<SegRun> out;
    std::map<int64_t, size_t> at;
    for (size_t k = 0; k < S.n_nodes(); k++) {
        const int64_t g = S.segof[k];
        auto it = at.find(g);
        if (it == at.end()) {
            SegRun r{static_cast<int64_t>(k), 0, -1, 0, {0.0, 0.0, 0.0}, f.seg_h[static_cast<size_t>(g)]};
            for (int q = 0; q < 3; q++) r.ctr[q] = 0.5 * (f.seg_p0[3 * g + q] + c.seg_r[3 * g + q]);
            it = at.emplace(g, out.size()).first;
            out.push_back(r);
        }
        out[it->second].fn++;
    }
    for (size_t k = 0; k < Sc.n_nodes(); k++) {
        SegRun &r = out[at.at(Sc.segof[k])];
        if (r.c0 < 0) r.c0 = static_cast<int64_t>(k);
        r.cn++;
    }
    return out;
}

inline bool cheb_near(const double *x, const SegRun &r) {
    const double d0 = x[0] - r.ctr[0], d1 = x[1] - r.ctr[1], d2 = x[2] - r.ctr[2];
    return std::sqrt(d0 * d0 + d1 * d1 + d2 * d2) < CHEB_FAR * r.h;
}

// The rows of the point `x` (its z relative to the plane `xz`) against a
// source line, appended to `rows`: per segment its graded nodes when near
// (`cheb_near`), else its coarse ones. `x_above`: x is the above point (z) and
// the line below (z'), else the reverse. A line node's z is `sz` / `scz` (the
// end loops' `end_line_z`) when given, else its own, as the shipped sandwich
// forms it. `slot` (when given) takes a graded node's index or a coarse node's
// `nf` + index; `near` (when given) the segments taken graded. A mark pass and
// its contraction both form their rows here, so they ask the same rows.
void cheb_line_rows(const Ctx &c, double a_wire, const double *x, double xz, bool x_above,
                    const std::vector<SegRun> &segs, const Axis &S, const Axis &Sc, const std::vector<double> *sz,
                    const std::vector<double> *scz, std::vector<double> &rows, std::vector<int64_t> *slot,
                    std::vector<size_t> *near) {
    const int64_t nf = static_cast<int64_t>(S.n_nodes());
    for (size_t ri = 0; ri < segs.size(); ri++) {
        const SegRun &r = segs[ri];
        const bool is_near = cheb_near(x, r);
        if (is_near && near) near->push_back(ri);
        const Axis &ax = is_near ? S : Sc;
        const std::vector<double> *lz = is_near ? sz : scz;
        const int64_t s0 = is_near ? r.f0 : r.c0, sn = is_near ? r.fn : r.cn;
        for (int64_t q = s0; q < s0 + sn; q++) {
            const double *xs = &ax.nodes[3 * static_cast<size_t>(q)];
            const double qz = lz ? (*lz)[static_cast<size_t>(q)] : xs[2] - c.gz;
            rows.push_back(std::hypot(std::hypot(x[0] - xs[0], x[1] - xs[1]), a_wire));
            rows.push_back(x_above ? xz : qz);
            rows.push_back(x_above ? qz : xz);
            if (slot) slot->push_back(is_near ? q : nf + q);
        }
    }
}

// ---------------------------------------------------------------------------
// The table's distinct rows, read once (momwire#2379)
//
// A fill reads its crossing table at "sites", each a mark, one prepare, then
// the reads: a main block's (`main_cheb`) and each end batch's
// (`end_vectors_cheb`). A site's rows repeat heavily: a test node is read by
// every basis row it supports, and a symmetric deck forms one (rho_eff, z, z')
// from many pairs of points (92-95 % of the reads on momwire#2379's decks).
//
// Why a gathered row has the bits of the read it replaces: a row's value is
// `CrossingCheb::rows` of the row's bits against the boxes and twin rows the
// table holds, and a box or a twin row, once prepared, never changes (a box's
// nodes are fixed by the twin call that built it; a twin row is kept as first
// evaluated). So the one read of a distinct row, made after the prepare of
// the first site that asks it, is every later read of that row too.
//
// Why the table's state is the shipped route's: every site still marks, then
// prepares, before it reads, and marks only the rows no earlier site asked. A
// row an earlier site asked is in a box that site's prepare built, or among
// the twin rows it evaluated, and `mark` passes over both; so each prepare
// builds the boxes and twin rows it built when every row was marked. New rows
// are marked in the order they first appear, the order the shipped mark pass
// meets them at one thread, so the twin is handed the same spelling of a key
// `row_key` folds (-0.0 / 0.0).
//
// Rows are keyed here by their bits, -0.0 and 0.0 apart: two spellings are
// two reads, each as spelled.
//
// The distinct rows and each site's gather map are a function of the geometry
// alone (no wavenumber reaches a row; the box layout does, through |k_m|, but
// a row's box is found when it is read, not planned), and the drop-in builds
// its solver anew at every frequency of a sweep, so a fill's plan is kept
// process-wide, keyed as the anchors key theirs (`same_vectors`). Each site
// holds the inputs its rows are a function of, and a fill reading through a
// kept plan checks each site's against its own, bit for bit, before it reads:
// a key that missed an input costs that fill the shipped reads from that site
// on (counted, `plan_mismatch`), never a wrong row.

// The four keys the contractions read of a row's six: U, V, W, dzpW.
using Four = std::array<cd, 4>;

// One site's plan. Its rows come in groups (a main block's test nodes, an end
// batch's distinct ends), each group's rows in the order `cheb_line_rows` (or
// the end loop) forms them.
struct PlanSite {
    std::vector<uint64_t> in;    // the inputs the rows are a function of, as bits
    std::vector<uint64_t> goff;  // per group its first row in `id` (groups + 1)
    std::vector<uint32_t> id;    // per row, its distinct row
    std::vector<uint64_t> near;  // per group `words` words: the segments read graded
    size_t words = 0;
    uint32_t lo = 0, hi = 0;  // the distinct rows this site asks first
    size_t bytes() const {
        return 8 * (in.capacity() + goff.capacity() + near.capacity()) + 4 * id.capacity() + sizeof(*this);
    }
};

struct RowPlan {
    std::vector<PlanSite> sites;
    std::vector<double> rows;  // the distinct rows (n, 3), in the order first asked
    size_t bytes() const {
        size_t b = 8 * rows.capacity() + sizeof(*this);
        for (const PlanSite &s : sites) b += s.bytes();
        return b;
    }
};

// What a fill's plan may hold, its dictionary and values included, and what
// the kept plans may hold together: past it a fill reads the shipped way from
// the site that would pass it on, and a plan is not kept. The buried memory
// bound is 512 MB; the anchors take up to 256 MB of it.
constexpr size_t ROW_PLAN_MEMORY_BYTES = size_t(192) << 20;
// The plans kept at once: a sweep reads one geometry's, and a process that
// moves on (an optimiser, a server's next deck) leaves at most this many
// behind, the least recently read dropped first.
constexpr size_t ROW_PLANS_KEPT = 2;
// Rows deduplicated in one pass: the pass's scratch is ~40 bytes a row.
constexpr size_t ROW_PLAN_CHUNK = size_t(1) << 18;

std::atomic<bool> g_row_plan_on{true};  // TEST-ONLY false: every site reads the shipped way
struct RowPlanTally {
    std::atomic<int64_t> sites_built{0}, sites_kept{0}, fallbacks{0}, mismatches{0}, plans_kept{0};
    std::atomic<int64_t> rows_asked{0}, rows_read{0};
};
RowPlanTally g_row_plan_tally;

std::shared_ptr<const RowPlan> plan_find(const Front &f);
void plan_keep(const Front &f, std::shared_ptr<const RowPlan> p);
void plan_drop(const Front &f);

inline uint64_t dbits(double x) {
    uint64_t u;
    std::memcpy(&u, &x, 8);
    return u;
}

inline uint64_t row_hash(uint64_t a, uint64_t b, uint64_t c) {
    uint64_t h = a * 0x9E3779B97F4A7C15ull;
    h ^= (b + 0x632BE59BD9B4E019ull) * 0xC2B2AE3D27D4EB4Full;
    h = (h << 23) | (h >> 41);
    h ^= (c + 0x165667B19E3779F9ull) * 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ull;
    return h ^ (h >> 33);
}

// The fill's distinct rows so far, by bits: PARTS open-addressed tables, a
// row's by its hash's top bits, so a pass works each part on one thread, in
// row order, with no lock and no atomic.
class RowDict {
  public:
    static constexpr int PART_BITS = 8;
    static constexpr size_t PARTS = size_t(1) << PART_BITS;
    static constexpr uint64_t EMPTY = ~uint64_t(0);
    static size_t part(uint64_t h) { return static_cast<size_t>(h >> (64 - PART_BITS)); }

    // The value held for row (a, b, c) in part p, or EMPTY after holding v.
    uint64_t find_or_put(size_t p, uint64_t h, uint64_t a, uint64_t b, uint64_t c, uint64_t v) {
        Part &P = parts_[p];
        if (2 * (P.used + 1) > P.s.size()) grow(P);
        const size_t mask = P.s.size() - 1;
        for (size_t i = static_cast<size_t>(h) & mask;; i = (i + 1) & mask) {
            Slot &s = P.s[i];
            if (s.v == EMPTY) {
                s = Slot{a, b, c, v};
                P.used++;
                return EMPTY;
            }
            if (s.a == a && s.b == b && s.c == c) return s.v;
        }
    }
    // Replaces the value of a row part p holds.
    void set(size_t p, uint64_t h, uint64_t a, uint64_t b, uint64_t c, uint64_t v) {
        Part &P = parts_[p];
        const size_t mask = P.s.size() - 1;
        for (size_t i = static_cast<size_t>(h) & mask;; i = (i + 1) & mask) {
            Slot &s = P.s[i];
            if (s.a == a && s.b == b && s.c == c && s.v != EMPTY) {
                s.v = v;
                return;
            }
        }
    }
    size_t bytes() const {
        size_t b = 0;
        for (const Part &P : parts_) b += sizeof(Slot) * P.s.capacity();
        return b;
    }

  private:
    struct Slot {
        uint64_t a, b, c, v;
    };
    struct Part {
        std::vector<Slot> s;
        size_t used = 0;
    };
    static void grow(Part &P) {
        std::vector<Slot> old;
        old.swap(P.s);
        P.s.assign(std::max<size_t>(64, 2 * old.size()), Slot{0, 0, 0, EMPTY});
        const size_t mask = P.s.size() - 1;
        for (const Slot &s : old) {
            if (s.v == EMPTY) continue;
            size_t i = static_cast<size_t>(row_hash(s.a, s.b, s.c)) & mask;
            while (P.s[i].v != EMPTY) i = (i + 1) & mask;
            P.s[i] = s;
        }
    }
    std::array<Part, PARTS> parts_;
};

// One pass over n rows `R` ((n, 3), a run of whole groups): each row's
// distinct row into `id`, the rows no earlier pass held appended to `out`
// ((m, 3)) in the order they first appear. The ids are a function of the
// rows' order alone: every part takes its rows in row order, and a new row's
// id is its first appearance's rank, whatever the team.
void dedup_pass(RowDict &D, const double *R, size_t n, uint32_t *id, std::vector<double> &out, int nt) {
    constexpr uint64_t LOCAL = uint64_t(1) << 63;  // a value naming this pass's row, not yet an id
    const size_t base = out.size() / 3;
    if (base + n >= (uint64_t(1) << 32)) throw std::logic_error("crossing: a fill's distinct rows overflow 32 bits");
    std::vector<uint64_t> h(n), ref(n);
    std::vector<uint8_t> first(n, 0);
    const size_t P = RowDict::PARTS;
    const size_t nb = static_cast<size_t>(nt);
    std::vector<size_t> cnt(nb * P, 0);
    // the rows by part, each part's in row order: blocks of rows counted
    // apart, then each block's rows placed after the earlier blocks'
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static, 1) num_threads(nt) if (nt > 1)
#endif
    for (std::ptrdiff_t bk = 0; bk < static_cast<std::ptrdiff_t>(nb); bk++) {
        const size_t i0 = n * static_cast<size_t>(bk) / nb, i1 = n * static_cast<size_t>(bk + 1) / nb;
        size_t *c = &cnt[static_cast<size_t>(bk) * P];
        for (size_t i = i0; i < i1; i++) {
            const double *r = R + 3 * i;
            h[i] = row_hash(dbits(r[0]), dbits(r[1]), dbits(r[2]));
            c[RowDict::part(h[i])]++;
        }
    }
    std::vector<size_t> at(nb * P), pstart(P + 1, 0);
    {
        size_t s = 0;
        for (size_t p = 0; p < P; p++) {
            pstart[p] = s;
            for (size_t bk = 0; bk < nb; bk++) {
                at[bk * P + p] = s;
                s += cnt[bk * P + p];
            }
        }
        pstart[P] = s;
    }
    std::vector<uint32_t> order(n);
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static, 1) num_threads(nt) if (nt > 1)
#endif
    for (std::ptrdiff_t bk = 0; bk < static_cast<std::ptrdiff_t>(nb); bk++) {
        const size_t i0 = n * static_cast<size_t>(bk) / nb, i1 = n * static_cast<size_t>(bk + 1) / nb;
        size_t *a = &at[static_cast<size_t>(bk) * P];
        for (size_t i = i0; i < i1; i++) order[a[RowDict::part(h[i])]++] = static_cast<uint32_t>(i);
    }
    // each part on one thread: a row held from an earlier pass reads its id;
    // a new one is held as LOCAL | its first appearance
    std::vector<std::vector<uint32_t>> fresh(P);
#if defined(_OPENMP)
    #pragma omp parallel for schedule(dynamic, 4) num_threads(nt) if (nt > 1)
#endif
    for (std::ptrdiff_t pp = 0; pp < static_cast<std::ptrdiff_t>(P); pp++) {
        const size_t p = static_cast<size_t>(pp);
        for (size_t q = pstart[p]; q < pstart[p + 1]; q++) {
            const size_t i = order[q];
            const double *r = R + 3 * i;
            const uint64_t v = D.find_or_put(p, h[i], dbits(r[0]), dbits(r[1]), dbits(r[2]), LOCAL | i);
            if (v == RowDict::EMPTY) {
                ref[i] = LOCAL | i;
                first[i] = 1;
                fresh[p].push_back(static_cast<uint32_t>(i));
            } else {
                ref[i] = v;
            }
        }
    }
    // a first appearance's rank among the first appearances
    std::vector<uint32_t> rank(n);
    std::vector<size_t> bsum(nb + 1, 0);
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static, 1) num_threads(nt) if (nt > 1)
#endif
    for (std::ptrdiff_t bk = 0; bk < static_cast<std::ptrdiff_t>(nb); bk++) {
        const size_t i0 = n * static_cast<size_t>(bk) / nb, i1 = n * static_cast<size_t>(bk + 1) / nb;
        size_t s = 0;
        for (size_t i = i0; i < i1; i++) s += first[i];
        bsum[static_cast<size_t>(bk) + 1] = s;
    }
    for (size_t bk = 0; bk < nb; bk++) bsum[bk + 1] += bsum[bk];
    out.resize(3 * (base + bsum[nb]));
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static, 1) num_threads(nt) if (nt > 1)
#endif
    for (std::ptrdiff_t bk = 0; bk < static_cast<std::ptrdiff_t>(nb); bk++) {
        const size_t i0 = n * static_cast<size_t>(bk) / nb, i1 = n * static_cast<size_t>(bk + 1) / nb;
        size_t s = bsum[static_cast<size_t>(bk)];
        for (size_t i = i0; i < i1; i++)
            if (first[i]) {
                rank[i] = static_cast<uint32_t>(s++);
                std::memcpy(&out[3 * (base + rank[i])], R + 3 * i, 3 * sizeof(double));
            }
    }
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
#endif
    for (std::ptrdiff_t ip = 0; ip < static_cast<std::ptrdiff_t>(n); ip++) {
        const size_t i = static_cast<size_t>(ip);
        id[i] = static_cast<uint32_t>((ref[i] & LOCAL) ? base + rank[ref[i] & ~LOCAL] : ref[i]);
    }
    // the new rows' ids into the dictionary, for the passes after this one
#if defined(_OPENMP)
    #pragma omp parallel for schedule(dynamic, 4) num_threads(nt) if (nt > 1)
#endif
    for (std::ptrdiff_t pp = 0; pp < static_cast<std::ptrdiff_t>(P); pp++) {
        const size_t p = static_cast<size_t>(pp);
        for (uint32_t i : fresh[p]) {
            const double *r = R + 3 * i;
            D.set(p, h[i], dbits(r[0]), dbits(r[1]), dbits(r[2]), base + rank[i]);
        }
    }
}

// How a site forms its rows, per group: `count` its row count (and, with
// words > 0, the segments it reads graded as bits), `form` its rows as the
// shipped mark pass forms them (and those segments, as `cheb_line_rows`'s
// `near`).
struct SiteRows {
    size_t groups = 0, words = 0;
    std::function<size_t(size_t, uint64_t *)> count;
    std::function<void(size_t, std::vector<double> &, std::vector<size_t> *)> form;
};

// A fill's reads through a plan: a kept plan's, or one this fill builds.
class RowReads {
  public:
    RowReads(bool on, std::shared_ptr<const RowPlan> kept) : on_(on), kept_(std::move(kept)) {
        if (on_ && !kept_) building_.reset(new RowPlan);
    }
    bool on() const { return on_; }
    bool building() const { return on_ && building_ != nullptr; }

    // The site's plan, its new rows marked, prepared and read; or null, and
    // nothing done, for the shipped reads.
    const PlanSite *site(ni_eval::CrossingCheb &cheb, const BlockEval &be, std::vector<uint64_t> &&in,
                         const SiteRows &how) {
        if (!on_) return nullptr;
        const PlanSite *s = nullptr;
        if (kept_) {
            if (cursor_ >= kept_->sites.size() || kept_->sites[cursor_].in != in) {
                g_row_plan_tally.mismatches.fetch_add(1, std::memory_order_relaxed);
                stale_ = true;
                return off();
            }
            s = &kept_->sites[cursor_++];
            g_row_plan_tally.sites_kept.fetch_add(1, std::memory_order_relaxed);
        } else {
            s = build(be, std::move(in), how);
            if (s == nullptr) return off();
            g_row_plan_tally.sites_built.fetch_add(1, std::memory_order_relaxed);
        }
        const std::vector<double> &rows = kept_ ? kept_->rows : building_->rows;
        mark_and_read(cheb, be, rows, s->lo, s->hi);
        g_row_plan_tally.rows_asked.fetch_add(static_cast<int64_t>(s->id.size()), std::memory_order_relaxed);
        return s;
    }
    const Four &val(uint32_t i) const { return vals_[i]; }

    // After the fill's last site: the plan built kept, or a kept one that
    // did not fit this fill dropped.
    void finish(const Front &f) {
        if (kept_ && (stale_ || cursor_ != kept_->sites.size())) {
            if (!stale_) g_row_plan_tally.mismatches.fetch_add(1, std::memory_order_relaxed);
            plan_drop(f);
        }
        if (!on_ || !building_) return;
        building_->rows.shrink_to_fit();
        plan_keep(f, std::shared_ptr<const RowPlan>(building_.release()));
    }

  private:
    const PlanSite *off() {
        if (on_) g_row_plan_tally.fallbacks.fetch_add(1, std::memory_order_relaxed);
        on_ = false;
        building_.reset();
        dict_.reset();
        return nullptr;
    }

    size_t bytes() const {
        return (building_ ? building_->bytes() : 0) + (dict_ ? dict_->bytes() : 0) + sizeof(Four) * vals_.capacity();
    }

    PlanSite *build(const BlockEval &be, std::vector<uint64_t> &&in, const SiteRows &how) {
        if (!dict_) dict_.reset(new RowDict);
        RowPlan &plan = *building_;
        plan.sites.emplace_back();
        PlanSite &s = plan.sites.back();
        s.in = std::move(in);
        s.words = how.words;
        const size_t G = how.groups;
        s.goff.assign(G + 1, 0);
        s.near.assign(G * how.words, 0);
        const int ntg = team(be, G * 4096);
#if defined(_OPENMP)
        #pragma omp parallel for schedule(dynamic, 64) num_threads(ntg) if (ntg > 1)
#endif
        for (std::ptrdiff_t gp = 0; gp < static_cast<std::ptrdiff_t>(G); gp++) {
            const size_t g = static_cast<size_t>(gp);
            s.goff[g + 1] = how.count(g, how.words ? &s.near[g * how.words] : nullptr);
        }
        for (size_t g = 0; g < G; g++) s.goff[g + 1] += s.goff[g];
        const size_t n = s.goff[G];
        // the site's ids first; its distinct rows (their bits, values and
        // dictionary slots) are counted as each pass finds them
        if (bytes() + 4 * n > ROW_PLAN_MEMORY_BYTES) return nullptr;
        s.id.resize(n);
        s.lo = static_cast<uint32_t>(plan.rows.size() / 3);
        std::vector<double> R;
        for (size_t g0 = 0; g0 < G;) {
            size_t g1 = g0 + 1;
            while (g1 < G && s.goff[g1 + 1] - s.goff[g0] <= ROW_PLAN_CHUNK) g1++;
            const size_t m = s.goff[g1] - s.goff[g0];
            R.resize(3 * m);
            const int nt = team(be, m);
            std::atomic<bool> bad{false};
#if defined(_OPENMP)
            #pragma omp parallel num_threads(nt) if (nt > 1)
#endif
            {
                std::vector<double> rows;
                std::vector<size_t> near;
#if defined(_OPENMP)
                #pragma omp for schedule(dynamic, 16)
#endif
                for (std::ptrdiff_t gp = static_cast<std::ptrdiff_t>(g0); gp < static_cast<std::ptrdiff_t>(g1); gp++) {
                    const size_t g = static_cast<size_t>(gp);
                    rows.clear();
                    near.clear();
                    how.form(g, rows, how.words ? &near : nullptr);
                    // the count and the bits are the rows' own
                    bool same = rows.size() == 3 * (s.goff[g + 1] - s.goff[g]);
                    if (how.words) {
                        std::vector<uint64_t> w(how.words, 0);
                        for (size_t ri : near) w[ri >> 6] |= uint64_t(1) << (ri & 63);
                        same = same && std::equal(w.begin(), w.end(), s.near.begin() + static_cast<std::ptrdiff_t>(g * how.words));
                    }
                    if (!same) {
                        bad.store(true);
                        continue;
                    }
                    std::copy(rows.begin(), rows.end(), R.begin() + static_cast<std::ptrdiff_t>(3 * (s.goff[g] - s.goff[g0])));
                }
            }
            if (bad.load()) throw std::logic_error("crossing: a site's rows are not the ones its plan counted");
            dedup_pass(*dict_, R.data(), m, &s.id[s.goff[g0]], plan.rows, team(be, m));
            if (plan.bytes() + dict_->bytes() + sizeof(Four) * (plan.rows.size() / 3) > ROW_PLAN_MEMORY_BYTES)
                return nullptr;
            g0 = g1;
        }
        s.hi = static_cast<uint32_t>(plan.rows.size() / 3);
        return &s;
    }

    // The rows [lo, hi) marked, in order, then one prepare, then read.
    void mark_and_read(ni_eval::CrossingCheb &cheb, const BlockEval &be, const std::vector<double> &rows, size_t lo,
                       size_t hi) {
        const size_t m = hi - lo;
        const int nt = team(be, m);
        {
            // each block's marks apart, joined in block order: the twin's
            // rows in the order of the rows
            std::vector<ni_eval::CrossingCheb::Need> part(static_cast<size_t>(nt));
#if defined(_OPENMP)
            #pragma omp parallel for schedule(static, 1) num_threads(nt) if (nt > 1)
#endif
            for (int b = 0; b < nt; b++) {
                const size_t i0 = lo + m * static_cast<size_t>(b) / static_cast<size_t>(nt);
                const size_t i1 = lo + m * static_cast<size_t>(b + 1) / static_cast<size_t>(nt);
                part[static_cast<size_t>(b)] = cheb.need();
                cheb.mark(&rows[3 * i0], i1 - i0, part[static_cast<size_t>(b)]);
            }
            ni_eval::CrossingCheb::Need all = cheb.need();
            for (auto &p : part) ni_eval::CrossingCheb::merge(all, p);
            cheb.prepare(all);
        }
        if (vals_.size() < hi) vals_.resize(kept_ ? kept_->rows.size() / 3 : hi);
        const uintptr_t cancel = be.ev.cancel_flag;
        std::atomic<bool> stop{false};
        constexpr size_t BLK = 256;
        const std::ptrdiff_t nblk = static_cast<std::ptrdiff_t>((m + BLK - 1) / BLK);
#if defined(_OPENMP)
        #pragma omp parallel num_threads(nt) if (nt > 1)
#endif
        {
            std::vector<Six> six(BLK);
#if defined(_OPENMP)
            #pragma omp for schedule(dynamic, 4)
#endif
            for (std::ptrdiff_t b = 0; b < nblk; b++) {
                if (stop.load(std::memory_order_relaxed) || cheb_cancelled(cancel)) {
                    stop.store(true, std::memory_order_relaxed);
                    continue;
                }
                const size_t i0 = lo + static_cast<size_t>(b) * BLK, i1 = std::min(hi, i0 + BLK);
                cheb.rows(&rows[3 * i0], i1 - i0, six.data());
                for (size_t i = i0; i < i1; i++) {
                    const Six &K = six[i - i0];
                    vals_[i] = Four{{K[K_U], K[K_V], K[K_W], K[K_DZPW]}};
                }
            }
        }
        if (stop.load()) throw ni_core::Aborted();
        g_row_plan_tally.rows_read.fetch_add(static_cast<int64_t>(m), std::memory_order_relaxed);
    }

    bool on_;
    std::shared_ptr<const RowPlan> kept_;
    std::unique_ptr<RowPlan> building_;
    std::unique_ptr<RowDict> dict_;
    std::vector<Four> vals_;
    size_t cursor_ = 0;
    bool stale_ = false;
};

// The bits of a site's inputs, in a fixed order.
struct InBits {
    std::vector<uint64_t> v;
    void d(double x) { v.push_back(dbits(x)); }
    void i(int64_t x) { v.push_back(static_cast<uint64_t>(x)); }
    void ds(const std::vector<double> &x) {
        i(static_cast<int64_t>(x.size()));
        for (double y : x) d(y);
    }
    void segs(const std::vector<SegRun> &s) {
        i(static_cast<int64_t>(s.size()));
        for (const SegRun &r : s) {
            i(r.f0);
            i(r.fn);
            i(r.c0);
            i(r.cn);
            for (int q = 0; q < 3; q++) d(r.ctr[q]);
            d(r.h);
        }
    }
};

// The segments `cheb_line_rows` reads graded from x, as bits, and its row count.
size_t line_count(const double *x, const std::vector<SegRun> &segs, uint64_t *bits) {
    size_t n = 0;
    for (size_t ri = 0; ri < segs.size(); ri++) {
        const bool is_near = cheb_near(x, segs[ri]);
        if (is_near) bits[ri >> 6] |= uint64_t(1) << (ri & 63);
        n += static_cast<size_t>(is_near ? segs[ri].fn : segs[ri].cn);
    }
    return n;
}

inline bool bit(const uint64_t *w, size_t i) { return (w[i >> 6] >> (i & 63)) & 1u; }

// `main_sandwich`'s block, contracted directly. Per test row i, each of its
// test nodes t (weights w0..w3 in its four weight rows) reads its row of
// every source node it pairs with and adds, per source slot s,
//   acc[s] += (w0 U, w1 U, w2 (k^2 V + dzpW) + w3 W, w2 W - w3 V),
// then row i's entry at source row j is sum_k Q_k[j, :] . acc[:, k]: the
// five-term combine of the shipped sandwich regrouped by the source weight it
// multiplies (the combine is symmetric in which axis is the test one, so the
// reversed block needs no other form). Slots of graded nodes no test node of
// the row took are zero and skipped. Times c1.
// `restricted` (momwire#2323): T holds a restricted fill's kept rows only; the
// mark pass still takes every test node (the table's state is the square
// fill's), and a row T does not hold is not contracted. With the replay off
// (`crossing_cheb_set_preload`, a test's hook) the mark pass takes the held
// rows' nodes alone, as a restricted fill would that did not replay.
void main_cheb(const Ctx &c, ni_eval::CrossingCheb &cheb, const BlockEval &be, double a_wire, const Axis &A,
               const Axis &B, Block &T, bool transposed, const Axis &Sc, bool restricted = false,
               bool replay_rows = true, RowReads *reads = nullptr) {
    const Axis &S = transposed ? A : B;  // the source (graded) line
    const Axis &X = transposed ? B : A;  // the test (path) axis
    const bool x_above = !transposed;
    const Front &f = *c.f;
    const double k2sq = c.k_p * c.k_p;
    const std::vector<int64_t> rX = support_rows(X), rS = support_rows(S);
    const std::array<CSR, 4> PX = row_weights(X, rX), PS = row_weights(S, rS), PC = row_weights(Sc, rS);
    const size_t nf = S.n_nodes(), nslot = nf + Sc.n_nodes();
    const std::vector<SegRun> segs = seg_runs(c, S, Sc);
    // Each source row's segments, as indices into `segs` (-1: none).
    std::vector<std::array<int64_t, 2>> jseg(rS.size(), {{-1, -1}});
    {
        std::map<int64_t, size_t> run_of;
        for (size_t r = 0; r < segs.size(); r++) run_of[S.segof[static_cast<size_t>(segs[r].f0)]] = r;
        for (size_t j = 0; j < rS.size(); j++) {
            size_t u = 0;
            for (int w = 0; w < 2; w++) {
                auto it = run_of.find(f.wing_seg[2 * rS[j] + w]);
                if (it != run_of.end()) jseg[j][u++] = static_cast<int64_t>(it->second);
            }
        }
    }
    const std::ptrdiff_t nrX = static_cast<std::ptrdiff_t>(rX.size());
    const int nt = team(be, rX.size() * 4096);
    const uintptr_t cancel = be.ev.cancel_flag;
    std::atomic<bool> stop{false};
    // The mark pass: every test node's rows, once, then one prepare. With a
    // plan (`RowReads`), the test nodes are the site's groups and the
    // contraction gathers each node's rows from them.
    const PlanSite *ps = nullptr;
    std::vector<int64_t> group_of;  // a test node's group in `ps`, or -1
    {
        std::vector<size_t> tnodes;
        const bool replay = !restricted || (replay_rows && ni_eval::crossing_cheb_preload_on());
        for (size_t i = 0; i < rX.size(); i++)
            for (int k = 0; k < 4; k++) {
                if (!replay && T.rpos[static_cast<size_t>(rX[i])] < 0) break;
                const CSR &M = PX[static_cast<size_t>(k)];
                for (int64_t jj = M.indptr[i]; jj < M.indptr[i + 1]; jj++)
                    tnodes.push_back(static_cast<size_t>(M.indices[static_cast<size_t>(jj)]));
            }
        std::sort(tnodes.begin(), tnodes.end());
        tnodes.erase(std::unique(tnodes.begin(), tnodes.end()), tnodes.end());
        const std::ptrdiff_t ntn = static_cast<std::ptrdiff_t>(tnodes.size());
        if (reads != nullptr && reads->on()) {
            // what `cheb_line_rows` reads, for every test node
            InBits in;
            in.i(1);
            in.i(x_above);
            in.d(a_wire);
            in.d(c.gz);
            in.segs(segs);
            in.ds(S.nodes);
            in.ds(Sc.nodes);
            in.i(ntn);
            for (size_t t : tnodes) {
                in.i(static_cast<int64_t>(t));
                for (int q = 0; q < 3; q++) in.d(X.nodes[3 * t + static_cast<size_t>(q)]);
            }
            SiteRows how;
            how.groups = tnodes.size();
            how.words = (segs.size() + 63) / 64;
            how.count = [&](size_t g, uint64_t *bits) { return line_count(&X.nodes[3 * tnodes[g]], segs, bits); };
            how.form = [&](size_t g, std::vector<double> &rows, std::vector<size_t> *near) {
                const double *x = &X.nodes[3 * tnodes[g]];
                cheb_line_rows(c, a_wire, x, x[2] - c.gz, x_above, segs, S, Sc, nullptr, nullptr, rows, nullptr,
                               near);
            };
            ps = reads->site(cheb, be, std::move(in.v), how);
            if (ps != nullptr) {
                group_of.assign(X.n_nodes(), -1);
                for (size_t g = 0; g < tnodes.size(); g++) group_of[tnodes[g]] = static_cast<int64_t>(g);
            }
        }
        if (ps == nullptr) {
            ni_eval::CrossingCheb::Need all = cheb.need();
#if defined(_OPENMP)
            #pragma omp parallel num_threads(nt) if (nt > 1)
#endif
            {
                ni_eval::CrossingCheb::Need mine = cheb.need();
                std::vector<double> rows;
#if defined(_OPENMP)
                #pragma omp for schedule(dynamic, 16) nowait
#endif
                for (std::ptrdiff_t u = 0; u < ntn; u++) {
                    const double *x = &X.nodes[3 * tnodes[static_cast<size_t>(u)]];
                    rows.clear();
                    cheb_line_rows(c, a_wire, x, x[2] - c.gz, x_above, segs, S, Sc, nullptr, nullptr, rows, nullptr,
                                   nullptr);
                    cheb.mark(rows.data(), rows.size() / 3, mine);
                }
#if defined(_OPENMP)
                #pragma omp critical(mw_crossing_cheb_merge)
#endif
                ni_eval::CrossingCheb::merge(all, mine);
            }
            cheb.prepare(all);
        }
    }
#if defined(_OPENMP)
    #pragma omp parallel num_threads(nt) if (nt > 1)
#endif
    {
        std::vector<cd> acc(4 * nslot, cd(0.0, 0.0));
        std::vector<char> touched(nslot, 0), seg_near(segs.size(), 0);
        std::vector<size_t> tl, nl, near;
        std::vector<double> rows;
        std::vector<int64_t> slot;
        std::vector<Six> kv;
        std::vector<std::pair<int64_t, std::array<double, 4>>> tw;
#if defined(_OPENMP)
        #pragma omp for schedule(dynamic, 4)
#endif
        for (std::ptrdiff_t ip = 0; ip < nrX; ip++) {
            if (stop.load(std::memory_order_relaxed) || cheb_cancelled(cancel)) {
                stop.store(true, std::memory_order_relaxed);
                continue;
            }
            const size_t i = static_cast<size_t>(ip);
            if (restricted && T.rpos[static_cast<size_t>(rX[i])] < 0) continue;
            // the row's test nodes, ascending, each with its four weights
            tw.clear();
            for (int k = 0; k < 4; k++) {
                const CSR &M = PX[static_cast<size_t>(k)];
                for (int64_t jj = M.indptr[i]; jj < M.indptr[i + 1]; jj++) {
                    std::array<double, 4> w{{0.0, 0.0, 0.0, 0.0}};
                    w[static_cast<size_t>(k)] = M.data[static_cast<size_t>(jj)];
                    tw.emplace_back(M.indices[static_cast<size_t>(jj)], w);
                }
            }
            std::sort(tw.begin(), tw.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
            size_t nw = 0;
            for (size_t q = 0; q < tw.size(); q++) {
                if (nw && tw[nw - 1].first == tw[q].first) {
                    for (size_t k = 0; k < 4; k++) tw[nw - 1].second[k] += tw[q].second[k];
                } else {
                    tw[nw++] = tw[q];
                }
            }
            tw.resize(nw);
            for (const auto &tn : tw) {
                const double w0 = tn.second[0], w1 = tn.second[1], w2 = tn.second[2], w3 = tn.second[3];
                auto add = [&](size_t s, const cd &U, const cd &V, const cd &W, const cd &DZPW) {
                    const cd Xk = k2sq * V + DZPW;
                    cd *a4 = &acc[4 * s];
                    a4[0] += w0 * U;
                    a4[1] += w1 * U;
                    a4[2] += w2 * Xk + w3 * W;
                    a4[3] += w2 * W - w3 * V;
                    if (!touched[s]) {
                        touched[s] = 1;
                        tl.push_back(s);
                    }
                };
                if (ps != nullptr) {
                    // the node's rows from its group: per segment, graded or
                    // coarse as its bits say, slots as `cheb_line_rows` lays them
                    const int64_t g = group_of[static_cast<size_t>(tn.first)];
                    if (g < 0) throw std::logic_error("crossing: a test node its site did not plan");
                    const uint32_t *ids = &ps->id[ps->goff[static_cast<size_t>(g)]];
                    const uint64_t *bits = &ps->near[static_cast<size_t>(g) * ps->words];
                    size_t p = 0;
                    for (size_t ri = 0; ri < segs.size(); ri++) {
                        const SegRun &r = segs[ri];
                        const bool is_near = bit(bits, ri);
                        if (is_near && !seg_near[ri]) {
                            seg_near[ri] = 1;
                            nl.push_back(ri);
                        }
                        const int64_t s0 = is_near ? r.f0 : r.c0, sn = is_near ? r.fn : r.cn;
                        for (int64_t q = s0; q < s0 + sn; q++) {
                            const Four &K = reads->val(ids[p++]);
                            add(static_cast<size_t>(is_near ? q : static_cast<int64_t>(nf) + q), K[0], K[1], K[2],
                                K[3]);
                        }
                    }
                    if (p != ps->goff[static_cast<size_t>(g) + 1] - ps->goff[static_cast<size_t>(g)])
                        throw std::logic_error("crossing: a test node's rows are not its plan's");
                    continue;
                }
                rows.clear();
                slot.clear();
                near.clear();
                const double *x = &X.nodes[3 * static_cast<size_t>(tn.first)];
                cheb_line_rows(c, a_wire, x, x[2] - c.gz, x_above, segs, S, Sc, nullptr, nullptr, rows, &slot,
                               &near);
                for (size_t ri : near)
                    if (!seg_near[ri]) {
                        seg_near[ri] = 1;
                        nl.push_back(ri);
                    }
                const size_t m = slot.size();
                kv.resize(m);
                cheb.rows(rows.data(), m, kv.data());
                for (size_t p = 0; p < m; p++) {
                    const Six &K = kv[p];
                    add(static_cast<size_t>(slot[p]), K[K_U], K[K_V], K[K_W], K[K_DZPW]);
                }
            }
            for (size_t j = 0; j < rS.size(); j++) {
                cd *dst = T.at(rX[i], rS[j]);
                if (dst == nullptr) continue;
                const bool fine_j = (jseg[j][0] < 0 && jseg[j][1] < 0) ||
                                    (jseg[j][0] >= 0 && seg_near[static_cast<size_t>(jseg[j][0])]) ||
                                    (jseg[j][1] >= 0 && seg_near[static_cast<size_t>(jseg[j][1])]);
                cd v(0.0, 0.0);
                for (size_t k = 0; k < 4; k++) {
                    const CSR &Mf = PS[k], &Mc = PC[k];
                    if (fine_j)
                        for (int64_t jj = Mf.indptr[j]; jj < Mf.indptr[j + 1]; jj++)
                            v += Mf.data[static_cast<size_t>(jj)] *
                                 acc[4 * static_cast<size_t>(Mf.indices[static_cast<size_t>(jj)]) + k];
                    for (int64_t jj = Mc.indptr[j]; jj < Mc.indptr[j + 1]; jj++)
                        v += Mc.data[static_cast<size_t>(jj)] *
                             acc[4 * (nf + static_cast<size_t>(Mc.indices[static_cast<size_t>(jj)])) + k];
                }
                *dst = v;
            }
            for (size_t s : tl) {
                touched[s] = 0;
                for (size_t k = 0; k < 4; k++) acc[4 * s + k] = cd(0.0, 0.0);
            }
            tl.clear();
            for (size_t ri : nl) seg_near[ri] = 0;
            nl.clear();
        }
    }
    if (stop.load()) throw ni_core::Aborted();
    for (cd &v : T.v) v = np_cmul(v, c.c1);
}

// `end_vectors_each`'s vectors from the table: per end, vV = Fd (w V) and
// vW = F (w tz W) over its line, each end's rows formed by `cheb_line_rows`
// against a graded line with `coarse` given (the source line), else every
// node of the line (a path-test line, whose segments' nodes are not
// contiguous). A batch's repeated end point (a knot two bases' paths share)
// is evaluated once: its vectors depend on the point and the line alone.
// `fn(batch)` takes each batch in end order, as `end_vectors_each`'s does.
template <class P, class Fn>
void end_vectors_cheb(const Ctx &c, ni_eval::CrossingCheb &cheb, const BlockEval &be, double a_wire,
                      const std::vector<End> &ends, const Axis &line, const Axis *coarse, bool end_above,
                      const Fn &fn, const std::vector<char> *need_end = nullptr,
                      const std::vector<char> *need_node = nullptr, bool replay_rows = true,
                      RowReads *reads = nullptr) {
    // `need_end` / `need_node` (momwire#2323, a restricted fill): every end's
    // rows are still marked and prepared, so the table is the square fill's;
    // an end `need_end` leaves out gets zero vectors (no kept entry reads
    // them), and a line node `need_node` leaves out is not read (a kept row's
    // entries sum only its own nodes, in the same order).
    if (need_node != nullptr && coarse != nullptr)
        throw std::logic_error("crossing: need_node restricts a path-test line only");
    if (ends.empty()) return;
    const std::vector<double> line_z = end_line_z<P>(c, line, end_above);
    const std::vector<double> coarse_z = coarse ? end_line_z<P>(c, *coarse, end_above) : std::vector<double>{};
    std::vector<double> end_z(ends.size());
    for (size_t e = 0; e < ends.size(); e++) end_z[e] = on_plane_side(ends[e].pt[2] - c.gz, end_above, "end point");
    const std::vector<SegRun> segs = coarse ? seg_runs(c, line, *coarse) : std::vector<SegRun>{};
    // (basis, value) per node of F and Fd: a scatter per row instead of a
    // whole-line product per end
    struct Csc {
        std::vector<int64_t> ptr, row;
        std::vector<double> val;
    };
    auto csc_of = [](const CSR &M, size_t n_cols) {
        Csc o;
        o.ptr.assign(n_cols + 1, 0);
        for (int64_t r = 0; r < M.n_rows; r++)
            for (int64_t jj = M.indptr[static_cast<size_t>(r)]; jj < M.indptr[static_cast<size_t>(r) + 1]; jj++)
                o.ptr[static_cast<size_t>(M.indices[static_cast<size_t>(jj)]) + 1]++;
        for (size_t k = 0; k < n_cols; k++) o.ptr[k + 1] += o.ptr[k];
        o.row.resize(static_cast<size_t>(o.ptr[n_cols]));
        o.val.resize(o.row.size());
        std::vector<int64_t> at(o.ptr.begin(), o.ptr.end() - 1);
        for (int64_t r = 0; r < M.n_rows; r++)
            for (int64_t jj = M.indptr[static_cast<size_t>(r)]; jj < M.indptr[static_cast<size_t>(r) + 1]; jj++) {
                const size_t k = static_cast<size_t>(M.indices[static_cast<size_t>(jj)]);
                o.row[static_cast<size_t>(at[k])] = r;
                o.val[static_cast<size_t>(at[k]++)] = M.data[static_cast<size_t>(jj)];
            }
        return o;
    };
    const Csc lF = csc_of(line.F, line.n_nodes()), lFd = csc_of(line.Fd, line.n_nodes());
    const Csc cF = coarse ? csc_of(coarse->F, coarse->n_nodes()) : Csc{};
    const Csc cFd = coarse ? csc_of(coarse->Fd, coarse->n_nodes()) : Csc{};
    const int64_t nf = static_cast<int64_t>(line.n_nodes());
    // One end's rows (and each row's slot: a line node, or nf + a coarse one).
    // With the replay off (a test's hook) the marks are only the asked rows.
    const bool replay =
        (need_end == nullptr && need_node == nullptr) || (replay_rows && ni_eval::crossing_cheb_preload_on());
    auto end_rows = [&](size_t e, std::vector<double> &rows, std::vector<int64_t> *slot) {
        const End &E = ends[e];
        if (coarse) {
            cheb_line_rows(c, a_wire, E.pt, end_z[e], end_above, segs, line, *coarse, &line_z, &coarse_z, rows, slot,
                           nullptr);
            return;
        }
        for (size_t k = 0; k < line.n_nodes(); k++) {
            // the mark pass (slot null) takes every node, unless the replay is off
            if ((slot != nullptr || !replay) && need_node != nullptr && !(*need_node)[k]) continue;
            const double *q = &line.nodes[3 * k];
            rows.push_back(std::hypot(std::hypot(E.pt[0] - q[0], E.pt[1] - q[1]), a_wire));
            rows.push_back(end_above ? end_z[e] : line_z[k]);
            rows.push_back(end_above ? line_z[k] : end_z[e]);
            if (slot) slot->push_back(static_cast<int64_t>(k));
        }
    };
    std::vector<EndVec> out;
    const uintptr_t cancel = be.ev.cancel_flag;
    std::atomic<bool> stop{false};
    for (size_t g0 = 0; g0 < ends.size(); g0 += CHEB_END_BATCH) {
        if (cheb_cancelled(cancel)) throw ni_core::Aborted();
        const size_t g1 = std::min(ends.size(), g0 + CHEB_END_BATCH);
        std::vector<size_t> uniq, rep(g1 - g0);
        {
            std::map<std::array<uint64_t, 3>, size_t> seen;
            for (size_t e = g0; e < g1; e++) {
                std::array<uint64_t, 3> key;
                for (int q = 0; q < 3; q++) std::memcpy(&key[static_cast<size_t>(q)], &ends[e].pt[q], 8);
                auto it = seen.find(key);
                if (it == seen.end()) {
                    it = seen.emplace(key, uniq.size()).first;
                    uniq.push_back(e);
                }
                rep[e - g0] = it->second;
            }
        }
        const std::ptrdiff_t ne = static_cast<std::ptrdiff_t>(uniq.size());
        const int nt = team(be, uniq.size() * 4096);
        // With a plan (`RowReads`, which a fill takes only with the replay
        // on, so every distinct end's rows over every line node are marked),
        // the batch's distinct ends are the site's groups.
        const PlanSite *ps = nullptr;
        if (reads != nullptr && reads->on()) {
            if (!replay) throw std::logic_error("crossing: a planned end batch without the replay");
            // the line's inputs with the first batch (the later batches of
            // this call read the same line), each batch's ends with its own
            InBits in;
            in.i(2);
            in.i(static_cast<int64_t>(g0));
            if (g0 == 0) {
                in.i(end_above);
                in.d(a_wire);
                in.d(c.gz);
                in.ds(line.nodes);
                in.ds(line_z);
                in.i(coarse != nullptr);
                if (coarse) {
                    in.ds(coarse->nodes);
                    in.ds(coarse_z);
                    in.segs(segs);
                }
            }
            in.i(ne);
            for (size_t e : uniq) {
                for (int q = 0; q < 3; q++) in.d(ends[e].pt[q]);
                in.d(end_z[e]);
            }
            SiteRows how;
            how.groups = uniq.size();
            how.words = coarse ? (segs.size() + 63) / 64 : 0;
            how.count = [&](size_t g, uint64_t *bits) {
                return coarse ? line_count(ends[uniq[g]].pt, segs, bits) : line.n_nodes();
            };
            how.form = [&](size_t g, std::vector<double> &rows, std::vector<size_t> *near) {
                const size_t e = uniq[g];
                if (coarse) {
                    cheb_line_rows(c, a_wire, ends[e].pt, end_z[e], end_above, segs, line, *coarse, &line_z,
                                   &coarse_z, rows, nullptr, near);
                    return;
                }
                end_rows(e, rows, nullptr);
            };
            ps = reads->site(cheb, be, std::move(in.v), how);
        }
        if (ps == nullptr) {
            ni_eval::CrossingCheb::Need all = cheb.need();
#if defined(_OPENMP)
            #pragma omp parallel num_threads(nt) if (nt > 1)
#endif
            {
                ni_eval::CrossingCheb::Need mine = cheb.need();
                std::vector<double> rows;
#if defined(_OPENMP)
                #pragma omp for schedule(dynamic, 4) nowait
#endif
                for (std::ptrdiff_t ep = 0; ep < ne; ep++) {
                    if (!replay && need_end != nullptr) {
                        bool any = false;
                        for (size_t e = g0; e < g1; e++)
                            if (rep[e - g0] == static_cast<size_t>(ep) && (*need_end)[e]) any = true;
                        if (!any) continue;
                    }
                    rows.clear();
                    end_rows(uniq[static_cast<size_t>(ep)], rows, nullptr);
                    cheb.mark(rows.data(), rows.size() / 3, mine);
                }
#if defined(_OPENMP)
                #pragma omp critical(mw_crossing_cheb_merge)
#endif
                ni_eval::CrossingCheb::merge(all, mine);
            }
            cheb.prepare(all);
        }
        std::vector<EndVec> uv(uniq.size());
        std::vector<char> uneed(uniq.size(), need_end == nullptr ? 1 : 0);
        if (need_end != nullptr)
            for (size_t e = g0; e < g1; e++)
                if ((*need_end)[e]) uneed[rep[e - g0]] = 1;
#if defined(_OPENMP)
        #pragma omp parallel num_threads(nt) if (nt > 1)
#endif
        {
            std::vector<double> rows;
            std::vector<int64_t> slot;
            std::vector<Six> kv;
#if defined(_OPENMP)
            #pragma omp for schedule(dynamic, 1)
#endif
            for (std::ptrdiff_t ep = 0; ep < ne; ep++) {
                if (stop.load(std::memory_order_relaxed) || cheb_cancelled(cancel)) {
                    stop.store(true, std::memory_order_relaxed);
                    continue;
                }
                if (!uneed[static_cast<size_t>(ep)]) {
                    EndVec &ev = uv[static_cast<size_t>(ep)];
                    ev.vV.assign(static_cast<size_t>(line.F.n_rows), cd(0.0, 0.0));
                    ev.vW.assign(static_cast<size_t>(line.F.n_rows), cd(0.0, 0.0));
                    continue;
                }
                EndVec &ev = uv[static_cast<size_t>(ep)];
                ev.vV.assign(static_cast<size_t>(line.F.n_rows), cd(0.0, 0.0));
                ev.vW.assign(static_cast<size_t>(line.F.n_rows), cd(0.0, 0.0));
                auto add = [&](int64_t sl, const cd &V, const cd &W) {
                    const bool cc = sl >= nf;
                    const size_t k = static_cast<size_t>(cc ? sl - nf : sl);
                    const Axis &ax = cc ? *coarse : line;
                    const cd vv = ax.w[k] * V, ww = (ax.w[k] * ax.t[3 * k + 2]) * W;
                    const Csc &Md = cc ? cFd : lFd, &M = cc ? cF : lF;
                    for (int64_t jj = Md.ptr[k]; jj < Md.ptr[k + 1]; jj++)
                        ev.vV[static_cast<size_t>(Md.row[static_cast<size_t>(jj)])] += Md.val[static_cast<size_t>(jj)] * vv;
                    for (int64_t jj = M.ptr[k]; jj < M.ptr[k + 1]; jj++)
                        ev.vW[static_cast<size_t>(M.row[static_cast<size_t>(jj)])] += M.val[static_cast<size_t>(jj)] * ww;
                };
                if (ps != nullptr) {
                    // the end's rows from its group, slots as `end_rows` lays
                    // them; a line node `need_node` leaves out is not read
                    const size_t g = static_cast<size_t>(ep);
                    const uint32_t *ids = &ps->id[ps->goff[g]];
                    size_t p = 0;
                    if (coarse) {
                        const uint64_t *bits = &ps->near[g * ps->words];
                        for (size_t ri = 0; ri < segs.size(); ri++) {
                            const SegRun &r = segs[ri];
                            const bool is_near = bit(bits, ri);
                            const int64_t s0 = is_near ? r.f0 : r.c0, sn = is_near ? r.fn : r.cn;
                            for (int64_t q = s0; q < s0 + sn; q++) {
                                const Four &K = reads->val(ids[p++]);
                                add(is_near ? q : nf + q, K[1], K[2]);
                            }
                        }
                    } else {
                        for (size_t k = 0; k < line.n_nodes(); k++) {
                            const Four &K = reads->val(ids[p++]);
                            if (need_node != nullptr && !(*need_node)[k]) continue;
                            add(static_cast<int64_t>(k), K[1], K[2]);
                        }
                    }
                    if (p != ps->goff[g + 1] - ps->goff[g])
                        throw std::logic_error("crossing: an end's rows are not its plan's");
                    continue;
                }
                rows.clear();
                slot.clear();
                end_rows(uniq[static_cast<size_t>(ep)], rows, &slot);
                kv.resize(slot.size());
                cheb.rows(rows.data(), slot.size(), kv.data());
                for (size_t p = 0; p < slot.size(); p++) add(slot[p], kv[p][K_V], kv[p][K_W]);
            }
        }
        if (stop.load()) throw ni_core::Aborted();
        // A distinct end's vectors go to the last end of the batch at its
        // point by move, to any earlier one by copy: `uv` is not read after
        // this, and a moved vector holds the same values. Serial, two
        // basis-length vectors an end.
        std::vector<size_t> last(uniq.size());
        for (size_t e = g0; e < g1; e++) last[rep[e - g0]] = e;
        out.assign(g1 - g0, EndVec{});
        for (size_t e = g0; e < g1; e++) {
            EndVec &o = out[e - g0];
            EndVec &u = uv[rep[e - g0]];
            o.sign = ends[e].sign;
            o.fv = &ends[e].fv;
            if (last[rep[e - g0]] == e) {
                o.vV = std::move(u.vV);
                o.vW = std::move(u.vW);
            } else {
                o.vV = u.vV;
                o.vW = u.vW;
            }
        }
        fn(static_cast<const std::vector<EndVec> &>(out));
    }
}

// `add_end_terms<RazorPolicy>(c, be, a_wire, R, C, r_above, t)` (razor's: no
// corner, both loops) into the compact block (momwire#1541): E_r and E_c are
// formed only over the rows and columns `T` keeps, and the ends' fv read
// sparse (`RAxis::nz`). Every kept entry of E_r, E_c and T takes the terms
// the shared spelling gives it, in the same order (ends in end order, each
// loop's two passes, then `answer`'s two adds), so the fold reads the same
// bits; the dropped entries only fed entries the fold never reads.
//
// With `cheb` (`crossing_cheb`) the end vectors come from the table
// (`end_vectors_cheb`; `coarse`, C's coarse line, serves the row loop), the
// folds unchanged.
template <class P>
// `restricted` (momwire#2323, with `cheb`): T holds a restricted fill's kept
// rows only, so a row-loop end none of whose live rows T holds, and a line
// node of R no held row reads, are not evaluated (`end_vectors_cheb`).
void add_end_terms_kept(const Ctx &c, BlockEval &be, double a_wire, const RAxis &R, const RAxis &C,
                        bool r_above, Block &T, ni_eval::CrossingCheb *cheb = nullptr,
                        const Axis *coarse = nullptr, bool restricted = false, bool replay_rows = true,
                        RowReads *reads = nullptr) {
    const int64_t nR = R.n_basis, nC = C.n_basis;
    auto live = [](const RAxis &ax) {
        std::set<int64_t> s;
        for (const EndNz &e : ax.nz) s.insert(e.idx.begin(), e.idx.end());
        return std::vector<int64_t>(s.begin(), s.end());
    };
    const std::vector<int64_t> LA = live(R), LB = live(C);
    // The kept live rows (LA in T's rows) and live columns (LB in T's cols).
    std::vector<int64_t> la, lb;  // basis
    for (int64_t a : LA)
        if (T.rpos[static_cast<size_t>(a)] >= 0) la.push_back(a);
    for (int64_t b : LB)
        if (T.cpos[static_cast<size_t>(b)] >= 0) lb.push_back(b);
    std::vector<int64_t> posLA(static_cast<size_t>(nR), -1), posLB(static_cast<size_t>(nC), -1);
    for (size_t i = 0; i < la.size(); i++) posLA[static_cast<size_t>(la[i])] = static_cast<int64_t>(i);
    for (size_t i = 0; i < lb.size(); i++) posLB[static_cast<size_t>(lb[i])] = static_cast<int64_t>(i);
    const size_t nq = T.cols.size(), nr = T.rows.size();
    std::vector<cd> E_r(la.size() * nq, cd(0.0, 0.0));  // (la, T.cols)
    std::vector<cd> E_c(nr * lb.size(), cd(0.0, 0.0));  // (T.rows, lb)
    const cd neg_c1(-c.c1.real(), -c.c1.imag());
    // Row loop: R's ends against C's line, folded a batch of ends at a time.
    size_t e_row = 0;
    auto row_fold = [&](const std::vector<EndVec> &evs) {
        const size_t g0 = e_row;
        e_row += evs.size();
        const int nt = team(be, evs.size() * static_cast<size_t>(nC));
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static, 1) num_threads(nt) if (nt > 1)
#endif
        for (int ch = 0; ch < nt; ch++) {
            const size_t q0 = nq * static_cast<size_t>(ch) / static_cast<size_t>(nt);
            const size_t q1 = nq * static_cast<size_t>(ch + 1) / static_cast<size_t>(nt);
            for (size_t e = 0; e < evs.size(); e++) {
                const EndVec &ev = evs[e];
                const EndNz &nz = R.nz[g0 + e];
                const cd s_plus = py_prod(c.c1, cd(ev.sign, 0.0));
                const cd s_minus = py_prod(neg_c1, cd(ev.sign, 0.0));
                for (int pass = 0; pass < 2; pass++) {
                    const std::vector<cd> &vec = pass == 0 ? ev.vV : ev.vW;
                    const cd scale = pass == 0 ? s_plus : s_minus;
                    for (size_t k = 0; k < nz.idx.size(); k++) {
                        const int64_t a = posLA[static_cast<size_t>(nz.idx[k])];
                        if (a < 0) continue;
                        const double fvi = nz.val[k];
                        cd *row = &E_r[static_cast<size_t>(a) * nq];
                        for (size_t q = q0; q < q1; q++) {
                            const int64_t j = T.cols[q];
                            const cd o = np_cmul(np_cmul(cd(fvi, 0.0), vec[static_cast<size_t>(j)]), scale);
                            row[q] = cd(row[q].real() + o.real(), row[q].imag() + o.imag());
                        }
                    }
                }
            }
        }
    };
    std::vector<char> need_end, need_node;
    if (restricted) {
        if (cheb == nullptr) throw std::logic_error("crossing: a restricted block needs the table");
        need_end.assign(R.ends.size(), 0);
        for (size_t e = 0; e < R.ends.size(); e++)
            for (int64_t a : R.nz[e].idx)
                if (posLA[static_cast<size_t>(a)] >= 0) need_end[e] = 1;
        need_node.assign(R.n_nodes(), 0);
        for (int64_t r : T.rows)
            for (const CSR *M : {&R.F, &R.Fd})
                for (int64_t jj = M->indptr[static_cast<size_t>(r)]; jj < M->indptr[static_cast<size_t>(r) + 1]; jj++)
                    need_node[static_cast<size_t>(M->indices[static_cast<size_t>(jj)])] = 1;
    }
    if (cheb)
        end_vectors_cheb<P>(c, *cheb, be, a_wire, R.ends, C, coarse, r_above, row_fold,
                            restricted ? &need_end : nullptr, nullptr, replay_rows, reads);
    else
        end_vectors_each<P>(c, be, a_wire, R.ends, C, r_above, row_fold);
    // Column loop: C's ends against R's line (W, then V), batched the same way.
    size_t e_col = 0;
    auto col_fold = [&](const std::vector<EndVec> &evs) {
        const size_t g0 = e_col;
        e_col += evs.size();
        const size_t nla = la.size();
        const int nt = team(be, evs.size() * static_cast<size_t>(nR));
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static, 1) num_threads(nt) if (nt > 1)
#endif
        for (int ch = 0; ch < nt; ch++) {
            const size_t a0 = nla * static_cast<size_t>(ch) / static_cast<size_t>(nt);
            const size_t a1 = nla * static_cast<size_t>(ch + 1) / static_cast<size_t>(nt);
            const size_t r0 = nr * static_cast<size_t>(ch) / static_cast<size_t>(nt);
            const size_t r1 = nr * static_cast<size_t>(ch + 1) / static_cast<size_t>(nt);
            for (size_t e = 0; e < evs.size(); e++) {
                const EndVec &ev = evs[e];
                const EndNz &nz = C.nz[g0 + e];
                const cd s_plus = py_prod(c.c1, cd(ev.sign, 0.0));
                const cd s_minus = py_prod(neg_c1, cd(ev.sign, 0.0));
                for (int pass = 0; pass < 2; pass++) {
                    const std::vector<cd> &vec = pass == 0 ? ev.vW : ev.vV;
                    const cd scale = pass == 0 ? s_minus : s_plus;
                    for (size_t k = 0; k < nz.idx.size(); k++) {
                        const int64_t jn = nz.idx[k];
                        const int64_t q = T.cpos[static_cast<size_t>(jn)];
                        if (q < 0) continue;  // a column the fold never reads
                        const double fvj = nz.val[k];
                        // E_r's columns (rows la), then E_c's (every kept row).
                        for (size_t i = a0; i < a1; i++) {
                            const cd o = np_cmul(np_cmul(vec[static_cast<size_t>(la[i])], cd(fvj, 0.0)), scale);
                            cd &x = E_r[i * nq + static_cast<size_t>(q)];
                            x = cd(x.real() + o.real(), x.imag() + o.imag());
                        }
                        const size_t lbj = static_cast<size_t>(posLB[static_cast<size_t>(jn)]);
                        for (size_t r = r0; r < r1; r++) {
                            const cd o = np_cmul(np_cmul(vec[static_cast<size_t>(T.rows[r])], cd(fvj, 0.0)), scale);
                            cd &x = E_c[r * lb.size() + lbj];
                            x = cd(x.real() + o.real(), x.imag() + o.imag());
                        }
                    }
                }
            }
        }
    };
    if (cheb)
        end_vectors_cheb<P>(c, *cheb, be, a_wire, C.ends, R, nullptr, !r_above, col_fold, nullptr,
                            restricted ? &need_node : nullptr, replay_rows, reads);
    else
        end_vectors_each<P>(c, be, a_wire, C.ends, R, !r_above, col_fold);
    // `answer`: E_c[LA, :] = 0; dest[LA, :] += E_r; dest[:, LB] += E_c.
    for (int64_t a : la) {
        const size_t r = static_cast<size_t>(T.rpos[static_cast<size_t>(a)]);
        for (size_t j = 0; j < lb.size(); j++) E_c[r * lb.size() + j] = cd(0.0, 0.0);
    }
    for (size_t i = 0; i < la.size(); i++) {
        cd *dst = &T.v[static_cast<size_t>(T.rpos[static_cast<size_t>(la[i])]) * nq];
        for (size_t q = 0; q < nq; q++) {
            const cd v = E_r[i * nq + q];
            dst[q] = cd(dst[q].real() + v.real(), dst[q].imag() + v.imag());
        }
    }
    for (size_t r = 0; r < nr; r++)
        for (size_t j = 0; j < lb.size(); j++) {
            cd &d = T.v[r * nq + static_cast<size_t>(T.cpos[static_cast<size_t>(lb[j])])];
            const cd v = E_c[r * lb.size() + j];
            d = cd(d.real() + v.real(), d.imag() + v.imag());
        }
}

// `_crossing_node_charges(geom, tents, ctx, A, P, omega)`: the (n_basis,
// n_tents) addition to the crossing tents' columns, `-sgn q (fam - c1 V)` at
// each T2 endpoint of A (above rows) and P (below rows), np.add.at'ed.
//
// With `cheb` (`crossing_cheb`) V is read from the fill's table.
//
// `keep` (momwire#2323, a restricted fill, with `cheb`): every end's rows are
// marked and prepared, and only an end whose row is kept is read and added.
std::vector<cd> node_charges(const Ctx &c, const RAxis &A, const RAxis &P,
                             const std::vector<std::pair<int64_t, int>> &tents, uintptr_t cancel_flag,
                             ni_eval::CrossingCheb *cheb = nullptr, const std::vector<char> *keep = nullptr,
                             bool replay_rows = true) {
    if (keep != nullptr && cheb == nullptr) throw std::logic_error("crossing: restricted charges need the table");
    const Front &f = *c.f;
    const size_t T = tents.size();
    const int64_t n = f.n_basis;
    std::vector<int64_t> cols(T);
    std::vector<double> q_a(T), q_b(T), a_above(T), a_below(T), nodes(3 * T);
    for (size_t t = 0; t < T; t++) {
        const int64_t m = tents[t].first;
        const int jb = tents[t].second, ja = 1 - jb;
        cols[t] = m;
        auto seg_r = [&](int64_t seg) {
            int64_t w = 0;
            while (f.seg_offsets[static_cast<size_t>(w) + 1] <= seg) w++;
            return f.radius_per_wire[static_cast<size_t>(w)];
        };
        a_above[t] = seg_r(f.wing_seg[2 * m + ja]);
        a_below[t] = seg_r(f.wing_seg[2 * m + jb]);
        // -wg * where(rise, 1, -1)
        q_a[t] = -f.wing_sigma[2 * m + ja] * (f.wing_rise.p[2 * m + ja] ? 1.0 : -1.0);
        q_b[t] = -f.wing_sigma[2 * m + jb] * (f.wing_rise.p[2 * m + jb] ? 1.0 : -1.0);
        const int64_t sa = f.wing_seg[2 * m];
        const double along = f.wing_rise.p[2 * m] ? f.seg_h[static_cast<size_t>(sa)] : 0.0;
        for (int k = 0; k < 3; k++) nodes[3 * t + k] = f.seg_p0[3 * sa + k] + along * f.seg_t[3 * sa + k];
    }
    for (size_t t = 0; t < T; t++) {
        // `np.allclose(q_a, -q_b)`
        const double a = q_a[t], b = -q_b[t];
        if (!(std::fabs(a - b) <= 1e-8 + 1e-5 * std::fabs(b)))
            throw std::runtime_error("crossing tent whose half tents' node charges do not cancel (momwire#1149 U2)");
    }
    std::vector<cd> out(static_cast<size_t>(n) * T, cd(0.0, 0.0));  // row-major (n, T)
    BlockEval be;  // `_near_interface.TripleMemo()`: no sheet plan
    be.ev.k_p = c.k_p;
    be.ev.k_m = c.k_m;
    be.ev.n_threads = n_physical_threads();
    be.ev.cancel_flag = cancel_flag;
    for (int pass = 0; pass < 2; pass++) {
        const bool above = pass == 0;
        const RAxis &ax = above ? A : P;
        const size_t E = ax.ends.size();
        if (E == 0) continue;
        const std::vector<double> &a_half = above ? a_above : a_below;
        std::vector<double> rho(E * T), R(E * T), zt(E);
        std::vector<int64_t> row(E);
        for (size_t e = 0; e < E; e++) {
            const End &en = ax.ends[e];
            // The first row whose fv is nonzero (`EndNz` holds them in order).
            if (!ax.nz[e].idx.empty()) row[e] = ax.nz[e].idx.front();
            for (size_t t = 0; t < T; t++) {
                const double d0 = en.pt[0] - nodes[3 * t], d1 = en.pt[1] - nodes[3 * t + 1],
                             d2 = en.pt[2] - nodes[3 * t + 2];
                rho[e * T + t] = std::hypot(d0, d1);
                // `np.einsum("etk,etk->et", d, d)`: numpy pairs the first and
                // last terms, then adds the middle one (measured, every shape
                // and both CPUs).
                const double dd = (d0 * d0 + d2 * d2) + d1 * d1;
                R[e * T + t] = std::sqrt(dd + a_half[t] * a_half[t]);
            }
            zt[e] = on_plane_side(en.pt[2] - c.gz, above, "T2 endpoint");
        }
        // fam, per (e, t)
        std::vector<cd> fam(E * T);
        const cd one_minus = above ? cd(1.0 - c.c2.real(), 0.0 - c.c2.imag())
                                   : cd(1.0 - c.a_m.real(), 0.0 - c.a_m.imag());
        const cd m1j(-0.0, -1.0);
        const cd jk = above ? py_prod(m1j, cd(c.k_p, 0.0)) : py_prod(m1j, c.k_m);
        const cd j_omega = py_prod(cd(0.0, 1.0), cd(c.omega, 0.0));
        const cd denom = above ? py_prod(j_omega, cd(c.eps, 0.0)) : py_prod(j_omega, c.eps_m);
        for (size_t q = 0; q < E * T; q++) {
            const cd arg = np_cmul(jk, cd(R[q], 0.0));
            const cd ex = std::exp(arg);
            cd v = np_cmul(one_minus, ex);
            v = np_cdiv(v, cd(4.0 * M_PI * R[q], 0.0));
            fam[q] = np_cdiv(v, denom);
        }
        // V per radius group (ascending), `_tables(ctx_r, ...)` over (E, T_r).
        std::set<double> radii(a_half.begin(), a_half.end());
        std::vector<cd> V(E * T);
        for (double r : radii) {
            std::vector<size_t> ts;
            for (size_t t = 0; t < T; t++)
                if (a_half[t] == r) ts.push_back(t);
            std::vector<double> rr, zz, zzp;
            for (size_t e = 0; e < E; e++)
                for (size_t t : ts) {
                    rr.push_back(rho[e * T + t]);
                    if (above) {
                        zz.push_back(zt[e]);
                        zzp.push_back(0.0);
                    } else {
                        zz.push_back(0.0);
                        zzp.push_back(zt[e]);
                    }
                }
            std::vector<Six> te;
            if (cheb) {
                std::vector<double> rows;
                for (size_t i = 0; i < rr.size(); i++) rows.insert(rows.end(), {std::hypot(rr[i], r), zz[i], zzp[i]});
                ni_eval::CrossingCheb::Need need = cheb->need();
                if (keep == nullptr || (replay_rows && ni_eval::crossing_cheb_preload_on())) {
                    cheb->mark(rows.data(), rr.size(), need);
                } else {
                    // the replay off (a test's hook): the kept ends' rows alone
                    for (size_t e = 0; e < E; e++)
                        if ((*keep)[static_cast<size_t>(row[e])])
                            cheb->mark(&rows[3 * e * ts.size()], ts.size(), need);
                }
                cheb->prepare(need);
                te.resize(rr.size());
                if (keep == nullptr) {
                    cheb->rows(rows.data(), rr.size(), te.data());
                } else {
                    // the kept ends' rows alone (the table is read only)
                    std::vector<double> sub;
                    std::vector<size_t> at;
                    for (size_t e = 0; e < E; e++) {
                        if (!(*keep)[static_cast<size_t>(row[e])]) continue;
                        for (size_t q = 0; q < ts.size(); q++) {
                            const size_t i = e * ts.size() + q;
                            sub.insert(sub.end(), {rows[3 * i], rows[3 * i + 1], rows[3 * i + 2]});
                            at.push_back(i);
                        }
                    }
                    std::vector<Six> got(at.size());
                    if (!at.empty()) cheb->rows(sub.data(), at.size(), got.data());
                    for (size_t q = 0; q < at.size(); q++) te[at[q]] = got[q];
                }
            } else {
                tables(be, r, rr, zz, zzp, nullptr, te);
            }
            size_t q = 0;
            for (size_t e = 0; e < E; e++)
                for (size_t t : ts) V[e * T + t] = te[q++][K_V];
        }
        const std::vector<double> &qq = above ? q_a : q_b;
        for (size_t e = 0; e < E; e++) {
            if (keep != nullptr && !(*keep)[static_cast<size_t>(row[e])]) continue;
            const double sg = ax.ends[e].sign;
            for (size_t t = 0; t < T; t++) {
                const cd cv = np_cmul(c.c1, V[e * T + t]);
                const cd diff(fam[e * T + t].real() - cv.real(), fam[e * T + t].imag() - cv.imag());
                const double coef = (-sg) * qq[t];
                const cd val = np_cmul(cd(coef, 0.0), diff);
                cd &o = out[static_cast<size_t>(row[e]) * T + t];
                o = cd(o.real() + val.real(), o.imag() + val.imag());
            }
        }
    }
    return out;
}

// `crossing_cheb`'s cross blocks and node charges, folded into z as the
// shipped route folds its own (block by block in its order, then the
// charges), or false with z untouched when the deck declines the table: its
// extents need more boxes than a table indexes, or its rows more boxes than
// a table holds (`CrossingCheb::Declined`, which can come at any prepare --
// so every block is held until all are formed, then folded). `parts`: the
// below sources' radius partition, then the above sources'.
//
// `kr` (momwire#2323): a restricted fill's kept rows (`KeptRows`). Each block
// holds only its kept test rows and the charges only the kept rows; every
// table call is the square fill's, and the folds write the kept rows of z.
bool cheb_blocks(const Ctx &c, const RAxis &A, const RAxis &P, const std::vector<int64_t> &rows_a,
                 const std::vector<int64_t> &rows_b, const std::array<std::map<double, std::vector<int64_t>>, 2> &parts,
                 const std::vector<std::pair<int64_t, int>> &tents, cd *z, uintptr_t cancel_flag,
                 const KeptRows *kr = nullptr) {
    const std::vector<char> *keep = kr != nullptr ? kr->keep : nullptr;
    const int64_t n = c.f->n_basis;
    ni_eval::Evaluator ev;
    ev.k_p = c.k_p;
    ev.k_m = c.k_m;
    ev.n_threads = n_physical_threads();
    ev.cancel_flag = cancel_flag;
    const std::array<double, 3> e = cheb_extents(c);
    ni_eval::CrossingCheb cheb(ev, e[0], e[1], e[2]);
    if (!cheb.ok()) {
        ni_eval::crossing_cheb_declined();
        return false;
    }
    BlockEval be;
    be.ev = ev;
    // The fill's reads through a plan (momwire#2379): every fill but one
    // whose restricted marks skip the replay (a test's hook), which marks
    // rows a plan's sites do not.
    const bool planned = g_row_plan_on.load(std::memory_order_relaxed) &&
                         (kr == nullptr || (kr->replay && ni_eval::crossing_cheb_preload_on()));
    RowReads reads(planned, planned ? plan_find(*c.f) : nullptr);
    struct Held {
        bool src_below;
        Block t;
    };
    std::vector<Held> held;
    std::vector<cd> ch;
    try {
        for (int dir = 0; dir < 2; dir++) {
            const bool src_below = dir == 0;
            const std::vector<int64_t> &rows = src_below ? rows_a : rows_b;
            const std::vector<int64_t> &cols = src_below ? rows_b : rows_a;
            if (rows.empty()) continue;
            for (const auto &part : parts[static_cast<size_t>(dir)]) {
                const double r = part.first;
                const RAxis ax = axis_data(c, part.second, r);
                const RAxis axc = axis_coarse(c, part.second);
                held.push_back(Held{src_below, Block()});
                Block &t = held.back().t;
                if (keep == nullptr) {
                    t.shape(n, rows, cols);
                } else {
                    std::vector<int64_t> kept_rows;
                    for (int64_t ri : rows)
                        if ((*keep)[static_cast<size_t>(ri)]) kept_rows.push_back(ri);
                    t.shape(n, kept_rows, cols);
                }
                const bool rs = keep != nullptr;
                const bool rp = kr == nullptr || kr->replay;
                if (src_below) {
                    main_cheb(c, cheb, be, r, A, ax, t, false, axc, rs, rp, &reads);
                    add_end_terms_kept<RazorPolicy>(c, be, r, A, ax, true, t, &cheb, &axc, rs, rp, &reads);
                } else {
                    main_cheb(c, cheb, be, r, ax, P, t, true, axc, rs, rp, &reads);
                    add_end_terms_kept<RazorPolicy>(c, be, r, P, ax, false, t, &cheb, &axc, rs, rp, &reads);
                }
            }
        }
        if (!tents.empty()) ch = node_charges(c, A, P, tents, cancel_flag, &cheb, keep, kr == nullptr || kr->replay);
        cheb.finish();
        reads.finish(*c.f);
    } catch (const ni_eval::CrossingCheb::Declined &) {
        ni_eval::crossing_cheb_declined();
        return false;
    }
    // The folds, `Z[rows, cols] -= t` then `Z[:, cols] += charges`, as the
    // shipped route spells them.
    if (kr != nullptr) {
        // into the kept rows of the restricted target, entry for entry the
        // same subtraction and addition
        const int64_t s0 = kr->ds0, s1 = kr->ds1;
        for (const Held &h : held) {
            const std::vector<int64_t> &rows = h.t.rows;
            const std::vector<int64_t> &cols = h.t.cols;
            const size_t ncols = cols.size();
            for (size_t rq = 0; rq < rows.size(); rq++) {
                const int64_t zr = kr->zrow[rows[rq]];
                for (size_t cq = 0; cq < ncols; cq++) {
                    cd &e = z[zr * s0 + cols[cq] * s1];
                    const cd v = h.t.v[rq * ncols + cq];
                    e = cd(e.real() - v.real(), e.imag() - v.imag());
                }
            }
        }
        const size_t T = tents.size();
        for (size_t t = 0; t < T; t++) {
            const int64_t col = tents[t].first;
            for (int64_t i = 0; i < n; i++) {
                if (!(*keep)[static_cast<size_t>(i)]) continue;
                cd &e = z[kr->zrow[i] * s0 + col * s1];
                const cd v = ch[static_cast<size_t>(i) * T + t];
                e = cd(e.real() + v.real(), e.imag() + v.imag());
            }
        }
        return true;
    }
    for (const Held &h : held) {
        const std::vector<int64_t> &rows = h.src_below ? rows_a : rows_b;
        const std::vector<int64_t> &cols = h.src_below ? rows_b : rows_a;
        const std::ptrdiff_t ncols = static_cast<std::ptrdiff_t>(cols.size());
        const size_t nrows = rows.size();
        const int ntf = team(be, cols.size() * rows.size());
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) num_threads(ntf) if (ntf > 1)
#else
        (void)ntf;
#endif
        for (std::ptrdiff_t cq = 0; cq < ncols; cq++) {
            const int64_t ci = cols[static_cast<size_t>(cq)];
            for (size_t rq = 0; rq < nrows; rq++) {
                const int64_t ri = rows[rq];
                cd &e = z[static_cast<size_t>(ci * n + ri)];
                const cd v = h.t.v[rq * static_cast<size_t>(ncols) + static_cast<size_t>(cq)];
                e = cd(e.real() - v.real(), e.imag() - v.imag());
            }
        }
    }
    const size_t T = tents.size();
    for (size_t t = 0; t < T; t++) {
        const int64_t col = tents[t].first;
        for (int64_t i = 0; i < n; i++) {
            cd &e = z[static_cast<size_t>(col * n + i)];
            const cd v = ch[static_cast<size_t>(i) * T + t];
            e = cd(e.real() + v.real(), e.imag() + v.imag());
        }
    }
    return true;
}

// The cross blocks and node charges at the front's own wavenumber: the
// shipped route, and what `crossing_blocks` runs whenever the anchors do not
// serve the fill.
// `cheb_only` (the table route alone, `crossing_blocks_cheb`): the table's
// blocks whatever the active features say, and false with z untouched where
// it declines, instead of the shipped route.
// `small` (when given) is set where a fill is under `crossing_cheb`'s size
// scope and so builds no table.
bool crossing_blocks_exact(const Front &f, cd *z, const std::vector<std::pair<int64_t, int>> &tents,
                           uintptr_t cancel_flag, bool cheb_only = false, bool *small = nullptr,
                           const KeptRows *kr = nullptr) {
    if (kr != nullptr && !cheb_only) throw std::logic_error("crossing: a restricted fill is the table's alone");
    Ctx c = make_ctx(f);
    if (f.buried == Buried::detached) {
        // `RazorSolver._near_plane_factor`: per segment, its wire's medium
        std::vector<char> below(static_cast<size_t>(f.n_seg), 0);
        for (int64_t w = 0; w < f.n_wires; w++)
            for (int64_t g = f.seg_offsets[w]; g < f.seg_offsets[w + 1]; g++)
                below[static_cast<size_t>(g)] = f.media_below[static_cast<size_t>(w)];
        c.near_factor = near_plane_factor(f.seg_p0.data(), c.seg_r.data(), f.seg_h.data(), below, c.gz);
    }
    const int64_t n = f.n_basis;
    const RAxis A = crossing_path_axis(f, tents, false);
    const RAxis P = crossing_path_axis(f, tents, true);
    // Each medium's rows (`_medium_geometry`'s `rows`): its wires' interior
    // bases, then the junction bases with a wing on its segments.
    auto rows_of = [&](bool below) {
        std::vector<int64_t> rows;
        std::vector<char> mine(static_cast<size_t>(f.n_seg), 0);
        for (int64_t w = 0; w < f.n_wires; w++)
            if ((f.media_below[static_cast<size_t>(w)] != 0) == below) {
                for (int64_t g = f.seg_offsets[w]; g < f.seg_offsets[w + 1]; g++) mine[static_cast<size_t>(g)] = 1;
                for (int64_t m = f.basis_offsets[w]; m < f.basis_offsets[w + 1]; m++) rows.push_back(m);
            }
        for (int64_t m = f.basis_offsets.back(); m < n; m++)
            if (mine[static_cast<size_t>(f.wing_seg[2 * m])] || mine[static_cast<size_t>(f.wing_seg[2 * m + 1])])
                rows.push_back(m);
        return rows;
    };
    const std::vector<int64_t> rows_a = rows_of(false), rows_b = rows_of(true);
    // The source partitions by radius (`_seg_radius`), ascending.
    auto parts_of = [&](bool below) {
        std::map<double, std::vector<int64_t>> parts;
        for (int64_t w = 0; w < f.n_wires; w++) {
            if ((f.media_below[static_cast<size_t>(w)] != 0) != below) continue;
            const double r = f.radius_per_wire[static_cast<size_t>(w)];
            for (int64_t g = f.seg_offsets[w]; g < f.seg_offsets[w + 1]; g++) parts[r].push_back(g);
        }
        return parts;
    };
    // `crossing_cheb` (on by default): the same blocks and charges from one
    // table, unless the fill is under its size scope or the deck declines
    // it. The scope's measure is bs2's (`near_axis_size`, each segment at
    // its own wire's radius) over the above and the below segments.
    if (cheb_only || ni_eval::active_features().crossing_cheb) {
        const auto below = parts_of(true), above = parts_of(false);
        auto axis = [&](const std::map<double, std::vector<int64_t>> &parts) {
            ni_eval::ChebAxisSize size;
            for (const auto &part : parts)
                for (int64_t g : part.second)
                    near_axis_size(f.seg_p0[3 * g + 2], c.seg_r[3 * g + 2], f.seg_h[static_cast<size_t>(g)], c.gz,
                                   part.first, size);
            return size;
        };
        if (!ni_eval::crossing_cheb_in_scope(ni_eval::ChebSize(axis(above), axis(below)))) {
            if (small) *small = true;
        } else if (cheb_blocks(c, A, P, rows_a, rows_b, {below, above}, tents, z, cancel_flag, kr)) {
            return true;
        }
        if (cheb_only) return false;
    }
    for (int dir = 0; dir < 2; dir++) {
        const bool src_below = dir == 0;
        const std::vector<int64_t> &rows = src_below ? rows_a : rows_b;
        const std::vector<int64_t> &cols = src_below ? rows_b : rows_a;
        if (rows.empty()) continue;
        for (const auto &part : parts_of(src_below)) {
            const double r = part.first;
            const RAxis ax = axis_data(c, part.second, r);
            BlockEval be;
            be.ev.k_p = c.k_p;
            be.ev.k_m = c.k_m;
            be.ev.n_threads = n_physical_threads();
            be.ev.cancel_flag = cancel_flag;
            // The block (rows = test axis), held only over the entries the
            // fold reads (momwire#1541; it was a whole n x n block).
            Block t;
            t.shape(n, rows, cols);
            if (src_below) {
                // `cross_complete_block(ctx_r, A, ax)`: above test rows x below
                // source columns.
                //
                // Ordering (momwire#1860 L5, `crossing_table`): Python's fused
                // streamed route asks for this block's slow end terms in a
                // prepass BEFORE its main tiles (`_FusedEnds._slow_prepass`),
                // while this route forms them after `main_sandwich`. Whether a
                // twin call reads the crossing table depends on whether an
                // earlier call in the fill already took it, so the end terms
                // must decide on the state the main tiles started from, not
                // the one they left: `CrossingEndsFirst` restores it around
                // them. In the fill's first such block that state is "not
                // taken", so the end terms weigh their own rows, as Python's
                // prepass does. With the feature off nothing reads it.
                const bool taken_before = ni_eval::crossing_table_taken();
                main_sandwich(c, be, r, A, ax, t, false, end_pairs(A, ax));
                {
                    const ni_eval::CrossingEndsFirst ends_first(taken_before);
                    add_end_terms_kept<RazorPolicy>(c, be, r, A, ax, true, t);
                }
            } else {
                // `cross_complete_block_reversed(ctx_r, P, ax)`: the main
                // sandwich over (above source Q = ax, below test P),
                // transposed as it is written; the ends with the rows below.
                main_sandwich(c, be, r, ax, P, t, true, end_pairs(P, ax));
                add_end_terms_kept<RazorPolicy>(c, be, r, P, ax, false, t);
            }
            // The fold: `Z[rows, cols] -= t`, columns apart.
            const std::ptrdiff_t ncols = static_cast<std::ptrdiff_t>(cols.size());
            const size_t nrows = rows.size();
            const int ntf = team(be, cols.size() * rows.size());
#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) num_threads(ntf) if (ntf > 1)
#else
            (void)ntf;
#endif
            for (std::ptrdiff_t cq = 0; cq < ncols; cq++) {
                const int64_t ci = cols[static_cast<size_t>(cq)];
                for (size_t rq = 0; rq < nrows; rq++) {
                    const int64_t ri = rows[rq];
                    cd &e = z[static_cast<size_t>(ci * n + ri)];
                    const cd v = t.v[rq * static_cast<size_t>(ncols) + static_cast<size_t>(cq)];
                    e = cd(e.real() - v.real(), e.imag() - v.imag());
                }
            }
        }
    }
    // 5. The node charges into the crossing tents' columns: Z[:, cols] += charges.
    if (!tents.empty()) {
        const std::vector<cd> ch = node_charges(c, A, P, tents, cancel_flag);
        const size_t T = tents.size();
        for (size_t t = 0; t < T; t++) {
            const int64_t col = tents[t].first;
            for (int64_t i = 0; i < n; i++) {
                cd &e = z[static_cast<size_t>(col * n + i)];
                const cd v = ch[static_cast<size_t>(i) * T + t];
                e = cd(e.real() + v.real(), e.imag() + v.imag());
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// The opt-in feature `crossing_anchors` (see the header).
//
// Over a sweep the cross blocks' pairs are fixed and only the kernel moves:
// k_p, and k_m through k and eps~(omega). Over a narrow band each entry is a
// smooth function of k, so the entries are computed exactly at n_a
// Chebyshev-Lobatto wavenumbers spanning the plan (its two ends among them)
// and every other sweep point's are the barycentric interpolant of those. A
// fill whose k IS an anchor's (the plan's two ends) adds that anchor's
// entries as computed. (Taking each entry's propagation phase exp(-j kappa R)
// out first, kappa = k_m or k, R the bases' centre distance, was measured and
// made the interpolant WORSE on the target deck -- 3.7e-11 / 2.1e-11 against
// 9.1e-12 at n_a = 5 over 3 % -- so the values are interpolated as they are.)

// The fields `crossing_blocks_exact` reads, at wavenumber `k` (c, k, omega as
// `Front::build` spells them, so an anchor at a plan wavenumber is that
// frequency's front bit for bit). Front itself is move-only.
void crossing_front_at(const Front &f, double k, Front &o) {
    o.n_basis = f.n_basis;
    o.n_seg = f.n_seg;
    o.n_wires = f.n_wires;
    o.basis_offsets = f.basis_offsets;
    o.seg_offsets = f.seg_offsets;
    o.media_below = f.media_below;
    o.radius_per_wire = f.radius_per_wire;
    o.seg_p0 = f.seg_p0;
    o.seg_t = f.seg_t;
    o.seg_h = f.seg_h;
    o.wing_seg = f.wing_seg;
    o.wing_sigma = f.wing_sigma;
    o.wing_rise.assign(f.wing_rise.n, false);
    for (size_t i = 0; i < f.wing_rise.n; i++) o.wing_rise.p[i] = f.wing_rise.p[i];
    o.ground_z = f.ground_z;
    o.ground_eps_r_ = f.ground_eps_r_;
    o.ground_sigma_ = f.ground_sigma_;
    o.buried = f.buried;
    o.c = f.c;
    o.k = k;
    o.omega = o.c * k;
}

// The error rule's calibration (`anchors::bound`). Fitted on 43 synthetic
// crossing decks (a vertical over 2-8 buried radials; 1.8-28 MHz; 1-9.5 %
// bands; radials 0.1-1 wavelength, to 40 m; depth 0.02-1.5 m; sigma 1e-3 to
// 3e-2, eps_r 5-30; some sloped), each at a forced n_a = 5, 7, 9 against
// off, the nec5-razor2p executable's full-precision Zin: every point above
// the 3e-11 rounding floor satisfies |dZ|/|Z| <= 1.39e-2 X + 1.25 P (X, P
// the two terms in `bound`). C_phase is twice that; C_origin four times,
// because the origin term rests on two small-deck points (a held-out set of
// 36 more put one at 0.54 of twice the fit). With these, every point of the
// 79 decks sits at most 0.46 of the bound. The target sits a factor of three
// under the registry's declared drift.
constexpr double ANCHOR_BOUND_C_PHASE = 3e-2;
constexpr double ANCHOR_BOUND_C_ORIGIN = 5.0;
constexpr double ANCHOR_BOUND_TARGET = 5e-8 / 3.0;
// The anchors' working memory: their values (n_a x the cross entries) and
// the one n x n scratch an exact fill writes into, at 16 bytes an entry. A
// plan whose anchors would pass this declines ("memory"), so the feature
// never adds more than this to a fill's peak (the buried memory bound,
// 512 MB, is the reason it is not larger).
constexpr double ANCHOR_MEMORY_BYTES = 256.0 * 1024 * 1024;

// The internal knobs, read when a plan is made: MOMWIRE_CROSSING_ANCHOR_NODES
// (a study knob: n_a forced, the error rule below bypassed) and
// MOMWIRE_CROSSING_ANCHOR_BAND ((k_max - k_min) / k_mid above which a plan
// declines, default 0.10).
//
// The anchor count is otherwise CHOSEN, from an a-priori bound on the
// interpolation error (`anchors::bound`): the smallest n_a in
// [ANCHOR_NODES_MIN, ANCHOR_NODES_MAX] whose bound is at most
// ANCHOR_BOUND_TARGET, or a decline ("electrically-large") when none is. The
// band alone does not bound the error: the cross entries' phase runs over
// the structure's span, so the error grows as (dk_m * D)^n_a with D the
// largest above-to-below distance, and a long, low-loss deck at a band the
// cap allows moved Zin 1.2e-6 at a fixed n_a = 5 (the 11-17 review).
constexpr int ANCHOR_NODES_MIN = 5;
constexpr int ANCHOR_NODES_MAX = 12;
constexpr double ANCHOR_MAX_BAND_DEFAULT = 0.10;

int anchor_nodes_knob() {
    const char *v = std::getenv("MOMWIRE_CROSSING_ANCHOR_NODES");
    if (v == nullptr || *v == '\0') return 0;
    const long n = std::strtol(v, nullptr, 10);
    return n >= 2 && n <= 32 ? static_cast<int>(n) : 0;
}

double anchor_band_knob() {
    const char *v = std::getenv("MOMWIRE_CROSSING_ANCHOR_BAND");
    if (v == nullptr || *v == '\0') return ANCHOR_MAX_BAND_DEFAULT;
    const double b = std::strtod(v, nullptr);
    return b > 0.0 && b < 2.0 ? b : ANCHOR_MAX_BAND_DEFAULT;
}

// |d k_m / d k| at k: k_m = k sqrt(eps~), eps~ = eps_r - j sigma Z0 / k (Z0 =
// mu0 c), so d k_m / d k = (2 eps_r - j sigma Z0 / k) / (2 sqrt(eps~)). How
// much faster than k_p the below medium's phase turns with frequency. 1 with
// no lower medium given.
double km_slope(double k, const anchors::Size &s) {
    if (!(s.eps_r > 0.0) || !(s.c > 0.0)) return 1.0;
    const double z0 = 4e-7 * M_PI * s.c;
    const std::complex<double> eps_t(s.eps_r, -s.sigma * z0 / k);
    const std::complex<double> num(2.0 * s.eps_r, -s.sigma * z0 / k);
    return std::abs(num / (2.0 * std::sqrt(eps_t)));
}

}  // namespace

namespace anchors {

const double BOUND_TARGET = ANCHOR_BOUND_TARGET;
const int NODES_MAX = ANCHOR_NODES_MAX;

double span_of(int64_t n_seg, const double *seg_p0, const double *seg_t, const double *seg_h, double ground_z) {
    // Each segment's two ends, sorted by side on its midpoint (a crossing
    // deck's segments each lie wholly in one medium).
    std::vector<double> up, down;
    for (int64_t g = 0; g < n_seg; g++) {
        const double *p = seg_p0 + 3 * g, *t = seg_t + 3 * g;
        const double h = seg_h[g];
        const double mid = p[2] + 0.5 * h * t[2];
        std::vector<double> &side = mid < ground_z ? down : up;
        for (int e = 0; e < 2; e++)
            for (int i = 0; i < 3; i++) side.push_back(p[i] + (e ? h * t[i] : 0.0));
    }
    double d2 = 0.0;
    for (size_t a = 0; a < up.size(); a += 3)
        for (size_t b = 0; b < down.size(); b += 3) {
            const double dx = up[a] - down[b], dy = up[a + 1] - down[b + 1], dz = up[a + 2] - down[b + 2];
            d2 = std::max(d2, dx * dx + dy * dy + dz * dz);
        }
    return std::sqrt(d2);
}

bool fits(int n_a, int64_t entries, int64_t n) {
    const double bytes = 16.0 * (static_cast<double>(n_a) * static_cast<double>(entries) +
                                 static_cast<double>(n) * static_cast<double>(n));
    return bytes <= ANCHOR_MEMORY_BYTES;
}

double bound(int n, double x, double rho) {
    // C_phase X + C_origin P, the two error terms of Chebyshev interpolation
    // of degree n - 1 on the band: X = 2 (x/2)^n / n! for an entry that
    // turns its phase by x over the half band (e^{j x t}, entire), and
    // P = 2 rho^-n for the nearest singularity of the kernel's k-dependence,
    // the origin (the 1/(j omega eps) scale, the branch point of k_m), at
    // Bernstein radius rho. The constants are the calibration above.
    double phase = 2.0;
    for (int i = 1; i <= n; i++) phase *= 0.5 * x / i;
    return ANCHOR_BOUND_C_PHASE * phase + ANCHOR_BOUND_C_ORIGIN * 2.0 * std::pow(rho, -n);
}

Plan plan_of(const std::vector<double> &wavelengths, const Size &size) {
    Plan p;
    for (double wl : wavelengths) p.k.push_back(2.0 * M_PI / wl);  // `Front::build`'s k
    std::sort(p.k.begin(), p.k.end());
    p.k.erase(std::unique(p.k.begin(), p.k.end()), p.k.end());
    const int forced = anchor_nodes_knob();
    p.n_a = forced > 0 ? forced : ANCHOR_NODES_MIN;
    bool finite = std::isfinite(size.span) && size.span >= 0.0;
    for (double k : p.k) finite = finite && std::isfinite(k) && k > 0.0;
    if (p.k.empty()) {
        p.why = "";
        return p;
    }
    if (!finite) {
        p.why = "non-finite";
        return p;
    }
    if (static_cast<long long>(p.k.size()) <= p.n_a + 1) {
        p.why = "few-frequencies";
        return p;
    }
    const double k_lo = p.k.front(), k_hi = p.k.back();
    const double mid = 0.5 * (k_lo + k_hi), half = 0.5 * (k_hi - k_lo);
    if ((k_hi - k_lo) / mid > anchor_band_knob()) {
        p.why = "wide-band";
        return p;
    }
    p.x = half * size.span * std::max({1.0, km_slope(k_lo, size), km_slope(k_hi, size)});
    p.rho = (mid + std::sqrt(mid * mid - half * half)) / half;
    if (forced == 0) {
        int n = ANCHOR_NODES_MIN;
        while (n <= ANCHOR_NODES_MAX && bound(n, p.x, p.rho) > ANCHOR_BOUND_TARGET) n++;
        if (n > ANCHOR_NODES_MAX) {
            p.why = "electrically-large";
            return p;
        }
        p.n_a = n;
        if (static_cast<long long>(p.k.size()) <= p.n_a + 1) {
            p.why = "few-frequencies";
            return p;
        }
    }
    p.est = bound(p.n_a, p.x, p.rho);
    p.why = "ok";
    p.ok = true;
    const int na = p.n_a;
    for (int j = 0; j < na; j++) {
        // Lobatto nodes, descending: j = 0 is k_hi, j = na - 1 k_lo, both
        // the plan's own bits.
        p.anchor_k.push_back(j == 0 ? k_hi : j == na - 1 ? k_lo : mid + half * std::cos(M_PI * j / (na - 1)));
        p.bary_w.push_back(((j % 2) ? -1.0 : 1.0) * ((j == 0 || j == na - 1) ? 0.5 : 1.0));
    }
    return p;
}

bool in_plan(const Plan &p, double k) { return p.ok && std::binary_search(p.k.begin(), p.k.end(), k); }

std::vector<int64_t> entries(int64_t n, const std::vector<int64_t> &rows_a, const std::vector<int64_t> &rows_b,
                             const std::vector<int64_t> &tent_cols) {
    std::vector<int64_t> idx;
    idx.reserve(2 * rows_a.size() * rows_b.size() + tent_cols.size() * static_cast<size_t>(n));
    for (int64_t r : rows_a)
        for (int64_t c : rows_b) {
            idx.push_back(c * n + r);
            idx.push_back(r * n + c);
        }
    for (int64_t t : tent_cols)
        for (int64_t i = 0; i < n; i++) idx.push_back(t * n + i);
    std::sort(idx.begin(), idx.end());
    idx.erase(std::unique(idx.begin(), idx.end()), idx.end());
    return idx;
}

int apply(cd *z, const int64_t *idx, size_t m, const cd *raw, const Plan &p, double k) {
    const size_t na = p.anchor_k.size();
    for (size_t j = 0; j < na; j++)
        if (k == p.anchor_k[j]) {
            // On an anchor: its own entries, as computed.
            const cd *r = raw + j * m;
            for (size_t e = 0; e < m; e++) z[idx[e]] += r[e];
            return 0;
        }
    std::vector<double> lam(na);
    double sum = 0.0;
    for (size_t j = 0; j < na; j++) {
        lam[j] = p.bary_w[j] / (k - p.anchor_k[j]);
        sum += lam[j];
    }
    for (size_t j = 0; j < na; j++) lam[j] /= sum;
    for (size_t e = 0; e < m; e++) {
        cd v(0.0, 0.0);
        for (size_t j = 0; j < na; j++) v += lam[j] * raw[j * m + e];
        z[idx[e]] += v;
    }
    return 1;
}

}  // namespace anchors

namespace {

struct AnchorState {
    std::mutex mu;
    anchors::Plan plan;
    // The anchors, once built: the geometry they are of, the entries they
    // cover (column-major indices into Z, ascending) and each anchor's
    // values there (n_a x entries).
    bool built = false;
    Front key;
    std::vector<int64_t> idx;
    std::vector<cd> raw;
    AnchorCounters counters;
};

AnchorState &anchor_state() {
    static AnchorState s;
    return s;
}

// Each medium's rows, as `crossing_blocks_exact` forms them.
std::vector<int64_t> medium_rows(const Front &f, bool below) {
    const int64_t n = f.n_basis;
    std::vector<int64_t> rows;
    std::vector<char> mine(static_cast<size_t>(f.n_seg), 0);
    for (int64_t w = 0; w < f.n_wires; w++)
        if ((f.media_below[static_cast<size_t>(w)] != 0) == below) {
            for (int64_t g = f.seg_offsets[w]; g < f.seg_offsets[w + 1]; g++) mine[static_cast<size_t>(g)] = 1;
            for (int64_t m = f.basis_offsets[w]; m < f.basis_offsets[w + 1]; m++) rows.push_back(m);
        }
    for (int64_t m = f.basis_offsets.back(); m < n; m++)
        if (mine[static_cast<size_t>(f.wing_seg[2 * m])] || mine[static_cast<size_t>(f.wing_seg[2 * m + 1])])
            rows.push_back(m);
    return rows;
}

// Builds the anchors on `f`'s geometry (the caller holds the lock), in the
// plan's anchor order.
bool build_anchors(AnchorState &s, const Front &f, const std::vector<std::pair<int64_t, int>> &tents,
                   uintptr_t cancel_flag) {
    const int64_t n = f.n_basis;
    std::vector<int64_t> tent_cols;
    for (const auto &t : tents) tent_cols.push_back(t.first);
    std::vector<int64_t> idx = anchors::entries(n, medium_rows(f, false), medium_rows(f, true), tent_cols);
    const size_t na = s.plan.anchor_k.size();
    if (!anchors::fits(static_cast<int>(na), static_cast<int64_t>(idx.size()), n)) {
        // Too large to hold: the plan declines for the rest of the sweep.
        s.plan.ok = false;
        s.plan.why = "memory";
        return false;
    }
    std::vector<cd> raw(na * idx.size());
    // Each anchor decides on the crossing table's state this fill reached
    // the cross blocks with, as the exact route at that k would.
    const bool taken_entry = ni_eval::crossing_table_taken();
    std::vector<cd> scratch;
    for (size_t j = 0; j < na; j++) {
        Front fa;
        crossing_front_at(f, s.plan.anchor_k[j], fa);
        scratch.assign(static_cast<size_t>(n * n), cd(0.0, 0.0));
        {
            const ni_eval::CrossingEndsFirst state(taken_entry);
            crossing_blocks_exact(fa, scratch.data(), tents, cancel_flag);
        }
        cd *out = raw.data() + j * idx.size();
        for (size_t e = 0; e < idx.size(); e++) out[e] = scratch[static_cast<size_t>(idx[e])];
        s.counters.anchors_built++;
    }
    s.key = Front();
    crossing_front_at(f, f.k, s.key);
    s.idx = std::move(idx);
    s.raw = std::move(raw);
    s.built = true;
    return true;
}

// MOMWIRE_CROSSING_ANCHOR_TRACE=1: one stderr line per fill the feature is
// on for, naming what it did (a gate's proof that the branch ran, on any
// route, the executables' included).
bool anchor_trace_on() {
    static const bool on = [] {
        const char *v = std::getenv("MOMWIRE_CROSSING_ANCHOR_TRACE");
        return v != nullptr && std::string(v) == "1";
    }();
    return on;
}

void anchor_trace(const char *what, const AnchorState &s) {
    if (!anchor_trace_on()) return;
    std::fprintf(stderr,
                 "crossing_anchors: %s plan=%s n_a=%d built=%lld interpolated=%lld copied=%lld declined=%lld "
                 "x=%.6g rho=%.6g est=%.3g\n",
                 what, s.plan.why.empty() ? "none" : s.plan.why.c_str(), s.plan.n_a, s.counters.anchors_built,
                 s.counters.interpolated, s.counters.copied, s.counters.declined, s.plan.x, s.plan.rho, s.plan.est);
}

bool same_vectors(const Front &a, const Front &b) {
    if (a.n_basis != b.n_basis || a.n_seg != b.n_seg || a.n_wires != b.n_wires) return false;
    if (a.basis_offsets != b.basis_offsets || a.seg_offsets != b.seg_offsets || a.media_below != b.media_below ||
        a.radius_per_wire != b.radius_per_wire || a.seg_p0 != b.seg_p0 || a.seg_t != b.seg_t ||
        a.seg_h != b.seg_h || a.wing_seg != b.wing_seg || a.wing_sigma != b.wing_sigma)
        return false;
    if (a.wing_rise.n != b.wing_rise.n) return false;
    for (size_t i = 0; i < a.wing_rise.n; i++)
        if (a.wing_rise.p[i] != b.wing_rise.p[i]) return false;
    // Bitwise on the scalars (NaN never reaches here: the front refuses it).
    return a.ground_z == b.ground_z && a.ground_eps_r_ == b.ground_eps_r_ && a.ground_sigma_ == b.ground_sigma_ &&
           a.c == b.c && a.buried == b.buried;
}

// The kept plans (`RowReads`): at most ROW_PLANS_KEPT geometries, the least
// recently read dropped first, together within ROW_PLAN_MEMORY_BYTES. A plan is immutable
// once kept and held by every fill reading it, so a fill that drops or
// replaces one never moves bytes another fill reads.
struct PlanCache {
    std::mutex mu;
    struct Entry {
        Front key;
        std::shared_ptr<const RowPlan> plan;
        size_t bytes = 0;
        uint64_t used = 0;
    };
    std::vector<Entry> e;
    uint64_t tick = 0;
};
PlanCache &plan_cache() {
    static PlanCache c;
    return c;
}

std::shared_ptr<const RowPlan> plan_find(const Front &f) {
    PlanCache &c = plan_cache();
    std::lock_guard<std::mutex> lock(c.mu);
    for (PlanCache::Entry &x : c.e)
        if (same_vectors(x.key, f)) {
            x.used = ++c.tick;
            return x.plan;
        }
    return nullptr;
}

void plan_drop(const Front &f) {
    PlanCache &c = plan_cache();
    std::lock_guard<std::mutex> lock(c.mu);
    for (size_t i = 0; i < c.e.size(); i++)
        if (same_vectors(c.e[i].key, f)) {
            c.e.erase(c.e.begin() + static_cast<std::ptrdiff_t>(i));
            return;
        }
}

void plan_keep(const Front &f, std::shared_ptr<const RowPlan> p) {
    const size_t bytes = p->bytes();
    if (bytes > ROW_PLAN_MEMORY_BYTES) return;
    PlanCache &c = plan_cache();
    std::lock_guard<std::mutex> lock(c.mu);
    for (const PlanCache::Entry &x : c.e)
        if (same_vectors(x.key, f)) return;  // a concurrent fill kept the same plan first
    size_t held = bytes;
    for (const PlanCache::Entry &x : c.e) held += x.bytes;
    while ((held > ROW_PLAN_MEMORY_BYTES || c.e.size() >= ROW_PLANS_KEPT) && !c.e.empty()) {
        size_t lru = 0;
        for (size_t i = 1; i < c.e.size(); i++)
            if (c.e[i].used < c.e[lru].used) lru = i;
        held -= c.e[lru].bytes;
        c.e.erase(c.e.begin() + static_cast<std::ptrdiff_t>(lru));
    }
    PlanCache::Entry x;
    crossing_front_at(f, f.k, x.key);
    x.plan = std::move(p);
    x.bytes = bytes;
    x.used = ++c.tick;
    c.e.push_back(std::move(x));
    g_row_plan_tally.plans_kept.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace

bool same_crossing_geometry(const Front &a, const Front &b) { return same_vectors(a, b); }

bool row_plan_set(bool on) { return g_row_plan_on.exchange(on); }

void row_plan_clear() {
    PlanCache &c = plan_cache();
    std::lock_guard<std::mutex> lock(c.mu);
    c.e.clear();
}

RowPlanCounts row_plan_counts(bool reset) {
    RowPlanCounts o;
    RowPlanTally &t = g_row_plan_tally;
    auto rd = [reset](std::atomic<int64_t> &a) { return reset ? a.exchange(0) : a.load(); };
    o.sites_built = rd(t.sites_built);
    o.sites_kept = rd(t.sites_kept);
    o.fallbacks = rd(t.fallbacks);
    o.mismatches = rd(t.mismatches);
    o.plans_kept = rd(t.plans_kept);
    o.rows_asked = rd(t.rows_asked);
    o.rows_read = rd(t.rows_read);
    PlanCache &c = plan_cache();
    std::lock_guard<std::mutex> lock(c.mu);
    o.cached_plans = static_cast<int64_t>(c.e.size());
    for (const PlanCache::Entry &x : c.e) o.cached_bytes += static_cast<int64_t>(x.bytes);
    return o;
}

void set_band_plan(const std::vector<double> &wavelengths, const anchors::Size &size) {
    AnchorState &s = anchor_state();
    std::lock_guard<std::mutex> lock(s.mu);
    anchors::Plan p = anchors::plan_of(wavelengths, size);
    if (p.k == s.plan.k && p.n_a == s.plan.n_a && p.ok == s.plan.ok) return;  // the same plan
    s.plan = std::move(p);
    s.built = false;
    s.key = Front();
    s.idx.clear();
    s.raw.clear();
    s.counters = AnchorCounters();
    s.counters.plan = s.plan.why;
}

AnchorCounters anchor_counters() {
    AnchorState &s = anchor_state();
    std::lock_guard<std::mutex> lock(s.mu);
    return s.counters;
}

void crossing_blocks(const Front &f, std::vector<cd> &z,
                     const std::vector<std::pair<int64_t, int>> &tents, uintptr_t cancel_flag) {
    crossing_blocks(f, z.data(), tents, cancel_flag);
}

bool crossing_blocks_cheb(const Front &f, double k, cd *z, const std::vector<std::pair<int64_t, int>> &tents,
                          uintptr_t cancel_flag, bool *small, const KeptRows *kept) {
    if (k == f.k) return crossing_blocks_exact(f, z, tents, cancel_flag, true, small, kept);
    Front fa;
    crossing_front_at(f, k, fa);
    return crossing_blocks_exact(fa, z, tents, cancel_flag, true, small, kept);
}

void crossing_blocks(const Front &f, cd *z, const std::vector<std::pair<int64_t, int>> &tents,
                     uintptr_t cancel_flag) {
    if (!ni_eval::active_features().crossing_anchors) {
        crossing_blocks_exact(f, z, tents, cancel_flag);
        return;
    }
    AnchorState &s = anchor_state();
    std::unique_lock<std::mutex> lock(s.mu);
    const bool in = anchors::in_plan(s.plan, f.k);
    if (!in || (s.built && !same_vectors(s.key, f))) {
        s.counters.declined++;
        anchor_trace(!s.plan.ok ? "declined" : !in ? "outside-plan" : "other-geometry", s);
        lock.unlock();
        crossing_blocks_exact(f, z, tents, cancel_flag);
        return;
    }
    if (!s.built && !build_anchors(s, f, tents, cancel_flag)) {
        s.counters.declined++;
        anchor_trace("declined", s);
        lock.unlock();
        crossing_blocks_exact(f, z, tents, cancel_flag);
        return;
    }
    const int how = anchors::apply(z, s.idx.data(), s.idx.size(), s.raw.data(), s.plan, f.k);
    (how == 0 ? s.counters.copied : s.counters.interpolated)++;
    anchor_trace(how == 0 ? "copied" : "interpolated", s);
}

bool crossing_cheb_scope_of(const double *z_lo, const double *z_hi, const double *h, const double *radius,
                            const char *below, int64_t n_seg, double gz) {
    ni_eval::ChebAxisSize above_size, below_size;
    for (int64_t g = 0; g < n_seg; g++)
        near_axis_size(z_lo[g], z_hi[g], h[g], gz, radius[g], below[g] ? below_size : above_size);
    return ni_eval::crossing_cheb_scope_holds(ni_eval::ChebSize(above_size, below_size));
}

}  // namespace razor
}  // namespace mw
