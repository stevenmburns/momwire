// The crossing fill's shared C++ pieces (`_crossing_fill.py`): the axis
// records and their CSR samples, the graded panels, the designed tables
// through a block's memo, the main sandwich's gathers, and the by-parts end
// terms (`_end_vectors`, `_EndTerms`). Moved from `_razor_crossing_core.cpp`
// (momwire#1517 step 4) so bs2's crossing fill runs the same code; `P::raise`
// raises Python's ValueError in the caller's terms, and `C` is the caller's
// context (`gz`, `c1`).
#pragma once

#include "_fma_inline.h"
#include "_py_text.h"
#include "_libm_complex_inline.h"  // `MW_NUMPY_CONTRACTS`
#include "_near_interface_eval.h"
#include "_triple_keys_core.h"  // momwire#2237 step 6: bs2 `pair_reuse`, keyed cross family

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace mw {
namespace crossing {
namespace {

using cd = std::complex<double>;
using ni_eval::Six;

constexpr double PLANE_TOL = 1e-12;     // `_crossing_fill._PLANE_TOL`
constexpr int64_t END_BATCH_PAIRS = 1 << 16;
constexpr int K_U = 0, K_V = 1, K_W = 2, K_DZPW = 5;  // KEYS order

// numpy's fused complex product (`_cmul.cmul`'s formula, operand order kept).
inline cd np_cmul(cd a, cd b) {
    return cd(mw_fma::exact(a.real(), b.real(), -(a.imag() * b.imag())),
              mw_fma::exact(a.real(), b.imag(), a.imag() * b.real()));
}
// numpy's complex division (`CDOUBLE_divide`, Smith's).
inline cd np_cdiv(cd a, cd b) {
    const double in1r = a.real(), in1i = a.imag(), in2r = b.real(), in2i = b.imag();
    const double in2r_abs = std::fabs(in2r), in2i_abs = std::fabs(in2i);
    if (in2r_abs >= in2i_abs) {
        if (in2r_abs == 0 && in2i_abs == 0) return cd(in1r / in2r_abs, in1i / in2i_abs);
        const double rat = in2i / in2r;
        const double scl = 1.0 / (in2r + in2i * rat);
        return cd((in1r + in1i * rat) * scl, (in1i - in1r * rat) * scl);
    }
    const double rat = in2r / in2i;
    const double scl = 1.0 / (in2i + in2r * rat);
    return cd((in1r * rat + in1i) * scl, (in1i * rat - in1r) * scl);
}
// CPython's complex product.
inline cd py_prod(cd a, cd b) {
    return cd(a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real());
}

// `%.6g`, Python's `:.6g`
std::string crossing_g6(double x) { return ::mw::pytext::py_format_g(x, 6); }

// `_on_plane_side(zrel, side, what)` on one value.
template <class P>
double on_plane_side(double z, bool above, const char *what) {
    const bool wrong = above ? z < 0.0 : z > 0.0;
    if (!wrong) return z;
    if (std::fabs(z) >= PLANE_TOL) {
        const char *side = above ? "above" : "below";
        P::raise(std::string("crossing fill: the ") + side + " axis's " + what + " sits " +
                    crossing_g6(std::fabs(z)) + " on the wrong side of ground_z, past the 1e-12 "
                    "tolerance that says a point IS the interface. The designed tables are "
                    "derived for z >= 0 >= z', so there is no honest side to put this on: an " +
                    side + " member must not cross the plane. Check the deck's crossing "
                    "junction -- exactly one above member and the rest below (momwire#852)");
    }
    return 0.0;
}

// A CSR of real samples (bspline's, razor's) or of complex ones (the
// sinusoidal sampler's, momwire#1718 S11b): `W` is the value type.
template <class W>
struct CSRT {
    int64_t n_rows = 0, n_cols = 0;
    std::vector<int64_t> indptr, indices;
    std::vector<W> data;
};
using CSR = CSRT<double>;

// Rows (r, c, v) to a canonical CSR (indices sorted within each row; no
// duplicates in our inputs).
CSR to_csr(int64_t n_rows, int64_t n_cols, std::vector<std::tuple<int64_t, int64_t, double>> t) {
    std::stable_sort(t.begin(), t.end(), [](const std::tuple<int64_t, int64_t, double> &a,
                                            const std::tuple<int64_t, int64_t, double> &b) {
        return std::get<0>(a) != std::get<0>(b) ? std::get<0>(a) < std::get<0>(b)
                                                : std::get<1>(a) < std::get<1>(b);
    });
    CSR m;
    m.n_rows = n_rows;
    m.n_cols = n_cols;
    m.indptr.assign(static_cast<size_t>(n_rows + 1), 0);
    for (const auto &e : t) m.indptr[static_cast<size_t>(std::get<0>(e)) + 1]++;
    for (int64_t r = 0; r < n_rows; r++) m.indptr[r + 1] += m.indptr[r];
    for (const auto &e : t) {
        m.indices.push_back(std::get<1>(e));
        m.data.push_back(std::get<2>(e));
    }
    return m;
}

template <class W>
struct EndT {
    double pt[3];
    double sign;
    std::vector<W> fv;  // (n_basis)
};
using End = EndT<double>;

template <class W>
struct AxisT {
    int64_t n_basis = 0;
    std::vector<double> nodes, t, w;  // (n, 3), (n, 3), (n)
    CSRT<W> F, Fd;
    std::vector<EndT<W>> ends;
    bool path_tested = false;
    std::vector<int64_t> segof;
    std::map<int64_t, std::vector<int64_t>> seg_rows;
    size_t n_nodes() const { return w.size(); }
};
using Axis = AxisT<double>;

// `_graded_u(h, toward_end, a, growth, gx, gw)`.
void graded_u(double h, bool toward_hi, double a, double growth, const std::vector<double> &gx,
              const std::vector<double> &gw, std::vector<double> &u, std::vector<double> &w) {
    std::vector<double> edges{0.0};
    double step = a;
    while (edges.back() + step < h) {
        edges.push_back(edges.back() + step);
        step *= growth;
    }
    edges.push_back(h);
    if (toward_hi) {
        std::vector<double> e(edges.size());
        for (size_t i = 0; i < edges.size(); i++) e[i] = h - edges[edges.size() - 1 - i];
        edges.swap(e);
    }
    for (size_t p = 0; p + 1 < edges.size(); p++) {
        const double mid = 0.5 * (edges[p] + edges[p + 1]);
        const double half = 0.5 * (edges[p + 1] - edges[p]);
        for (size_t k = 0; k < gx.size(); k++) {
            u.push_back(mid + half * gx[k]);
            w.push_back(half * gw[k]);
        }
    }
}

// `crossing_cheb`'s size measure (`ni_eval::crossing_cheb_in_scope`): the
// quadrature nodes one segment puts on a crossing axis at bs2's near knobs
// (`_crossing_fill.axis_data(ctx, seg_idx)`: 4 Gauss points, or on a segment
// with an end on the plane 4-point panels graded from `a_wire` by 4x,
// `graded_u`'s edges), counted from the segment's end heights and length
// alone, into `size.nodes`, and those of a segment with an end on the plane
// into `size.plane` as well. Both crossing fills, bs2's and razor2p's, size
// a deck by it.
inline void near_axis_size(double z_lo, double z_hi, double h, double gz, double a_wire, ni_eval::ChebAxisSize &size) {
    constexpr int q = 4, panel = 4;
    constexpr double growth = 4.0;
    if (!(std::fabs(z_lo - gz) < PLANE_TOL || std::fabs(z_hi - gz) < PLANE_TOL)) {
        size.nodes += q;
        return;
    }
    int64_t panels = 1;
    double edge = 0.0, step = a_wire;
    while (edge + step < h) {
        edge = edge + step;
        step *= growth;
        panels++;
    }
    size.nodes += panels * panel;
    size.plane += panels * panel;
}

// `crossing_cheb`'s table extents (rho_eff, z, d), both crossing fills'
// (momwire#2289 razor2p, bs2). Every row a serve forms pairs a point of an
// above segment with one of a below segment (quadrature nodes, wire ends,
// end and node point tests), so the segments' endpoints bound the horizontal
// distance, the height and the depth; `a_max`, the largest radius any row
// folds into rho, is folded in as the rows fold theirs. `visit(point)` calls
// `point(below, p)` on both endpoints p (x, y, z) of every segment the table
// serves, `below` its side; only the order within a side is the caller's, and
// min and max do not round, so it moves no bit.
template <class Visit>
std::array<double, 3> cheb_extents(double gz, double a_max, const Visit &visit) {
    double lo[2][2], hi[2][2];
    for (int s = 0; s < 2; s++)
        for (int a = 0; a < 2; a++) {
            lo[s][a] = HUGE_VAL;
            hi[s][a] = -HUGE_VAL;
        }
    double z = 0.0, d = 0.0;
    visit([&](int s, const double *p) {
        for (int a = 0; a < 2; a++) {
            lo[s][a] = std::min(lo[s][a], p[a]);
            hi[s][a] = std::max(hi[s][a], p[a]);
        }
        if (s)
            d = std::max(d, gz - p[2]);
        else
            z = std::max(z, p[2] - gz);
    });
    double span[2];
    for (int a = 0; a < 2; a++) span[a] = std::max(std::fabs(hi[0][a] - lo[1][a]), std::fabs(hi[1][a] - lo[0][a]));
    // one part in 1e9 over, so a row on the boundary is inside
    const double pad = 1.0 + 1e-9;
    return {std::hypot(std::hypot(span[0], span[1]), a_max) * pad, z * pad, d * pad};
}

// `_crossing_fill.near_plane_factor` (momwire#2354 follow-up): per segment,
// the factor on a crossing axis's plain Gauss order -- the field form's
// `near_q_factor(d, h)` (momwire#1004) of the distance from its centre to the
// nearest segment centre across the interface, 1 for a segment touching the
// plane -- or empty when no segment needs more than its axis's order (and
// on a deck with one medium only). `below`: per segment. Python's
// arithmetic: centres 0.5 * (l + r), distances sqrt((x x + y y) + z z).
// `halves` (momwire#2407): pairs (left, right) of solved segments that halve
// one caller segment (`feed_break`); each reads as its PARENT -- l of left,
// r of right, h[left] + h[right] -- as Python's `halves` does.
inline std::vector<int64_t> near_plane_factor(const double *seg_l_in, const double *seg_r_in, const double *h_in,
                                              const std::vector<char> &below, double gz,
                                              const std::vector<std::pair<int64_t, int64_t>> *halves = nullptr) {
    constexpr int64_t MAX_FACTOR = 16;  // `_below_interface._MAX_NEAR_Q_FACTOR`
    const size_t n = below.size();
    const double *seg_l = seg_l_in, *seg_r = seg_r_in, *h = h_in;
    std::vector<double> pl_v, pr_v, ph_v;
    if (halves != nullptr && !halves->empty()) {
        pl_v.assign(seg_l_in, seg_l_in + 3 * n);
        pr_v.assign(seg_r_in, seg_r_in + 3 * n);
        ph_v.assign(h_in, h_in + n);
        for (const auto &ab : *halves) {
            const size_t a = static_cast<size_t>(ab.first), b = static_cast<size_t>(ab.second);
            const double ph = h_in[a] + h_in[b];
            for (int k = 0; k < 3; k++) {
                const double l = seg_l_in[3 * a + k], r = seg_r_in[3 * b + k];
                pl_v[3 * a + k] = l;
                pl_v[3 * b + k] = l;
                pr_v[3 * a + k] = r;
                pr_v[3 * b + k] = r;
            }
            ph_v[a] = ph;
            ph_v[b] = ph;
        }
        seg_l = pl_v.data();
        seg_r = pr_v.data();
        h = ph_v.data();
    }
    std::vector<int64_t> side[2];
    for (size_t g = 0; g < n; g++) side[below[g] ? 1 : 0].push_back(static_cast<int64_t>(g));
    if (side[0].empty() || side[1].empty()) return {};
    std::vector<double> c(3 * n);
    for (size_t i = 0; i < 3 * n; i++) c[i] = 0.5 * (seg_l[i] + seg_r[i]);
    std::vector<int64_t> out(n, 1);
    bool any = false;
    for (int s = 0; s < 2; s++)
        for (int64_t g : side[s]) {
            if (std::fabs(seg_l[3 * g + 2] - gz) < PLANE_TOL || std::fabs(seg_r[3 * g + 2] - gz) < PLANE_TOL)
                continue;  // graded toward the plane already
            double d = 0.0;
            bool first = true;
            for (int64_t o : side[1 - s]) {
                const double dx = c[3 * o] - c[3 * g], dy = c[3 * o + 1] - c[3 * g + 1], dz = c[3 * o + 2] - c[3 * g + 2];
                const double r = std::sqrt((dx * dx + dy * dy) + dz * dz);
                if (first || r < d) d = r;
                first = false;
            }
            // `near_q_factor(d, h)`
            const double hh = h[g];
            if (!(d > 0.0) || !(hh > 0.0)) continue;
            const double ratio = hh / d;
            if (ratio <= 1.0 + 1e-9) continue;
            out[static_cast<size_t>(g)] = std::min(static_cast<int64_t>(std::ceil(ratio - 1e-9)), MAX_FACTOR);
            any = true;
        }
    if (!any) out.clear();
    return out;
}

// `_support_rows(ax, all nodes)`.
std::vector<int64_t> support_rows(const Axis &ax) {
    std::vector<int64_t> out;
    if (ax.path_tested) {
        for (int64_t r = 0; r < ax.F.n_rows; r++)
            if (ax.F.indptr[r + 1] > ax.F.indptr[r] || ax.Fd.indptr[r + 1] > ax.Fd.indptr[r]) out.push_back(r);
        return out;
    }
    std::set<int64_t> rows;
    std::set<int64_t> segs(ax.segof.begin(), ax.segof.end());
    for (int64_t g : segs) {
        auto it = ax.seg_rows.find(g);
        if (it != ax.seg_rows.end()) rows.insert(it->second.begin(), it->second.end());
    }
    return std::vector<int64_t>(rows.begin(), rows.end());
}

// `_row_weights(ax, all, rows)`: (F w tx, F w ty, F w tz, Fd w) restricted
// to `rows`.
std::array<CSR, 4> row_weights(const Axis &ax, const std::vector<int64_t> &rows) {
    std::array<CSR, 4> out;
    for (int m = 0; m < 4; m++) {
        CSR &o = out[static_cast<size_t>(m)];
        o.n_rows = static_cast<int64_t>(rows.size());
        o.n_cols = ax.F.n_cols;
        o.indptr.assign(rows.size() + 1, 0);
        const CSR &src = m < 3 ? ax.F : ax.Fd;
        for (size_t i = 0; i < rows.size(); i++) {
            const int64_t r = rows[i];
            for (int64_t jj = src.indptr[r]; jj < src.indptr[r + 1]; jj++) {
                const int64_t col = src.indices[jj];
                double v = src.data[jj] * ax.w[static_cast<size_t>(col)];
                if (m < 3) v = v * ax.t[3 * static_cast<size_t>(col) + m];
                o.indices.push_back(col);
                o.data.push_back(v);
            }
            o.indptr[i + 1] = static_cast<int64_t>(o.indices.size());
        }
    }
    return out;
}

// What a keyed main sandwich's tables did (`_crossing_fill._TRIPLE_KEY_STATS`'
// calls, asked, distinct, classes, merged, evaluated).
struct KeyedTally {
    int64_t calls = 0, asked = 0, distinct = 0, classes = 0, merged = 0, evaluated = 0;
};

// One block's memo and evaluator. `keys` (momwire#2237 step 6, bs2 `pair_reuse`
// keyed cross family): the fill's class map while a keyed `main_split`
// runs, else null. While it is set, `tables` and `table_index` ask every
// triple by its class representative (`_crossing_fill._tables_keyed`), and
// `tally` counts what they did; the ends, after the main, ask exactly.
struct BlockEval {
    ni_eval::Evaluator ev;
    ni_eval::Memo memo;
    triple_keys::TripleKeyMap *keys = nullptr;
    KeyedTally tally;
    // While set, `table_index` appends each call's fresh rows here
    // (`designed_index`'s `fresh`): bs2's split plan records them (momwire#2380).
    std::vector<double> *fresh = nullptr;
};

// The OpenMP team for the block's own loops: the evaluator's cap, held to
// what OpenMP would give (1 in the serial copy). Every loop it splits writes
// disjoint outputs, each one's arithmetic its serial order's.
int team(const BlockEval &be, size_t work) {
#if defined(_OPENMP)
    int nt = omp_get_max_threads();
    if (be.ev.n_threads > 0) nt = std::min(nt, be.ev.n_threads);
    return work < 4096 ? 1 : std::max(1, nt);
#else
    (void)be;
    (void)work;
    return 1;
#endif
}

// `_tables_keyed` (momwire#2237 step 6) over n asked points (rho already
// folded): the exact dedup, the classification and the representatives'
// groups in one pass (`TripleKeyMap::assign_asked`, as `_TripleKeys.
// classify_asked`), then the representatives' distinct rows through the
// block's memo (`designed_rows`, whose dedup is the identity on them: this
// is `designed_index` over rows that are already distinct, in the same
// order), each point answered as its representative's memo index.
void keyed_index(BlockEval &be, const double *re, const double *z, const double *zp, size_t n,
                 const std::vector<int64_t> *labels, uint32_t *idx) {
    if (labels != nullptr) throw std::invalid_argument("keyed triples take no group_labels");
    std::vector<double> urep;
    std::vector<int64_t> group(n);
    int64_t n_distinct = 0;
    const triple_keys::Counts c = be.keys->assign_asked(re, z, zp, n, urep, group.data(), &n_distinct);
    const size_t m = urep.size() / 3;
    std::vector<double> ur(m), uz(m), uzp(m);
    for (size_t j = 0; j < m; j++) {
        ur[j] = urep[3 * j];
        uz[j] = urep[3 * j + 1];
        uzp[j] = urep[3 * j + 2];
    }
    std::vector<uint32_t> uidx(m);
    const size_t before = be.memo.size();
    if (m) ni_eval::designed_index(be.ev, be.memo, ur.data(), uz.data(), uzp.data(), m, nullptr, uidx.data(), team(be, m));
    for (size_t i = 0; i < n; i++) idx[i] = uidx[static_cast<size_t>(group[i])];
    KeyedTally &t = be.tally;
    t.calls++;
    t.asked += static_cast<int64_t>(n);
    t.distinct += n_distinct;
    t.classes += c.n_new;
    t.merged += c.merged;
    t.evaluated += static_cast<int64_t>(be.memo.size() - before);
}

// `_tables(ctx_r, eps_t, k_p, rho, z, zp, rtol, memo, group_labels, keys)`
// over n asked points: rho folded with the radius; keyed when `be.keys` is.
void tables(BlockEval &be, double a_wire, const std::vector<double> &rho, const std::vector<double> &z,
            const std::vector<double> &zp, const std::vector<int64_t> *labels, std::vector<Six> &out) {
    std::vector<double> re(rho.size());
    for (size_t i = 0; i < rho.size(); i++) re[i] = std::hypot(rho[i], a_wire);
    out.resize(rho.size());
    if (be.keys != nullptr) {
        std::vector<uint32_t> idx(rho.size());
        keyed_index(be, re.data(), z.data(), zp.data(), rho.size(), labels, idx.data());
        for (size_t i = 0; i < idx.size(); i++) out[i] = be.memo.at(idx[i]);
        return;
    }
    ni_eval::designed_tables(be.ev, &be.memo, re.data(), z.data(), zp.data(), rho.size(),
                             labels ? labels->data() : nullptr, out.data());
}

// The same, each point answered as its value's index in the block's memo
// (`rho` already folded with the radius); keyed when `be.keys` is.
void table_index(BlockEval &be, const std::vector<double> &re, const std::vector<double> &z,
                 const std::vector<double> &zp, const std::vector<int64_t> *labels, std::vector<uint32_t> &idx) {
    idx.resize(re.size());
    if (be.keys != nullptr) {
        keyed_index(be, re.data(), z.data(), zp.data(), re.size(), labels, idx.data());
        return;
    }
    ni_eval::designed_index(be.ev, be.memo, re.data(), z.data(), zp.data(), re.size(),
                            labels ? labels->data() : nullptr, idx.data(), team(be, re.size()), be.fresh);
}

// A restricted fill's kept rows (momwire#2320): `keep[r]` for basis row r.
// A cross block t enters Z as `Z -= t; Z -= t.T`, so its entry (i, j)
// reaches a kept row exactly when i or j is kept, and an evaluation is needed
// only where one of its two points rests on a kept row's support.
using Keep = std::vector<char>;

// Per node of `ax`: whether a kept row has a live wing on its segment (a
// superset of the rows whose samples read the node, `seg_rows`).
template <class AX>
std::vector<char> nodes_kept(const AX &ax, const Keep &keep) {
    std::vector<char> out(ax.segof.size(), 0);
    std::map<int64_t, char> seg;
    for (size_t k = 0; k < ax.segof.size(); k++) {
        const int64_t s = ax.segof[k];
        auto it = seg.find(s);
        if (it == seg.end()) {
            char any = 0;
            auto r = ax.seg_rows.find(s);
            if (r != ax.seg_rows.end())
                for (int64_t m : r->second) any = any || keep[static_cast<size_t>(m)];
            it = seg.emplace(s, any).first;
        }
        out[k] = it->second;
    }
    return out;
}

// Whether an end's live rows meet the kept set: its rank-1 terms then reach a
// kept row on its own axis, against every node of the other one.
template <class W>
bool end_kept(const EndT<W> &e, const Keep &keep) {
    for (size_t i = 0; i < e.fv.size(); i++)
        if (e.fv[i] != 0.0 && keep[i]) return true;
    return false;
}

// A table call of a restricted fill: every point (re, z, zp) the square
// fill's call asks goes to the table's `preload`, so what the table builds
// is the square fill's, call for call (`CrossingCheb::preload`); then only
// `sel`'s points are asked of the memo, their indices into `idx` at their
// places, and every other place left `UNASKED`.
constexpr uint32_t UNASKED = 0xffffffffu;
// `pre` (momwire#2338), when given: only its points go to `preload`, in
// their order -- the caller leaves out points it has shown settled (a
// settled point builds nothing, and `preload`'s boxes are a sorted set and
// its twin rows the rest in order), and never a `sel` point.
inline void table_index_kept(BlockEval &be, const std::vector<double> &re, const std::vector<double> &z,
                             const std::vector<double> &zp, const std::vector<int64_t> *labels,
                             const std::vector<char> &sel, std::vector<uint32_t> &idx,
                             const std::vector<char> *pre = nullptr) {
    if (be.memo.cheb == nullptr || be.keys != nullptr)
        throw std::logic_error("crossing: a restricted serve needs the table and no class map");
    if (pre == nullptr) {
        be.memo.cheb->preload(re.data(), z.data(), zp.data(), re.size());
    } else {
        std::vector<double> pr, pz, pzp;
        for (size_t i = 0; i < re.size(); i++) {
            if (!(*pre)[i]) continue;
            pr.push_back(re[i]);
            pz.push_back(z[i]);
            pzp.push_back(zp[i]);
        }
        be.memo.cheb->preload(pr.data(), pz.data(), pzp.data(), pr.size());
    }
    std::vector<double> r2, z2, zp2;
    std::vector<int64_t> l2;
    for (size_t i = 0; i < re.size(); i++) {
        if (!sel[i]) continue;
        r2.push_back(re[i]);
        z2.push_back(z[i]);
        zp2.push_back(zp[i]);
        if (labels) l2.push_back((*labels)[i]);
    }
    std::vector<uint32_t> got;
    table_index(be, r2, z2, zp2, labels ? &l2 : nullptr, got);
    idx.assign(re.size(), UNASKED);
    size_t q = 0;
    for (size_t i = 0; i < re.size(); i++)
        if (sel[i]) idx[i] = got[q++];
}

// One key of every memo value, contiguous (the contractions' gathers).
std::vector<cd> key_plane(const ni_eval::Memo &memo, int key) {
    std::vector<cd> out(memo.size());
    for (size_t j = 0; j < out.size(); j++) out[j] = memo.at(static_cast<uint32_t>(j))[static_cast<size_t>(key)];
    return out;
}

// One real CSR row against complex v: each part's products summed in the
// row's order (`(M @ v.real) + 1j (M @ v.imag)`, scipy's row loop). Plain
// restrict-qualified pointers: through the vectors' accessors the loop ran
// ten times slower, with the same arithmetic.
inline void csr_row_dot(const int64_t *__restrict ix, const double *__restrict d, int64_t j0, int64_t j1,
                        const double *__restrict v, double &re_out, double &im_out) {
    double re = 0.0, im = 0.0;
    for (int64_t jj = j0; jj < j1; jj++) {
        const double *x = v + 2 * ix[jj];
        const double a = d[jj];
        re += a * x[0];
        im += a * x[1];
    }
    re_out = re;
    im_out = im;
}

// y[c] += a * tab[ix[c]], each part one product and one sum (no FMA): the
// left products' inner loop, with nothing aliased so it vectorizes alike in
// the serial and the threaded copy (elementwise, so its bits never depend on
// how it is vectorized).
void axpy_gather(cd *__restrict y, const cd *__restrict tab, const uint32_t *__restrict ix, double a,
                 size_t n) {
    double *__restrict yd = reinterpret_cast<double *>(y);
    const double *__restrict td = reinterpret_cast<const double *>(tab);
    for (size_t cc = 0; cc < n; cc++) {
        const size_t k = 2 * static_cast<size_t>(ix[cc]);
        yd[2 * cc] = yd[2 * cc] + a * td[k];
        yd[2 * cc + 1] = yd[2 * cc + 1] + a * td[k + 1];
    }
}

// `_end_vectors` over one loop's ends against `line`: per end, (sign, fv,
// vV, vW) with vV = Fd_line (w V), vW = F_line (w tz W); the tables from
// `_end_tables`' labelled spans through the block's memo. `end_above`: the
// end in the z slot (`_above_end_args`), else in z' (`_below_end_args`).
template <class W>
struct EndVecT {
    double sign;
    const std::vector<W> *fv;
    std::vector<cd> vV, vW;
};
using EndVec = EndVecT<double>;

std::vector<cd> real_matvec(const CSR &M, const std::vector<cd> &v) {
    std::vector<cd> out(static_cast<size_t>(M.n_rows));
    const int64_t *ip = M.indptr.data();
    const int64_t *ix = M.indices.data();
    const double *d = M.data.data();
    const double *vd = reinterpret_cast<const double *>(v.data());
    double *od = reinterpret_cast<double *>(out.data());
    for (int64_t i = 0; i < M.n_rows; i++) csr_row_dot(ix, d, ip[i], ip[i + 1], vd, od[2 * i], od[2 * i + 1]);
    return out;
}

// `_real_matvec_c_numpy(M, v)` for a COMPLEX CSR (the sinusoidal sampler's
// samples, which `end_matvecs` does not serve, momwire#1718 S11b): `(M @
// v.real) + 1j * (M @ v.imag)`, each half scipy's `csr_matvec` of the CSR
// against the part promoted to (x, 0) (sparsetools' complex product, plain
// on x86-64 and contracted on arm64, then the sum from zero), `1j * y`
// numpy's product, then numpy's sum.
inline std::vector<cd> real_matvec(const CSRT<cd> &M, const std::vector<cd> &v) {
    std::vector<cd> out(static_cast<size_t>(M.n_rows));
    for (int64_t i = 0; i < M.n_rows; i++) {
        double ar = 0.0, ai = 0.0, br = 0.0, bi = 0.0;
        for (int64_t jj = M.indptr[static_cast<size_t>(i)]; jj < M.indptr[static_cast<size_t>(i) + 1]; jj++) {
            const cd d = M.data[static_cast<size_t>(jj)];
            const cd x = v[static_cast<size_t>(M.indices[static_cast<size_t>(jj)])];
#if MW_NUMPY_CONTRACTS
            const double p_r = mw_fma::exact(d.real(), x.real(), -(d.imag() * 0.0));
            const double p_i = mw_fma::exact(d.real(), 0.0, d.imag() * x.real());
            const double q_r = mw_fma::exact(d.real(), x.imag(), -(d.imag() * 0.0));
            const double q_i = mw_fma::exact(d.real(), 0.0, d.imag() * x.imag());
#else
            const double p_r = d.real() * x.real() - d.imag() * 0.0;
            const double p_i = d.real() * 0.0 + d.imag() * x.real();
            const double q_r = d.real() * x.imag() - d.imag() * 0.0;
            const double q_i = d.real() * 0.0 + d.imag() * x.imag();
#endif
            ar = ar + p_r;
            ai = ai + p_i;
            br = br + q_r;
            bi = bi + q_i;
        }
        const cd j = np_cmul(cd(0.0, 1.0), cd(br, bi));
        out[static_cast<size_t>(i)] = cd(ar + j.real(), ai + j.imag());
    }
    return out;
}

// `_LineZ`: the line's plane-side z, formed once (refusing at the first
// node), for an end loop whose ends are on the `end_above` side.
template <class P, class CX, class WT>
std::vector<double> end_line_z(const CX &c, const AxisT<WT> &line, bool end_above) {
    const size_t n = line.n_nodes();
    std::vector<double> line_z(n);
    for (size_t k = 0; k < n; k++)
        line_z[k] = on_plane_side<P>(line.nodes[3 * k + 2] - c.gz, !end_above, "quadrature node");
    return line_z;
}

// An end loop's batch size in ends: END_BATCH_PAIRS pairs.
inline size_t end_batch_ends(size_t n_nodes) {
    return std::max<size_t>(1, static_cast<size_t>(END_BATCH_PAIRS) / std::max<size_t>(1, n_nodes));
}

// The points ends [g0, g1) ask against the line, end-major (end e's node k
// at (e - g0) * n + k): rho folded with the radius, z, z' and the end's
// label. The ends' own z are refused in order before any point is formed.
// `end_vectors_each` asks its memo exactly these, and so does
// `end_loop_points`: one formation, so the two cannot disagree on a bit.
template <class P, class CX, class WT>
void end_batch_points(const CX &c, const BlockEval &be, double a_wire, const std::vector<EndT<WT>> &ends, size_t g0,
                      size_t g1, const AxisT<WT> &line, bool end_above, const std::vector<double> &line_z,
                      std::vector<double> &re, std::vector<double> &z, std::vector<double> &zp,
                      std::vector<int64_t> &lab) {
    const size_t n = line.n_nodes();
    const size_t ne = g1 - g0;
    std::vector<double> endz(ne);
    for (size_t e = g0; e < g1; e++) endz[e - g0] = on_plane_side<P>(ends[e].pt[2] - c.gz, end_above, "end point");
    re.resize(ne * n);
    z.resize(ne * n);
    zp.resize(ne * n);
    lab.resize(ne * n);
    const std::ptrdiff_t nep = static_cast<std::ptrdiff_t>(ne);
    const int nt = team(be, ne * n);
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
#else
    (void)nt;
#endif
    for (std::ptrdiff_t ep = 0; ep < nep; ep++) {
        const size_t e = static_cast<size_t>(ep);
        const EndT<WT> &E = ends[g0 + e];
        for (size_t k = 0; k < n; k++) {
            const double *q = &line.nodes[3 * k];
            const size_t i = e * n + k;
            const double rho = end_above ? std::hypot(E.pt[0] - q[0], E.pt[1] - q[1])
                                         : std::hypot(q[0] - E.pt[0], q[1] - E.pt[1]);
            re[i] = std::hypot(rho, a_wire);
            z[i] = end_above ? endz[e] : line_z[k];
            zp[i] = end_above ? line_z[k] : endz[e];
            lab[i] = static_cast<int64_t>(e);
        }
    }
}

// Every point the loop `end_vectors_each(c, be, a_wire, ends, line,
// end_above, ...)` asks its memo, batch after batch (repeats kept), appended
// to (re, z, zp); throws where that loop would, before it evaluates anything.
// No memo is read or written (momwire#2237 step 1b: the keys a shared main's
// memo is restricted to, `memo_restricted`).
template <class P, class CX, class WT>
void end_loop_points(const CX &c, const BlockEval &be, double a_wire, const std::vector<EndT<WT>> &ends,
                     const AxisT<WT> &line, bool end_above, std::vector<double> &re, std::vector<double> &z,
                     std::vector<double> &zp) {
    if (ends.empty()) return;
    const std::vector<double> line_z = end_line_z<P>(c, line, end_above);
    const size_t per = end_batch_ends(line.n_nodes());
    std::vector<double> bre, bz, bzp;
    std::vector<int64_t> lab;
    for (size_t g0 = 0; g0 < ends.size(); g0 += per) {
        const size_t g1 = std::min(ends.size(), g0 + per);
        end_batch_points<P>(c, be, a_wire, ends, g0, g1, line, end_above, line_z, bre, bz, bzp, lab);
        re.insert(re.end(), bre.begin(), bre.end());
        z.insert(z.end(), bz.begin(), bz.end());
        zp.insert(zp.end(), bzp.begin(), bzp.end());
    }
}

// A fresh memo, `out`, holding exactly what `memo` holds among the n asked
// points (re, z, zp) -- the same keys with the very values stored -- and
// `memo`'s sheet plan; `memo` is not changed (`_crossing_fill._memo_restricted`,
// momwire#2237). A caller that asks `out` only points among these gets the
// hit / fresh decisions, and so the bits, `memo` would have given it: a memo
// decides only which rows are fresh and what a hit returns, and the column
// cache `out` starts without is value-neutral. Returns the rows held.
inline size_t memo_restricted(const ni_eval::Memo &memo, const std::vector<double> &re, const std::vector<double> &z,
                              const std::vector<double> &zp, ni_eval::Memo &out) {
    size_t held = 0;
    for (size_t i = 0; i < re.size(); i++) {
        const double row[3] = {re[i], z[i], zp[i]};
        const uint32_t at = memo.find(row);
        if (at == ni_eval::TripleIndex::NONE || out.find(row) != ni_eval::TripleIndex::NONE) continue;
        out.insert(row, memo.at(at));
        held++;
    }
    out.plan = memo.plan;
    out.have_plan = memo.have_plan;
    return held;
}

// `fn(batch)` takes each batch of END_BATCH_PAIRS pairs in end order, so a
// caller that folds the ends in order holds one batch's vectors, not every
// end's (two basis-length complex rows each).
// `keep` (momwire#2320, a restricted fill's kept rows): an end whose live rows
// meet it is asked at every line node, any other end only at the nodes a kept
// row's support reads (`nodes_kept`) -- a vector's entry for a kept row sums
// those nodes alone, and an end off the kept rows reaches Z only through the
// kept rows' entries. The vectors' other entries are partial sums that no
// kept row reads.
template <class P, class CX, class WT, class Fn>
void end_vectors_each(const CX &c, BlockEval &be, double a_wire, const std::vector<EndT<WT>> &ends,
                      const AxisT<WT> &line, bool end_above, const Fn &fn, const Keep *keep = nullptr) {
    const size_t n = line.n_nodes();
    if (ends.empty()) return;
    const std::vector<double> line_z = end_line_z<P>(c, line, end_above);
    std::vector<double> w(n), w_tz(n);
    for (size_t k = 0; k < n; k++) {
        w[k] = line.w[k];
        w_tz[k] = line.w[k] * line.t[3 * k + 2];
    }
    const size_t per = end_batch_ends(n);
    std::vector<EndVecT<WT>> out;
    std::vector<double> re, z, zp;
    std::vector<int64_t> lab;
    std::vector<uint32_t> te;
    std::vector<char> line_kept, sel;
    if (keep != nullptr) line_kept = nodes_kept(line, *keep);
    for (size_t g0 = 0; g0 < ends.size(); g0 += per) {
        const size_t g1 = std::min(ends.size(), g0 + per);
        const size_t ne = g1 - g0;
        out.clear();
        out.resize(ne);
        end_batch_points<P>(c, be, a_wire, ends, g0, g1, line, end_above, line_z, re, z, zp, lab);
        const std::ptrdiff_t nep = static_cast<std::ptrdiff_t>(ne);
        const int nt = team(be, ne * n);
        if (keep != nullptr) {
            sel.assign(ne * n, 0);
            for (size_t e = 0; e < ne; e++) {
                const bool all = end_kept(ends[g0 + e], *keep);
                for (size_t k = 0; k < n; k++) sel[e * n + k] = all || line_kept[k];
            }
            table_index_kept(be, re, z, zp, ne > 1 ? &lab : nullptr, sel, te);
#if defined(_OPENMP)
            #pragma omp parallel num_threads(nt) if (nt > 1)
#endif
            {
            std::vector<cd> V(n), W(n);
#if defined(_OPENMP)
            #pragma omp for schedule(dynamic)
#endif
            for (std::ptrdiff_t ep = 0; ep < nep; ep++) {
                const size_t e = static_cast<size_t>(ep);
                for (size_t k = 0; k < n; k++) {
                    const uint32_t at = te[e * n + k];
                    if (at == UNASKED) {
                        V[k] = W[k] = cd(0.0, 0.0);
                        continue;
                    }
                    const Six &s = be.memo.at(at);
                    V[k] = np_cmul(cd(w[k], 0.0), s[K_V]);
                    W[k] = np_cmul(cd(w_tz[k], 0.0), s[K_W]);
                }
                EndVecT<WT> &ev = out[e];
                ev.sign = ends[g0 + e].sign;
                ev.fv = &ends[g0 + e].fv;
                ev.vV = real_matvec(line.Fd, V);
                ev.vW = real_matvec(line.F, W);
            }
            }
            fn(static_cast<const std::vector<EndVecT<WT>> &>(out));
            continue;
        }
        table_index(be, re, z, zp, ne > 1 ? &lab : nullptr, te);
#if defined(_OPENMP)
        #pragma omp parallel num_threads(nt) if (nt > 1)
#endif
        {
        std::vector<cd> V(n), W(n);  // each thread's, reused end to end
#if defined(_OPENMP)
        #pragma omp for schedule(dynamic)
#endif
        for (std::ptrdiff_t ep = 0; ep < nep; ep++) {
            const size_t e = static_cast<size_t>(ep);
            for (size_t k = 0; k < n; k++) {
                const Six &s = be.memo.at(te[e * n + k]);
                // `w * V`: numpy's (w + 0j)(V): each part one rounding.
                V[k] = np_cmul(cd(w[k], 0.0), s[K_V]);
                W[k] = np_cmul(cd(w_tz[k], 0.0), s[K_W]);
            }
            EndVecT<WT> &ev = out[e];
            ev.sign = ends[g0 + e].sign;
            ev.fv = &ends[g0 + e].fv;
            ev.vV = real_matvec(line.Fd, V);
            ev.vW = real_matvec(line.F, W);
        }
        }
        fn(static_cast<const std::vector<EndVecT<WT>> &>(out));
    }
}

// Every end's vectors at once.
template <class P, class CX, class WT>
std::vector<EndVecT<WT>> end_vectors(const CX &c, BlockEval &be, double a_wire, const std::vector<EndT<WT>> &ends,
                                     const AxisT<WT> &line, bool end_above) {
    std::vector<EndVecT<WT>> all;
    all.reserve(ends.size());
    end_vectors_each<P>(c, be, a_wire, ends, line, end_above, [&](const std::vector<EndVecT<WT>> &batch) {
        for (const EndVecT<WT> &ev : batch) all.push_back(ev);
    });
    return all;
}

// An (nR x nC) cross block held on its live support alone, `rows` x `cols`
// ((|rows|, |cols|) row-major; `_crossing_fill._Support`, momwire#1941):
// every entry off it is an exact +0, so it is never stored. `pos_r` /
// `pos_c` map a row / column to its place, -1 off the support. A nonzero
// write off the support is a support that misses a live row, so it throws
// rather than drop the entry.
struct Held {
    int64_t nR = 0, nC = 0;
    std::vector<int64_t> rows, cols, pos_r, pos_c;
    std::vector<cd> v;

    Held(std::vector<int64_t> rows_, std::vector<int64_t> cols_, int64_t nR_, int64_t nC_)
        : nR(nR_), nC(nC_), rows(std::move(rows_)), cols(std::move(cols_)),
          pos_r(static_cast<size_t>(nR_), -1), pos_c(static_cast<size_t>(nC_), -1),
          v(rows.size() * cols.size(), cd(0.0, 0.0)) {
        for (size_t i = 0; i < rows.size(); i++) pos_r[static_cast<size_t>(rows[i])] = static_cast<int64_t>(i);
        for (size_t j = 0; j < cols.size(); j++) pos_c[static_cast<size_t>(cols[j])] = static_cast<int64_t>(j);
    }
    int64_t row_of(int64_t r) const {
        const int64_t p = pos_r[static_cast<size_t>(r)];
        if (p < 0) throw std::logic_error("crossing block: a write reaches a row its live support lacks");
        return p;
    }
    int64_t col_of(int64_t c) const {
        const int64_t q = pos_c[static_cast<size_t>(c)];
        if (q < 0) throw std::logic_error("crossing block: a write reaches a column its live support lacks");
        return q;
    }
    cd &at(int64_t pr, int64_t pc) { return v[static_cast<size_t>(pr) * cols.size() + static_cast<size_t>(pc)]; }
    // `d += x` at (r, c) for a scatter that visits the whole block: off the
    // support `x` must be an exact zero, which the full block's +0 entry
    // would have absorbed unchanged.
    void add(int64_t r, int64_t c, cd x) {
        const int64_t p = pos_r[static_cast<size_t>(r)], q = pos_c[static_cast<size_t>(c)];
        if (p < 0 || q < 0) {
            if (x.real() != 0.0 || x.imag() != 0.0)
                throw std::logic_error("crossing block: a nonzero entry off its live support");
            return;
        }
        cd &d = at(p, q);
        d = cd(d.real() + x.real(), d.imag() + x.imag());
    }
    // The whole (nR, nC) block, for the test hook's stages only.
    std::vector<cd> dense() const {
        std::vector<cd> out(static_cast<size_t>(nR * nC), cd(0.0, 0.0));
        for (size_t i = 0; i < rows.size(); i++)
            for (size_t j = 0; j < cols.size(); j++)
                out[static_cast<size_t>(rows[i] * nC + cols[j])] = v[i * cols.size() + j];
        return out;
    }
};

// No corner (razor's path-tested rows).
struct NoCorner {
    void operator()(std::vector<cd> &, const std::vector<int64_t> &, int64_t) const {}
};

// `_ends_and_corner_rc(..., corner=False)` + `_EndTerms.answer(out=t)`: the
// row loop (R's ends against C's line; V then W) and the column loop (C's
// ends against R's line; W then V), each a rank-1 update into E_r / E_c, then
// scattered into t (nR x nC, held on its live support).
// `corner(E_r, posLA, nC)` adds the designed corner into E_r ((|LA|, nC)
// row-major, R's live rows) after both loops, before the scatter.
// `row_ends` / `col_ends` (`_ends_and_corner`'s `test_ends` / `source_ends`):
// either loop skipped, its live set still the axis's (a two-radius node runs
// the two loops at two radii, `cross_complete_blocks_two_radius`).
// `keep` (momwire#2320): a restricted fill's kept rows, each loop's ends
// asked as `end_vectors_each` restricts them; every entry of t a kept row
// reads is the unrestricted one's, the others are partial.
template <class P, class CX, class CornerFn = NoCorner>
void add_end_terms(const CX &c, BlockEval &be, double a_wire, const Axis &R, const Axis &C,
                   bool r_above, Held &t, const CornerFn &corner = CornerFn(),
                   bool row_ends = true, bool col_ends = true, const Keep *keep = nullptr) {
    const int64_t nR = R.n_basis, nC = C.n_basis;
    auto live = [](const Axis &ax) {
        std::set<int64_t> s;
        for (const End &e : ax.ends)
            for (size_t i = 0; i < e.fv.size(); i++)
                if (e.fv[i] != 0.0) s.insert(static_cast<int64_t>(i));
        return std::vector<int64_t>(s.begin(), s.end());
    };
    const std::vector<int64_t> LA = live(R), LB = live(C);
    std::vector<int64_t> posLA(static_cast<size_t>(nR), -1), posLB(static_cast<size_t>(nC), -1);
    for (size_t i = 0; i < LA.size(); i++) posLA[static_cast<size_t>(LA[i])] = static_cast<int64_t>(i);
    for (size_t i = 0; i < LB.size(); i++) posLB[static_cast<size_t>(LB[i])] = static_cast<int64_t>(i);
    std::vector<cd> E_r(LA.size() * static_cast<size_t>(nC), cd(0.0, 0.0));
    std::vector<cd> E_c(static_cast<size_t>(nR) * LB.size(), cd(0.0, 0.0));
    const cd neg_c1(-c.c1.real(), -c.c1.imag());
    // Row loop: R's ends against C's line, folded a batch of ends at a time.
    auto row_fold = [&](const std::vector<EndVec> &evs) {
        // Columns split over the team; each entry takes the ends' rank-1
        // terms in end order, as the serial loop adds them.
        const int nt = team(be, evs.size() * static_cast<size_t>(nC));
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static, 1) num_threads(nt) if (nt > 1)
#endif
        for (int ch = 0; ch < nt; ch++) {
            const int64_t j0 = nC * ch / nt, j1 = nC * (ch + 1) / nt;
            for (const EndVec &ev : evs) {
                const cd s_plus = py_prod(c.c1, cd(ev.sign, 0.0));
                const cd s_minus = py_prod(neg_c1, cd(ev.sign, 0.0));
                for (int pass = 0; pass < 2; pass++) {
                    const std::vector<cd> &vec = pass == 0 ? ev.vV : ev.vW;
                    const cd scale = pass == 0 ? s_plus : s_minus;
                    for (size_t i = 0; i < ev.fv->size(); i++) {
                        const double fvi = (*ev.fv)[i];
                        if (fvi == 0.0) continue;
                        cd *row = &E_r[static_cast<size_t>(posLA[i]) * static_cast<size_t>(nC)];
                        for (int64_t j = j0; j < j1; j++) {
                            const cd o = np_cmul(np_cmul(cd(fvi, 0.0), vec[static_cast<size_t>(j)]), scale);
                            row[j] = cd(row[j].real() + o.real(), row[j].imag() + o.imag());
                        }
                    }
                }
            }
        }
    };
    if (row_ends) end_vectors_each<P>(c, be, a_wire, R.ends, C, r_above, row_fold, keep);
    // Column loop: C's ends against R's line (W, then V), batched the same way.
    auto col_fold = [&](const std::vector<EndVec> &evs) {
        // Rows split over the team (E_r's rows LA and E_c's rows apart);
        // each entry takes the ends' terms in end order, as serially.
        const int64_t nLA = static_cast<int64_t>(LA.size());
        const int nt = team(be, evs.size() * static_cast<size_t>(nR));
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static, 1) num_threads(nt) if (nt > 1)
#endif
        for (int ch = 0; ch < nt; ch++) {
            const int64_t a0 = nLA * ch / nt, a1 = nLA * (ch + 1) / nt;
            const int64_t r0 = nR * ch / nt, r1 = nR * (ch + 1) / nt;
            for (const EndVec &ev : evs) {
                const cd s_plus = py_prod(c.c1, cd(ev.sign, 0.0));
                const cd s_minus = py_prod(neg_c1, cd(ev.sign, 0.0));
                for (int pass = 0; pass < 2; pass++) {
                    const std::vector<cd> &vec = pass == 0 ? ev.vW : ev.vV;
                    const cd scale = pass == 0 ? s_minus : s_plus;
                    for (size_t jn = 0; jn < ev.fv->size(); jn++) {
                        const double fvj = (*ev.fv)[jn];
                        if (fvj == 0.0) continue;
                        // E_r's columns (rows LA), then E_c's (every row).
                        for (int64_t i = a0; i < a1; i++) {
                            const cd o = np_cmul(np_cmul(vec[static_cast<size_t>(LA[static_cast<size_t>(i)])], cd(fvj, 0.0)), scale);
                            cd &e = E_r[static_cast<size_t>(i) * static_cast<size_t>(nC) + jn];
                            e = cd(e.real() + o.real(), e.imag() + o.imag());
                        }
                        for (int64_t i = r0; i < r1; i++) {
                            const cd o = np_cmul(np_cmul(vec[static_cast<size_t>(i)], cd(fvj, 0.0)), scale);
                            cd &e = E_c[static_cast<size_t>(i) * LB.size() + static_cast<size_t>(posLB[jn])];
                            e = cd(e.real() + o.real(), e.imag() + o.imag());
                        }
                    }
                }
            }
        }
    };
    if (col_ends) end_vectors_each<P>(c, be, a_wire, C.ends, R, !r_above, col_fold, keep);
    corner(E_r, posLA, nC);
    // `answer`: E_c[LA, :] = 0; dest[LA, :] += E_r; dest[:, LB] += E_c.
    for (int64_t a : LA)
        for (size_t j = 0; j < LB.size(); j++) E_c[static_cast<size_t>(a) * LB.size() + j] = cd(0.0, 0.0);
    for (size_t i = 0; i < LA.size(); i++)
        for (int64_t j = 0; j < nC; j++) t.add(LA[i], j, E_r[i * static_cast<size_t>(nC) + static_cast<size_t>(j)]);
    for (int64_t i = 0; i < nR; i++)
        for (size_t j = 0; j < LB.size(); j++) t.add(i, LB[j], E_c[static_cast<size_t>(i) * LB.size() + j]);
}

}  // namespace
}  // namespace crossing
}  // namespace mw
