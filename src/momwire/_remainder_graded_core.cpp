// See `_remainder_graded_core.h`. roots01 .. panels and the layout half of
// `inner_panels` moved verbatim from `_bspline_fill_core.cpp` (momwire#2298).
#include "_remainder_graded_core.h"

#include "_razor_front_core.h"  // `leggauss`: `_quadrature.leggauss`'s frozen table
#include "_somm_pairs_core.h"
#include "_somm_proj_core.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>

namespace mw {
namespace graded {

// `_roots01(a, b, c)`: (task, u) of the real roots in (0, 1)
void roots01(const std::vector<double> &a, const std::vector<double> &b, const std::vector<double> &c,
             std::vector<int64_t> &ko, std::vector<double> &uo) {
    const size_t n = a.size();
    std::vector<int64_t> kl, kq;
    std::vector<double> ul, r1, r2;
    for (size_t i = 0; i < n; i++) {
        const double scale = (std::fabs(a[i]) + std::fabs(b[i])) + std::fabs(c[i]);
        const bool lin = std::fabs(a[i]) <= 1e-14 * scale;
        if (lin) {
            if (std::fabs(b[i]) > 0.0) {
                kl.push_back(static_cast<int64_t>(i));
                ul.push_back(-c[i] / b[i]);
            }
            continue;
        }
        const double disc = b[i] * b[i] - (4.0 * a[i]) * c[i];
        if (!(disc >= 0.0)) continue;
        const double sq = std::sqrt(disc);
        const double bb = b[i];
        const double q = -0.5 * (bb + (bb >= 0.0 ? sq : -sq));
        kq.push_back(static_cast<int64_t>(i));
        r1.push_back(q / a[i]);
        r2.push_back(q != 0.0 ? c[i] / q : std::nan(""));
    }
    const auto keep = [&](int64_t k, double u) {
        if (std::isfinite(u) && u > 0.0 && u < 1.0) {
            ko.push_back(k);
            uo.push_back(u);
        }
    };
    for (size_t t = 0; t < kl.size(); t++) keep(kl[t], ul[t]);
    for (size_t t = 0; t < kq.size(); t++) keep(kq[t], r1[t]);
    for (size_t t = 0; t < kq.size(); t++) keep(kq[t], r2[t]);
}

Lattice lattice_of(const somm_core::Grid &g) {
    Lattice L;
    L.th_split = 30.0 * (M_PI / 180.0);  // math.radians(_SOMM_TH_SPLIT_DEG)
    const double rb = g.r_break, rn = g.r_near, r1 = g.r1_max;
    const double bounds[3][2] = {{0.0, rb}, {rb, rn}, {rn, r1}};
    for (size_t idx = 0; idx < g.regions.size(); idx++) {
        const auto &reg = g.regions[idx];
        L.rows.push_back({reg.r0, reg.dr, reg.n_r, bounds[idx / 2][0], bounds[idx / 2][1], idx % 2 == 1});
    }
    for (double r : {rb, rn})
        if (0.0 < r && r < r1) L.breaks.push_back(r);
    return L;
}

// `_crossings(P, C, D, gz, lattice)`: (task, u) where the pair (P, C + u D)
// crosses an interpolant seam
void crossings(const std::vector<V3> &P, const std::vector<V3> &C, const std::vector<V3> &D, double gz,
               const Lattice &lat, std::vector<int64_t> &task, std::vector<double> &root) {
    const size_t T = P.size();
    std::vector<double> h0x(T), h0y(T), hdx(T), hdy(T), c0(T), c1(T), hh0(T), hdd(T), h0d(T);
    for (size_t i = 0; i < T; i++) {
        h0x[i] = P[i].x - C[i].x;
        h0y[i] = P[i].y - C[i].y;
        hdx[i] = -D[i].x;
        hdy[i] = -D[i].y;
        c0[i] = (P[i].z - gz) + (C[i].z - gz);
        c1[i] = D[i].z;
        hh0[i] = edot2(h0x[i], h0y[i], h0x[i], h0y[i]);
        hdd[i] = edot2(hdx[i], hdy[i], hdx[i], hdy[i]);
        h0d[i] = edot2(h0x[i], h0y[i], hdx[i], hdy[i]);
    }
    const double t2 = std::pow(std::tan(lat.th_split), 2.0);
    {
        std::vector<double> a(T), b(T), c(T);
        for (size_t i = 0; i < T; i++) {
            a[i] = c1[i] * c1[i] - t2 * hdd[i];
            b[i] = (2.0 * c0[i]) * c1[i] - (2.0 * t2) * h0d[i];
            c[i] = c0[i] * c0[i] - t2 * hh0[i];
        }
        roots01(a, b, c, task, root);
    }
    std::vector<double> A(T), Bq(T), C0(T), r_lo(T), r_hi(T);
    for (size_t i = 0; i < T; i++) {
        A[i] = hdd[i] + c1[i] * c1[i];
        Bq[i] = 2.0 * h0d[i] + (2.0 * c0[i]) * c1[i];
        C0[i] = hh0[i] + c0[i] * c0[i];
        const double us = npclip(A[i] > 0.0 ? -Bq[i] / (2.0 * A[i]) : 0.0, 0.0, 1.0);
        const auto r2 = [&](double uu) { return ((A[i] * uu) * uu + Bq[i] * uu) + C0[i]; };
        r_lo[i] = std::sqrt(npmax(r2(us), 0.0));
        r_hi[i] = std::sqrt(npmax(npmax(r2(0.0), r2(1.0)), 0.0));
    }
    for (double r : lat.breaks) {
        std::vector<double> c(T);
        for (size_t i = 0; i < T; i++) c[i] = C0[i] - r * r;
        roots01(A, Bq, c, task, root);
    }
    for (const auto &row : lat.rows) {
        std::vector<int64_t> own;
        std::vector<double> kk;
        for (size_t i = 0; i < T; i++) {
            const double a_lo = npmax(r_lo[i], row.lo), a_hi = npmin(r_hi[i], row.hi);
            const double k0 = npmax(std::ceil((a_lo - row.r0) / row.dr), 1.0);
            const double k1 = npmin(std::floor((a_hi - row.r0) / row.dr), static_cast<double>(row.n_r - 1));
            const double nn = npmax(k1 - k0 + 1.0, 0.0);
            const int64_t n = static_cast<int64_t>(nn);
            for (int64_t t = 0; t < n; t++) {
                own.push_back(static_cast<int64_t>(i));
                kk.push_back(k0 + static_cast<double>(t));
            }
        }
        if (own.empty()) continue;
        std::vector<double> a(own.size()), b(own.size()), c(own.size());
        for (size_t t = 0; t < own.size(); t++) {
            const size_t i = static_cast<size_t>(own[t]);
            const double rr = row.r0 + kk[t] * row.dr;
            a[t] = A[i];
            b[t] = Bq[i];
            c[t] = C0[i] - rr * rr;
        }
        std::vector<int64_t> k;
        std::vector<double> u;
        roots01(a, b, c, k, u);
        for (size_t t = 0; t < k.size(); t++) {
            const size_t i = static_cast<size_t>(own[static_cast<size_t>(k[t])]);
            const double rho = std::hypot(h0x[i] + u[t] * hdx[i], h0y[i] + u[t] * hdy[i]);
            const double th = std::atan2(c0[i] + u[t] * c1[i], rho);
            const bool in_band = row.upper ? (th > lat.th_split) : (th <= lat.th_split);
            if (in_band) {
                task.push_back(static_cast<int64_t>(i));
                root.push_back(u[t]);
            }
        }
    }
}

// `_panels(task, bp, scale, sigma)`: (owner, x0, x1), stable by owner
void panels(std::vector<int64_t> task, std::vector<double> bp, std::vector<double> scale,
            std::vector<int64_t> &own_o, std::vector<double> &x0_o, std::vector<double> &x1_o) {
    const size_t n = task.size();
    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; i++) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) {
        if (task[x] != task[y]) return task[x] < task[y];
        return bp[x] < bp[y];
    });
    std::vector<int64_t> t2;
    std::vector<double> b2, s2;
    for (size_t r = 0; r < n; r++) {
        const size_t i = order[r];
        const bool first = r == 0 || task[i] != task[order[r - 1]] || bp[i] != bp[order[r - 1]];
        if (first) {
            t2.push_back(task[i]);
            b2.push_back(bp[i]);
            s2.push_back(scale[i]);
        } else {
            s2.back() = std::min(s2.back(), scale[i]);  // `np.minimum.reduceat`
        }
    }
    std::vector<double> a, b, da, db, L;
    std::vector<int64_t> t;
    for (size_t r = 0; r + 1 < t2.size(); r++) {
        if (t2[r + 1] != t2[r]) continue;
        const double len = b2[r + 1] - b2[r];
        if (!(len > 0.0)) continue;
        a.push_back(b2[r]);
        b.push_back(b2[r + 1]);
        da.push_back(s2[r]);
        db.push_back(s2[r + 1]);
        t.push_back(t2[r]);
        L.push_back(len);
    }
    std::vector<double> anchor, direc, length, delta;
    std::vector<int64_t> owner;
    const size_t m = L.size();
    for (size_t i = 0; i < m; i++)
        if (da[i] >= L[i] && db[i] >= L[i]) {
            anchor.push_back(a[i]);
            direc.push_back(1.0);
            length.push_back(L[i]);
            delta.push_back(INFINITY);
            owner.push_back(t[i]);
        }
    for (size_t i = 0; i < m; i++)
        if (!(da[i] >= L[i] && db[i] >= L[i])) {
            anchor.push_back(a[i]);
            direc.push_back(1.0);
            length.push_back(0.5 * L[i]);
            delta.push_back(da[i]);
            owner.push_back(t[i]);
        }
    for (size_t i = 0; i < m; i++)
        if (!(da[i] >= L[i] && db[i] >= L[i])) {
            anchor.push_back(b[i]);
            direc.push_back(-1.0);
            length.push_back(0.5 * L[i]);
            delta.push_back(db[i]);
            owner.push_back(t[i]);
        }
    const double inv_log = std::log(1.0 / GRADED_SIGMA);  // math.log(1.0 / sigma)
    std::vector<int64_t> own;
    std::vector<double> x0, x1;
    for (size_t i = 0; i < anchor.size(); i++) {
        const int64_t K =
            delta[i] >= length[i] ? 0 : static_cast<int64_t>(std::ceil(std::log(length[i] / delta[i]) / inv_log));
        for (int64_t k = 0; k <= K; k++) {
            const double far = length[i] * std::pow(GRADED_SIGMA, static_cast<double>(k));
            const double near = k == K ? 0.0 : far * GRADED_SIGMA;
            const double lo = direc[i] > 0.0 ? near : -far;
            const double hi = direc[i] > 0.0 ? far : -near;
            own.push_back(owner[i]);
            x0.push_back(anchor[i] + lo);
            x1.push_back(anchor[i] + hi);
        }
    }
    std::vector<size_t> srt(own.size());
    for (size_t i = 0; i < srt.size(); i++) srt[i] = i;
    std::stable_sort(srt.begin(), srt.end(), [&](size_t x, size_t y) { return own[x] < own[y]; });
    own_o.clear();
    x0_o.clear();
    x1_o.clear();
    for (size_t i : srt) {
        own_o.push_back(own[i]);
        x0_o.push_back(x0[i]);
        x1_o.push_back(x1[i]);
    }
}

Lattice lattice_of(const somm_proj::GridView &G, size_t n_reg) {
    // `lattice_of(Grid)` above, read off the view: the same numbers
    Lattice L;
    L.th_split = 30.0 * (M_PI / 180.0);  // math.radians(_SOMM_TH_SPLIT_DEG)
    const double rb = G.r_break, rn = G.r_near, r1 = G.r1_max;
    const double bounds[3][2] = {{0.0, rb}, {rb, rn}, {rn, r1}};
    for (size_t idx = 0; idx < n_reg; idx++)
        L.rows.push_back({G.rr0[idx], G.rdr[idx], static_cast<int64_t>(G.nR[idx]), bounds[idx / 2][0],
                          bounds[idx / 2][1], idx % 2 == 1});
    for (double r : {rb, rn})
        if (0.0 < r && r < r1) L.breaks.push_back(r);
    return L;
}

void inner_panels(const Lattice &lat, double gz, const std::vector<V3> &obs, const std::vector<V3> &A_o,
                  const std::vector<V3> &D_o, const std::vector<double> &Lj_o, std::vector<int64_t> &ptr,
                  std::vector<double> &p0, std::vector<double> &p1) {
    const size_t n_o = obs.size();
    std::vector<V3> mobs(n_o);
    std::vector<double> traw(n_o);
    for (size_t i = 0; i < n_o; i++) {
        mobs[i] = mirror(obs[i], gz);
        (void)seg_dist(mobs[i], A_o[i], D_o[i], traw[i]);
    }
    std::vector<int64_t> kx;
    std::vector<double> ux;
    crossings(obs, A_o, D_o, gz, lat, kx, ux);
    std::vector<int64_t> tid;
    std::vector<double> tv;
    for (size_t i = 0; i < n_o; i++) {
        tid.push_back(static_cast<int64_t>(i));
        tv.push_back(0.0);
    }
    for (size_t i = 0; i < n_o; i++) {
        tid.push_back(static_cast<int64_t>(i));
        tv.push_back(1.0);
    }
    for (size_t i = 0; i < n_o; i++)
        if (traw[i] > 0.0 && traw[i] < 1.0) {
            tid.push_back(static_cast<int64_t>(i));
            tv.push_back(traw[i]);
        }
    for (size_t t = 0; t < kx.size(); t++) {
        tid.push_back(kx[t]);
        tv.push_back(ux[t]);
    }
    std::vector<double> scale(tid.size());
    for (size_t t = 0; t < tid.size(); t++) {
        const size_t i = static_cast<size_t>(tid[t]);
        const V3 spt{A_o[i].x + tv[t] * D_o[i].x, A_o[i].y + tv[t] * D_o[i].y, A_o[i].z + tv[t] * D_o[i].z};
        const double r1 = vnorm3(mobs[i].x - spt.x, mobs[i].y - spt.y, mobs[i].z - spt.z);
        scale[t] = npmax(r1 / Lj_o[i], GRADED_SCALE_FLOOR);
    }
    std::vector<int64_t> p_own;
    panels(tid, tv, scale, p_own, p0, p1);
    // `ptr = np.searchsorted(p_own, np.arange(n_o + 1))`
    ptr.assign(n_o + 1, 0);
    for (size_t m = 0; m <= n_o; m++)
        ptr[m] = static_cast<int64_t>(std::lower_bound(p_own.begin(), p_own.end(), static_cast<int64_t>(m)) -
                                      p_own.begin());
}

std::vector<std::set<int64_t>> touch_lists(const double *sl, const double *sr, int64_t n, const double *lengths) {
    double lmax = 0.0;
    for (int64_t s = 0; s < n; s++) lmax = std::max(lmax, lengths[s]);
    const double tol = 1e-9 * std::max(lmax, 1e-300);
    std::vector<std::set<int64_t>> touch(static_cast<size_t>(n));
    for (int64_t s = 0; s < n; s++) touch[s].insert(s);
    {
        std::vector<std::pair<double, int64_t>> ends;  // by x, sweep
        for (int64_t s = 0; s < n; s++) {
            ends.push_back({sl[3 * s], 2 * s});
            ends.push_back({sr[3 * s], 2 * s + 1});
        }
        std::sort(ends.begin(), ends.end());
        const auto pt = [&](int64_t e) {
            const double *src = (e % 2 == 0) ? sl : sr;
            const int64_t s = e / 2;
            return V3{src[3 * s], src[3 * s + 1], src[3 * s + 2]};
        };
        for (size_t a = 0; a < ends.size(); a++)
            for (size_t b = a + 1; b < ends.size() && ends[b].first - ends[a].first <= tol; b++) {
                const V3 p = pt(ends[a].second), q2 = pt(ends[b].second);
                const double dx = p.x - q2.x, dy = p.y - q2.y, dz = p.z - q2.z;
                if (std::sqrt((dx * dx + dy * dy) + dz * dz) <= tol) {
                    const int64_t sa = ends[a].second / 2, sb = ends[b].second / 2;
                    if (sa != sb) {
                        touch[sa].insert(sb);
                        touch[sb].insert(sa);
                    }
                }
            }
    }
    return touch;
}

void point_pairs(const double *obs, int64_t n_obs, const int64_t *obs_seg, const double *sl, const double *sr,
                 int64_t n_src, double gz, int64_t base, std::vector<int64_t> &I, std::vector<int64_t> &J,
                 std::vector<int64_t> &Q) {
    I.clear();
    J.clear();
    Q.clear();
    if (n_obs == 0 || n_src == 0) return;
    // Each source's mirror, its direction and length, as `raised_pairs_on`
    // lays them for the scan.
    const size_t ns = static_cast<size_t>(n_src);
    std::vector<double> mir_l(3 * ns), d(3 * ns), dd(ns), lengths(ns);
    for (size_t s = 0; s < ns; s++) {
        double mr[3];
        for (int c = 0; c < 3; c++) {
            mir_l[3 * s + c] = sl[3 * s + c];
            mr[c] = sr[3 * s + c];
        }
        mir_l[3 * s + 2] = 2.0 * gz - sl[3 * s + 2];
        mr[2] = 2.0 * gz - sr[3 * s + 2];
        for (int c = 0; c < 3; c++) d[3 * s + c] = mr[c] - mir_l[3 * s + c];
        dd[s] = edot3(&d[3 * s], &d[3 * s]);
        lengths[s] = vnorm3(sr[3 * s] - sl[3 * s], sr[3 * s + 1] - sl[3 * s + 1], sr[3 * s + 2] - sl[3 * s + 2]);
    }
    // The scalar rule's short-circuit: an observer at height h_o and a mirror
    // point at depth h_s are at least h_o + h_s >= 2 h_min apart, so no pair
    // asks for more than ceil(LIST_C lmax / (2 h_min)). A deck whose bound is
    // the base lists nothing and fills exactly as it did.
    {
        double h_min = INFINITY, lmax = -INFINITY;
        for (size_t s = 0; s < ns; s++) {
            h_min = std::min(h_min, std::min(sl[3 * s + 2], sr[3 * s + 2]) - gz);
            lmax = std::max(lmax, lengths[s]);
        }
        for (int64_t o = 0; o < n_obs; o++) h_min = std::min(h_min, obs[3 * o + 2] - gz);
        if (h_min > 0.0 && static_cast<int64_t>(std::ceil(LIST_C * (lmax / (2.0 * h_min)))) <= base) return;
    }
    std::vector<std::vector<somm_core::QpHit>> hits;
    std::vector<unsigned char> unsure;
    somm_core::remainder_qp_pairs_scan(obs, static_cast<std::ptrdiff_t>(n_obs), 1, mir_l.data(), d.data(), dd.data(),
                                       lengths.data(), static_cast<std::ptrdiff_t>(n_src), base, QP_CAP, LIST_C,
                                       EDGE_TOL, hits, unsure, true);
    bool any = false;
    for (size_t j = 0; j < ns && !any; j++) any = !hits[j].empty();
    if (!any) return;
    // The one-ring, rows then columns (bs2's `_remainder_qp_pairs`
    // dilation, read at points): a listed (o, j, q) raises the observers on
    // every segment touching o's own (`obs_seg`; an observer on no segment,
    // -1, only itself), then each of those against every segment touching
    // j, each pair at the largest q that reaches it. Grouped by observer,
    // each group ordered by source: the list is sorted by I then J.
    const std::vector<std::set<int64_t>> touch = touch_lists(sl, sr, n_src, lengths.data());
    // The dilation, factored (momwire#2323 follow-up): a hit (o, j, q) on an
    // observer of segment s0 reaches every observer of every segment t
    // touching s0, and touching is symmetric, so all the observers of one
    // segment t take the same row -- the max over s in touch[t] of the hits
    // on s's observers, each spread over the sources touching its j. Formed
    // once per segment instead of once per hit and observer (the hub of N
    // radials made that N^4 map inserts: 0.7 s at 64). Every entry is the
    // same integer max over the same (hit, target) set, so I, J, Q are
    // unchanged.
    const auto valid = [&](int64_t s) { return s >= 0 && s < n_src; };
    std::vector<std::vector<std::pair<int64_t, int64_t>>> seg_hits(ns);
    std::vector<std::vector<std::pair<int64_t, int64_t>>> lone_hits;  // an observer on no segment: itself only
    for (size_t j = 0; j < ns; j++)
        for (const auto &h : hits[j]) {
            const int64_t s0 = obs_seg != nullptr ? obs_seg[h.row] : -1;
            if (valid(s0)) {
                seg_hits[static_cast<size_t>(s0)].push_back({static_cast<int64_t>(j), h.q});
            } else {
                if (lone_hits.empty()) lone_hits.resize(static_cast<size_t>(n_obs));
                lone_hits[static_cast<size_t>(h.row)].push_back({static_cast<int64_t>(j), h.q});
            }
        }
    // One row: the hits of `from` (each segment's list), spread over the
    // sources touching each hit's j, max per source, ascending.
    std::vector<int64_t> v1(ns, 0), v2(ns, 0);
    std::vector<char> on1(ns, 0), on2(ns, 0);
    std::vector<int64_t> l1, l2;
    const auto row_of = [&](const std::vector<const std::vector<std::pair<int64_t, int64_t>> *> &from,
                            std::vector<std::pair<int64_t, int64_t>> &out) {
        out.clear();
        for (const auto *hs : from)
            for (const auto &jq : *hs) {
                const size_t j = static_cast<size_t>(jq.first);
                if (!on1[j]) {
                    on1[j] = 1;
                    v1[j] = 0;
                    l1.push_back(jq.first);
                }
                v1[j] = std::max(v1[j], jq.second);
            }
        for (int64_t j : l1) {
            for (int64_t jj : touch[static_cast<size_t>(j)]) {
                const size_t u = static_cast<size_t>(jj);
                if (!on2[u]) {
                    on2[u] = 1;
                    v2[u] = 0;
                    l2.push_back(jj);
                }
                v2[u] = std::max(v2[u], v1[static_cast<size_t>(j)]);
            }
            on1[static_cast<size_t>(j)] = 0;
        }
        l1.clear();
        std::sort(l2.begin(), l2.end());
        for (int64_t jj : l2) {
            out.push_back({jj, v2[static_cast<size_t>(jj)]});
            on2[static_cast<size_t>(jj)] = 0;
        }
        l2.clear();
    };
    // each observed segment's row, formed on first use
    std::vector<std::vector<std::pair<int64_t, int64_t>>> seg_row(ns);
    std::vector<char> seg_done(ns, 0);
    std::vector<const std::vector<std::pair<int64_t, int64_t>> *> from;
    std::vector<std::pair<int64_t, int64_t>> lone_row;
    for (int64_t o = 0; o < n_obs; o++) {
        const int64_t s = obs_seg != nullptr ? obs_seg[o] : -1;
        const std::vector<std::pair<int64_t, int64_t>> *r = nullptr;
        if (valid(s)) {
            const size_t t = static_cast<size_t>(s);
            if (!seg_done[t]) {
                seg_done[t] = 1;
                from.clear();
                for (int64_t u : touch[t])
                    if (!seg_hits[static_cast<size_t>(u)].empty()) from.push_back(&seg_hits[static_cast<size_t>(u)]);
                row_of(from, seg_row[t]);
            }
            r = &seg_row[t];
        } else {
            if (lone_hits.empty() || lone_hits[static_cast<size_t>(o)].empty()) continue;
            from.assign(1, &lone_hits[static_cast<size_t>(o)]);
            row_of(from, lone_row);
            r = &lone_row;
        }
        for (const auto &kv : *r) {
            I.push_back(o);
            J.push_back(kv.first);
            Q.push_back(kv.second);
        }
    }
}

void point_moments(const somm_proj::GridView &G, size_t n_reg, double gz, double k, const double *obs,
                   const double *t_obs, const double *sl, const double *sr, const double *t_src,
                   const std::vector<int64_t> &I, const std::vector<int64_t> &J, const std::vector<int64_t> &Q, int d1,
                   std::complex<double> *out, somm_proj::NodeMarks *census, uintptr_t cancel_flag) {
    const size_t n = I.size();
    if (n == 0) return;
    const auto at = [](const double *a, int64_t s) {
        return V3{a[3 * s], a[3 * s + 1], a[3 * s + 2]};
    };
    // One run per rule: the graded pairs (Q >= MIN_Q) on their panels, then
    // each keyed order on one panel [0, 1] with its own Gauss rule -- the
    // keyed rule `field_windows` lays over a segment, through the graded
    // kernel. Every pair's sum is its own, so the runs' order and the
    // kernel's threading never reach the bits.
    std::vector<int64_t> keys;
    for (size_t t = 0; t < n; t++) keys.push_back(Q[t] >= MIN_Q ? 0 : Q[t]);
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    const Lattice lat = lattice_of(G, n_reg);
    for (int64_t key : keys) {
        std::vector<size_t> rows;
        for (size_t t = 0; t < n; t++)
            if ((Q[t] >= MIN_Q ? 0 : Q[t]) == key) rows.push_back(t);
        const size_t m = rows.size();
        std::vector<V3> ob(m), A(m), D(m);
        std::vector<double> Lj(m);
        std::vector<double> obf(3 * m), tobf(3 * m), af(3 * m), df(3 * m), tsf(3 * m);
        for (size_t r = 0; r < m; r++) {
            const size_t t = rows[r];
            ob[r] = at(obs, I[t]);
            A[r] = at(sl, J[t]);
            const V3 b = at(sr, J[t]);
            D[r] = V3{b.x - A[r].x, b.y - A[r].y, b.z - A[r].z};
            Lj[r] = vnorm3(D[r].x, D[r].y, D[r].z);
            const V3 to = at(t_obs, I[t]), ts = at(t_src, J[t]);
            const V3 *src[5] = {&ob[r], &to, &A[r], &D[r], &ts};
            double *dst[5] = {obf.data(), tobf.data(), af.data(), df.data(), tsf.data()};
            for (int q = 0; q < 5; q++) {
                dst[q][3 * r] = src[q]->x;
                dst[q][3 * r + 1] = src[q]->y;
                dst[q][3 * r + 2] = src[q]->z;
            }
        }
        std::vector<int64_t> ptr;
        std::vector<double> p0, p1, xg, wg;
        if (key == 0) {
            inner_panels(lat, gz, ob, A, D, Lj, ptr, p0, p1);
            if (!razor::leggauss(GRADED_N_PANEL, xg, wg)) throw std::runtime_error("graded rule");
        } else {
            ptr.resize(m + 1);
            for (size_t r = 0; r <= m; r++) ptr[r] = static_cast<int64_t>(r);
            p0.assign(m, 0.0);
            p1.assign(m, 1.0);
            if (!razor::leggauss(key, xg, wg)) throw std::runtime_error("a keyed order past the frozen rules");
        }
        if (census != nullptr) {
            somm_core::graded_inner_nodes(G, gz, obf.data(), af.data(), df.data(), ptr.data(),
                                          static_cast<std::ptrdiff_t>(m), p0.data(), p1.data(), xg.data(),
                                          static_cast<std::ptrdiff_t>(xg.size()), *census);
            continue;
        }
        std::vector<std::complex<double>> v(m * static_cast<size_t>(d1));
        somm_core::remainder_graded_inner(G, gz, k, obf.data(), tobf.data(), af.data(), df.data(), tsf.data(),
                                          Lj.data(), ptr.data(), static_cast<std::ptrdiff_t>(m), p0.data(), p1.data(),
                                          xg.data(), wg.data(), static_cast<std::ptrdiff_t>(xg.size()), d1, v.data(),
                                          cancel_flag);
        for (size_t r = 0; r < m; r++)
            for (int P = 0; P < d1; P++) out[rows[r] * static_cast<size_t>(d1) + static_cast<size_t>(P)] = v[r * d1 + P];
    }
}

void dilate_pairs(const int64_t *ptr, const int64_t *idx, int64_t n, const int64_t *I, const int64_t *J,
                  const int64_t *Q, size_t m, const int64_t *rows, size_t n_rows, std::vector<int64_t> &oI,
                  std::vector<int64_t> &oJ, std::vector<int64_t> &oQ) {
    oI.clear();
    oJ.clear();
    oQ.clear();
    if (m == 0 || n <= 0) return;
    // The dilation, factored as `point_pairs`' (momwire#2335): the old form
    // spread every listed pair over |touch(I)| rows, reduced, then over
    // |touch(J)| columns, a map insert each -- at a hub of N radials, N^3
    // entries per side (37.6M at 256 for 861k distinct pairs). Touching is
    // symmetric, so output row a is the hits on the rows touching a, each
    // spread over the segments touching its source, max per column: formed
    // once per row with dense scratch rows. Every entry is the same integer
    // max over the same (pair, target) set, so (I, J, Q) are unchanged.
    const size_t un = static_cast<size_t>(n);
    // the listed pairs grouped by row (a counting sort; order within a row
    // is irrelevant to a max)
    std::vector<int64_t> hp(un + 1, 0), hj(m), hq(m);
    for (size_t t = 0; t < m; t++) hp[static_cast<size_t>(I[t]) + 1]++;
    for (size_t s = 0; s < un; s++) hp[s + 1] += hp[s];
    {
        std::vector<int64_t> at(hp.begin(), hp.end() - 1);
        for (size_t t = 0; t < m; t++) {
            const size_t w = static_cast<size_t>(at[static_cast<size_t>(I[t])]++);
            hj[w] = J[t];
            hq[w] = Q[t];
        }
    }
    std::vector<int64_t> v1(un, 0), v2(un, 0), l1, l2;
    std::vector<char> on1(un, 0), on2(un, 0);
    const auto row = [&](int64_t a) {
        // the columns this row's touching rows hit, each at its largest Q
        for (int64_t k = ptr[a]; k < ptr[a + 1]; k++) {
            const size_t i = static_cast<size_t>(idx[k]);
            for (int64_t h = hp[i]; h < hp[i + 1]; h++) {
                const size_t j = static_cast<size_t>(hj[static_cast<size_t>(h)]);
                if (!on1[j]) {
                    on1[j] = 1;
                    v1[j] = 0;
                    l1.push_back(static_cast<int64_t>(j));
                }
                v1[j] = std::max(v1[j], hq[static_cast<size_t>(h)]);
            }
        }
        // ...spread over the segments touching each column
        for (int64_t j : l1) {
            const size_t uj = static_cast<size_t>(j);
            for (int64_t k = ptr[j]; k < ptr[j + 1]; k++) {
                const size_t b = static_cast<size_t>(idx[k]);
                if (!on2[b]) {
                    on2[b] = 1;
                    v2[b] = 0;
                    l2.push_back(static_cast<int64_t>(b));
                }
                v2[b] = std::max(v2[b], v1[uj]);
            }
            on1[uj] = 0;
        }
        l1.clear();
        std::sort(l2.begin(), l2.end());
        for (int64_t b : l2) {
            oI.push_back(a);
            oJ.push_back(b);
            oQ.push_back(v2[static_cast<size_t>(b)]);
            on2[static_cast<size_t>(b)] = 0;
        }
        l2.clear();
    };
    if (rows == nullptr)
        for (int64_t a = 0; a < n; a++) row(a);
    else
        for (size_t r = 0; r < n_rows; r++) row(rows[r]);
}

}  // namespace graded
}  // namespace mw
