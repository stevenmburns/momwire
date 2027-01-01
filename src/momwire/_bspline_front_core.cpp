// momwire#1517 step 1: see `_bspline_front_core.h`. Each step is
// numpy's operation as `bspline.py` spells it, one IEEE operation at a time.
#include "_bspline_front_core.h"
#include "_py_text.h"
#include "_nec5_seam_core.h"
#include "_crossing_refusal_text.h"
#include "_crossing_node_floor.h"
#include "_soil_ends_inline.h"
#include "_wire_names.h"

#if defined(_MSC_VER)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>

namespace mw {
namespace bspline {

namespace {

// `np.linspace(start, stop, num)` for scalars, num >= 2 (numpy 2.5's form):
// `arange(num) * step + start`, the step-zero branch `(i / div) * delta`,
// and the last entry `stop` exactly.
std::vector<double> linspace(double start, double stop, int64_t num) {
    std::vector<double> y(static_cast<size_t>(num));
    const double div = static_cast<double>(num - 1);
    const double delta = stop - start;
    const double step = delta / div;
    for (int64_t i = 0; i < num; i++) {
        const double fi = static_cast<double>(i);
        y[static_cast<size_t>(i)] = (step == 0.0 ? (fi / div) * delta : fi * step) + start;
    }
    if (num > 1) y[static_cast<size_t>(num - 1)] = stop;
    return y;
}

// `np.round(x, 9)` (rint(x * 1e9) / 1e9), +0.0 so -0.0 keys as 0.0 does
// in Python's tuple comparison.
double round9(double x) { return std::nearbyint(x * 1e9) / 1e9 + 0.0; }

// `_same` for floats (NaN equals NaN) and for RLC entries.
bool same_value(double a, double b) { return (std::isnan(a) && std::isnan(b)) || a == b; }
bool same_rlc(const WireArgs::RLC &a, const WireArgs::RLC &b) {
    if (a.kind == 0 || b.kind == 0) return a.kind == b.kind;
    return a.kind == b.kind && a.r == b.r && a.l == b.l && a.c == b.c && a.skin == b.skin;
}

}  // namespace

WireDedup drop_duplicated_wires(WireArgs &args) {
    WireDedup dd;
    const size_t n = args.polylines.size();
    // `find_duplicated_wires`
    double scale = 1.0;
    bool any = false;
    for (const auto &pl : args.polylines)
        for (double v : pl) {
            scale = std::max(scale, std::fabs(v));
            any = true;
        }
    if (!any) return dd;
    const double tol = 1e-12 * scale;
    struct Dup {
        size_t copy, first;
        bool rev;
    };
    std::vector<Dup> dups;
    std::map<std::vector<double>, size_t> seen;
    for (size_t w = 0; w < n; w++) {
        const std::vector<double> &pl = args.polylines[w];
        const size_t m = pl.size() / 3;
        std::vector<double> fwd, rev;
        for (size_t i = 0; i < m; i++)
            for (int c = 0; c < 3; c++) fwd.push_back(round9(pl[3 * i + c]));
        for (size_t i = m; i-- > 0;)
            for (int c = 0; c < 3; c++) rev.push_back(round9(pl[3 * i + c]));
        const std::vector<double> &key = std::min(fwd, rev);
        auto it = seen.find(key);
        if (it == seen.end()) {
            seen.emplace(key, w);
            continue;
        }
        const size_t first = it->second;
        const std::vector<double> &tw = args.polylines[first];
        if (tw.size() != pl.size()) continue;
        double d_fwd = 0.0, d_rev = 0.0;
        for (size_t i = 0; i < m; i++)
            for (int c = 0; c < 3; c++) {
                d_fwd = std::max(d_fwd, std::fabs(tw[3 * i + c] - pl[3 * i + c]));
                d_rev = std::max(d_rev, std::fabs(tw[3 * i + c] - pl[3 * (m - 1 - i) + c]));
            }
        if (d_fwd <= tol)
            dups.push_back({w, first, false});
        else if (d_rev <= tol)
            dups.push_back({w, first, true});
    }
    if (dups.empty()) return dd;
    if (!args.junctions_given)
        throw FrontNotPorted("dedup over inferred junctions");

    // `_merge_connected_alike` over the declared junctions
    std::map<std::pair<int64_t, bool>, int64_t> node;
    for (size_t j = 0; j < args.junctions.size(); j++)
        for (const auto &m : args.junctions[j]) node[m] = static_cast<int64_t>(j);
    const auto at = [&](int64_t w, bool start) {
        auto it = node.find({w, start});
        return it == node.end() ? int64_t(-1) : it->second;
    };
    const auto joined = [&](size_t w, bool rev) {
        const int64_t s = static_cast<int64_t>(w);
        return std::make_pair(at(s, !rev), at(s, rev));  // ("start", "end") read in the first's direction
    };
    std::vector<size_t> class_order;
    std::map<size_t, std::vector<std::pair<size_t, bool>>> classes;
    for (const Dup &d : dups) {
        auto it = classes.find(d.first);
        if (it == classes.end()) {
            class_order.push_back(d.first);
            it = classes.emplace(d.first, std::vector<std::pair<size_t, bool>>{{d.first, false}}).first;
        }
        it->second.emplace_back(d.copy, d.rev);
    }
    std::map<size_t, std::pair<size_t, bool>> removed;
    std::vector<size_t> removed_order;
    for (size_t first : class_order) {
        struct Rep {
            size_t w;
            bool rev;
            std::pair<int64_t, int64_t> key;
        };
        std::vector<Rep> reps;
        for (const auto &member : classes[first]) {
            const auto key = joined(member.first, member.second);
            const Rep *match = nullptr;
            for (const Rep &r : reps)
                if (r.key == key) {
                    match = &r;
                    break;
                }
            if (match == nullptr) {
                reps.push_back({member.first, member.second, key});
            } else {
                removed[member.first] = {match->w, member.second != match->rev};
                removed_order.push_back(member.first);
            }
        }
    }
    if (removed.empty()) return dd;
    const auto refuse = [](size_t r, size_t twin, const std::string &why) {
        throw FrontDuplicateWire("BSplineSolver: wires " + std::to_string(twin) + " and " +
                                     std::to_string(r) + " are the same wire listed twice, and " + why +
                                     ", so they cannot be merged into one conductor. Delete wire " +
                                     std::to_string(r) + ", or make the two copies identical - momwire#1042",
                                 r, twin, why);
    };
    // in `removed`'s insertion order, as Python's dict iterates
    for (size_t r : removed_order) {
        const size_t twin = removed[r].first;
        const bool rev = removed[r].second;
        std::vector<int64_t> a = args.n_per_edge[twin], b = args.n_per_edge[r];
        if (rev) std::reverse(b.begin(), b.end());
        if (a != b) refuse(r, twin, "their segment counts differ");
        if (args.radius_per_wire && !same_value(args.radius[r], args.radius[twin]))
            refuse(r, twin, "their wire_radius entries differ");
        if (args.has_conductivity && !same_value(args.conductivity[r], args.conductivity[twin]))
            refuse(r, twin, "their wire_conductivity entries differ");
        if (args.has_rlc && !same_rlc(args.rlc[r], args.rlc[twin]))
            refuse(r, twin, "their distributed_rlc entries differ");
        for (const auto &f : args.feeds)
            if (f.wire == static_cast<int64_t>(r) || f.wire == static_cast<int64_t>(twin))
                refuse(r, twin, "feeds places a site on wire " + std::to_string(f.wire));
        for (const auto &g : args.node_gaps)
            if (g.wire == static_cast<int64_t>(r) || g.wire == static_cast<int64_t>(twin))
                refuse(r, twin, "node_gaps places a site on wire " + std::to_string(g.wire));
    }
    // the declared junctions without the dropped members (no
    // junction-indexed ports here, so nothing is refused for it)
    std::vector<std::vector<std::pair<int64_t, bool>>> junctions;
    for (const auto &g : args.junctions) {
        std::vector<std::pair<int64_t, bool>> kept;
        for (const auto &m : g)
            if (!removed.count(static_cast<size_t>(m.first))) kept.push_back(m);
        if (!kept.empty()) junctions.push_back(kept);
    }
    dd.active = true;
    dd.n_input = static_cast<int64_t>(n);
    std::vector<int64_t> new_index(n, -1);
    for (size_t w = 0; w < n; w++)
        if (!removed.count(w)) {
            new_index[w] = static_cast<int64_t>(dd.kept.size());
            dd.kept.push_back(static_cast<int64_t>(w));
        }
    for (const auto &kv : removed)  // sorted by copy
        dd.removed.push_back({static_cast<int64_t>(kv.first), static_cast<int64_t>(kv.second.first),
                              kv.second.second});
    WireArgs out = args;
    out.polylines.clear();
    out.n_per_edge.clear();
    if (out.radius_per_wire) out.radius.clear();
    out.conductivity.clear();
    out.rlc.clear();
    out.labels.clear();
    for (int64_t w : dd.kept) {
        out.polylines.push_back(args.polylines[static_cast<size_t>(w)]);
        if (!args.labels.empty()) out.labels.push_back(args.labels[static_cast<size_t>(w)]);
        out.n_per_edge.push_back(args.n_per_edge[static_cast<size_t>(w)]);
        if (args.radius_per_wire) out.radius.push_back(args.radius[static_cast<size_t>(w)]);
        if (args.has_conductivity) out.conductivity.push_back(args.conductivity[static_cast<size_t>(w)]);
        if (args.has_rlc) out.rlc.push_back(args.rlc[static_cast<size_t>(w)]);
    }
    for (auto &f : out.feeds) f.wire = new_index[static_cast<size_t>(f.wire)];
    for (auto &g : out.node_gaps) g.wire = new_index[static_cast<size_t>(g.wire)];
    out.junctions.clear();
    for (const auto &g : junctions) {
        std::vector<std::pair<int64_t, bool>> mm;
        for (const auto &m : g) mm.push_back({new_index[static_cast<size_t>(m.first)], m.second});
        out.junctions.push_back(mm);
    }
    args = std::move(out);
    return dd;
}

namespace {

// `_halved_wire_geometry(pl, npe_list, halve, w_idx)` (`feed_break`,
// momwire#2407): one wire with the caller's segments `halve` each solved as
// two halves. Every edge is cut into uniform sub-edges (runs) at the halved
// segments' ends and centres; each run is laid out as `_build_geometry` lays
// out an edge, from its own end points, and the halves' shared knot is
// recorded in `inserted_knots`. numpy's operations one at a time, as above.
WireGeometry halved_wire_geometry(const std::vector<double> &pl, const std::vector<int64_t> &npe,
                                  const std::vector<int64_t> &halve, size_t w) {
    WireGeometry wg;
    wg.edge_offsets.push_back(0);
    const size_t n_pts = pl.size() / 3;
    int64_t seg0 = 0;  // the caller's segment index at the edge's start
    for (size_t e = 0; e + 1 < n_pts; e++) {
        const double *p0 = &pl[3 * e], *p1 = &pl[3 * e + 3];
        const double v[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
        const double edge_len = std::sqrt((v[0] * v[0] + v[1] * v[1]) + v[2] * v[2]);
        if (edge_len < 1e-15)
            throw std::invalid_argument("wire " + std::to_string(w) + " edge " + std::to_string(e) +
                                        " has zero length");
        const double tan[3] = {v[0] / edge_len, v[1] / edge_len, v[2] / edge_len};
        const int64_t n_e = npe[e];
        const double ne = static_cast<double>(n_e);
        // the runs, as (start fraction, end fraction, segment count)
        struct Run {
            double t0, t1;
            int64_t n;
        };
        std::vector<Run> runs;
        int64_t start = 0;
        for (int64_t k : halve) {
            if (k < seg0 || k >= seg0 + n_e) continue;
            const int64_t j = k - seg0;
            if (j > start) runs.push_back({static_cast<double>(start) / ne, static_cast<double>(j) / ne, j - start});
            const double mid = (static_cast<double>(j) + 0.5) / ne;
            runs.push_back({static_cast<double>(j) / ne, mid, 1});
            runs.push_back({mid, static_cast<double>(j + 1) / ne, 1});
            start = j + 1;
        }
        if (start < n_e) runs.push_back({static_cast<double>(start) / ne, 1.0, n_e - start});
        for (size_t r = 0; r < runs.size(); r++) {
            const double t0 = runs[r].t0, t1 = runs[r].t1;
            const int64_t n_r = runs[r].n;
            double q0[3], q1[3];
            for (int c = 0; c < 3; c++) {
                q0[c] = (1.0 - t0) * p0[c] + t0 * p1[c];
                q1[c] = (1.0 - t1) * p0[c] + t1 * p1[c];
            }
            const double dq[3] = {q1[0] - q0[0], q1[1] - q0[1], q1[2] - q0[2]};
            const double sub_len = std::sqrt((dq[0] * dq[0] + dq[1] * dq[1]) + dq[2] * dq[2]);
            const std::vector<double> t = linspace(0.0, 1.0, n_r + 1);
            std::vector<double> pts(static_cast<size_t>(3 * (n_r + 1)));
            for (int64_t i = 0; i <= n_r; i++)
                for (int c = 0; c < 3; c++) {
                    const double ti = t[static_cast<size_t>(i)];
                    pts[static_cast<size_t>(3 * i + c)] = (1.0 - ti) * q0[c] + ti * q1[c];
                }
            for (int64_t i = 0; i < n_r; i++)
                for (int c = 0; c < 3; c++) {
                    wg.seg_l.push_back(pts[static_cast<size_t>(3 * i + c)]);
                    wg.seg_r.push_back(pts[static_cast<size_t>(3 * (i + 1) + c)]);
                    wg.tangents.push_back(tan[c]);
                }
            const double h_r = sub_len / static_cast<double>(n_r);
            for (int64_t i = 0; i < n_r; i++) wg.h_per_seg.push_back(h_r);
            wg.edge_arc_edges.push_back(linspace(0.0, sub_len, n_r + 1));
            wg.edge_offsets.push_back(wg.edge_offsets.back() + n_r);
            // a first half: the run after it starts at its end, a centre
            if (n_r == 1 && r + 1 < runs.size() && runs[r + 1].t0 == t1 &&
                std::fabs(std::fmod(t1 * ne, 1.0) - 0.5) < 1e-9)
                wg.inserted_knots.push_back(wg.edge_offsets.back());
        }
        seg0 += n_e;
    }
    return wg;
}

}  // namespace

Geometry build_geometry(const std::vector<std::vector<double>> &polylines,
                        const std::vector<std::vector<int64_t>> &n_per_edge, const WireSites *refine) {
    Geometry g;
    g.seg_offsets.push_back(0);
    for (size_t w = 0; w < polylines.size(); w++) {
        const std::vector<double> &pl = polylines[w];
        const size_t n_pts = pl.size() / 3;
        WireGeometry wg;
        const auto halved = refine != nullptr ? refine->find(static_cast<int64_t>(w)) : WireSites::const_iterator();
        const bool halve = refine != nullptr && halved != refine->end();
        if (halve) wg = halved_wire_geometry(pl, n_per_edge[w], halved->second, w);
        else wg.edge_offsets.push_back(0);
        for (size_t e = 0; !halve && e + 1 < n_pts; e++) {
            const double *p0 = &pl[3 * e], *p1 = &pl[3 * e + 3];
            const double v[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
            // `float(norm3(edge_vec))`: math.sqrt((x*x + y*y) + z*z)
            const double edge_len = std::sqrt((v[0] * v[0] + v[1] * v[1]) + v[2] * v[2]);
            if (edge_len < 1e-15)
                throw std::invalid_argument("wire " + std::to_string(w) + " edge " +
                                            std::to_string(e) + " has zero length");
            const double tan[3] = {v[0] / edge_len, v[1] / edge_len, v[2] / edge_len};
            const int64_t n_e = n_per_edge[w][e];
            const double h_e = edge_len / static_cast<double>(n_e);
            const std::vector<double> t = linspace(0.0, 1.0, n_e + 1);
            // `(1 - t)[:, None] * p0 + t[:, None] * p1`
            std::vector<double> pts(static_cast<size_t>(3 * (n_e + 1)));
            for (int64_t i = 0; i <= n_e; i++)
                for (int c = 0; c < 3; c++) {
                    const double ti = t[static_cast<size_t>(i)];
                    pts[static_cast<size_t>(3 * i + c)] = (1.0 - ti) * p0[c] + ti * p1[c];
                }
            for (int64_t i = 0; i < n_e; i++)
                for (int c = 0; c < 3; c++) {
                    wg.seg_l.push_back(pts[static_cast<size_t>(3 * i + c)]);
                    wg.seg_r.push_back(pts[static_cast<size_t>(3 * (i + 1) + c)]);
                    wg.tangents.push_back(tan[c]);
                }
            for (int64_t i = 0; i < n_e; i++) wg.h_per_seg.push_back(h_e);
            wg.edge_arc_edges.push_back(linspace(0.0, edge_len, n_e + 1));
            wg.edge_offsets.push_back(wg.edge_offsets.back() + n_e);
        }
        wg.n_total = static_cast<int64_t>(wg.h_per_seg.size());
        // `np.concatenate([[0.0], np.cumsum(h_per_seg_w)])`
        wg.arc_at_knot.push_back(0.0);
        double run = 0.0;
        for (size_t i = 0; i < wg.h_per_seg.size(); i++) {
            run = i == 0 ? wg.h_per_seg[0] : run + wg.h_per_seg[i];
            wg.arc_at_knot.push_back(run);
        }
        g.seg_offsets.push_back(g.seg_offsets.back() + wg.n_total);
        g.h_per_seg.insert(g.h_per_seg.end(), wg.h_per_seg.begin(), wg.h_per_seg.end());
        g.tangents.insert(g.tangents.end(), wg.tangents.begin(), wg.tangents.end());
        g.seg_l.insert(g.seg_l.end(), wg.seg_l.begin(), wg.seg_l.end());
        g.seg_r.insert(g.seg_r.end(), wg.seg_r.begin(), wg.seg_r.end());
        g.per_wire.push_back(std::move(wg));
    }
    g.n_segs_total = g.seg_offsets.back();
    return g;
}

namespace {

// `_ground_spec.ground_touch_tol(polyline)`: 1e-6 of its length, each edge
// `sqrt(add.reduce(d*d))`, the edges `add.reduce`d (numpy's pairwise sum,
// which is sequential below 8 edges)
double polyline_touch_tol(const std::vector<double> &pl) {
    const size_t m = pl.size() / 3;
    std::vector<double> len;
    for (size_t e = 0; e + 1 < m; e++) {
        double sq = 0.0;
        for (int c = 0; c < 3; c++) {
            const double dd = pl[3 * (e + 1) + c] - pl[3 * e + c];
            sq += dd * dd;
        }
        len.push_back(std::sqrt(sq));
    }
    const double length = nec5::np_pairwise_sum(len.data(), static_cast<long long>(len.size()));
    return 1e-6 * std::max(length, 1e-30);
}

// `np.searchsorted(t, x, side="right")`
int64_t search_right(const std::vector<double> &t, double x) {
    return static_cast<int64_t>(std::upper_bound(t.begin(), t.end(), x) - t.begin());
}

}  // namespace

void soil_free_ends(WireArgs &args, double gz) {
    std::vector<std::vector<double>> &pls = args.polylines;
    const int64_t n_w = static_cast<int64_t>(pls.size());
    std::vector<double> tol(pls.size());
    for (size_t w = 0; w < pls.size(); w++) tol[w] = polyline_touch_tol(pls[w]);
    mw::soil::move_free_ends(
        n_w, [&](int64_t w) { return static_cast<int64_t>(pls[static_cast<size_t>(w)].size() / 3); },
        [&](int64_t w, int64_t i) { return pls[static_cast<size_t>(w)].data() + 3 * i; }, tol, gz);
}

// `_medium_spec.wire_media` over the DECLARED junctions (bs2's
// `_grounded_junction_ends`: `grounded_crossing_exemption`), then
// `_below_interface.crossing_junctions`' census: per wire 1 when BELOW, the
// crossing junctions' indices into `crossing`. Every refusal either raises
// (the crossing mid-span, a buried wire with no lower medium, a ground
// contact beside a buried wire) declines instead: step 4 ports the labels,
// not the sentences.
// The crossing-node floor: `_crossing_node_floor.h` (momwire#2209, momwire#2314).

std::vector<uint8_t> wire_media(const std::vector<std::vector<double>> &polylines,
                                const std::vector<std::vector<std::pair<int64_t, bool>>> &junctions,
                                double gz, bool lower_medium, const std::vector<double> &radii,
                                std::vector<int64_t> &crossing) {
    const size_t n_w = polylines.size();
    std::vector<uint8_t> below(n_w, 0);
    crossing.clear();
    std::vector<double> tol(n_w), zmin(n_w), zmax(n_w);
    bool any_below = false;
    for (size_t w = 0; w < n_w; w++) {
        const std::vector<double> &pl = polylines[w];
        tol[w] = polyline_touch_tol(pl);
        zmin[w] = zmax[w] = pl[2];
        for (size_t i = 1; i < pl.size() / 3; i++) {
            zmin[w] = std::min(zmin[w], pl[3 * i + 2]);
            zmax[w] = std::max(zmax[w], pl[3 * i + 2]);
        }
        if (!(zmin[w] >= gz - tol[w])) any_below = true;
    }
    if (!any_below) return below;
    const auto end_z = [&](int64_t w, bool start) {
        const std::vector<double> &pl = polylines[static_cast<size_t>(w)];
        return start ? pl[2] : pl[pl.size() - 1];
    };
    // `grounded_crossing_exemption`: >= 2 members, the first member's end in
    // the plane, some member reaching above it
    std::set<std::pair<int64_t, bool>> exempt;
    for (const auto &grp : junctions) {
        if (grp.size() < 2) continue;
        const int64_t w0 = grp[0].first;
        if (std::fabs(end_z(w0, grp[0].second) - gz) > tol[static_cast<size_t>(w0)]) continue;
        bool reaches = false;
        for (const auto &m : grp)
            if (zmax[static_cast<size_t>(m.first)] > gz + tol[static_cast<size_t>(m.first)]) reaches = true;
        if (!reaches) continue;
        exempt.insert(grp.begin(), grp.end());
    }
    for (size_t w = 0; w < n_w; w++) {
        const std::vector<double> &pl = polylines[w];
        const size_t m = pl.size() / 3;
        const double t = tol[w];
        if (zmin[w] >= gz - t) continue;
        if (zmax[w] >= gz - t) {
            // `_is_crossing_below`: touching the plane only at exempted
            // anchors, nothing above it
            bool ok = !(zmax[w] > gz + t);
            const bool ts = std::fabs(pl[2] - gz) <= t, te = std::fabs(pl[3 * (m - 1) + 2] - gz) <= t;
            if (!(ts || te)) ok = false;
            for (size_t i = 1; i + 1 < m; i++)
                if (pl[3 * i + 2] >= gz - t) ok = false;
            if (ts && !exempt.count({static_cast<int64_t>(w), true})) ok = false;
            if (te && !exempt.count({static_cast<int64_t>(w), false})) ok = false;
            if (!ok) {
                // `crossing_refusal(..., ends_in_plane=True)` (momwire#2057): a
                // wire that only ENDS in the plane is refused in Python's own
                // sentence (`_refuse_if_ends_in_plane`); a polyline that
                // really crosses still declines
                if (!(zmax[w] > gz + t) && (ts || te)) {
                    const auto g = [](double x) { return ::mw::pytext::py_format_g(x, 6); };  // `:.6g` / `:g`
                    throw FrontNotPorted("wire " + std::to_string(w) +
                                             " ends in the ground plane with no crossing junction there "
                                             "(polyline z runs " + g(zmin[w]) + " to " + g(zmax[w]) +
                                             " to ground_z = " + g(gz) + "): " + mw::kCrossingRefusalText,
                                         true);
                }
                throw FrontNotPorted("buried-refusal-crossing");  // `crossing_refusal`
            }
        }
        if (!lower_medium) throw FrontNotPorted("buried-refusal-medium");  // `buried_no_medium_refusal`
        below[w] = 1;
    }
    // `_ground_spec.contact_ends`, less the exempted
    std::vector<std::pair<int64_t, bool>> contacts;
    for (size_t w = 0; w < n_w; w++) {
        const std::vector<double> &pl = polylines[w];
        if (std::fabs(pl[pl.size() - 1] - gz) <= tol[w]) contacts.push_back({static_cast<int64_t>(w), false});
        if (std::fabs(pl[2] - gz) <= tol[w]) contacts.push_back({static_cast<int64_t>(w), true});
    }
    for (const auto &c : contacts)
        if (!exempt.count(c)) throw FrontNotPorted("buried-refusal-contact");  // `contact_with_buried_refusal`
    // `crossing_junctions`: the grounded junctions joining the two media,
    // and the contacts they earn
    std::set<std::pair<int64_t, bool>> earned;
    for (size_t j = 0; j < junctions.size(); j++) {
        const auto &m0 = junctions[j][0];
        if (!(std::fabs(end_z(m0.first, m0.second) - gz) <= tol[static_cast<size_t>(m0.first)])) continue;
        bool a = false, b = false;
        for (const auto &m : junctions[j]) (below[static_cast<size_t>(m.first)] ? b : a) = true;
        if (a && b) {
            crossing.push_back(static_cast<int64_t>(j));
            earned.insert(junctions[j].begin(), junctions[j].end());
        }
    }
    for (const auto &c : contacts)
        if (!earned.count(c)) throw FrontNotPorted("buried-refusal-unearned");
    if (crossing.empty()) return below;
    // the crossing serve's scope (`crossing_junctions(..., two_radius=True)`),
    // refused in Python's NotImplementedError sentences (momwire#1607 C1)
    const auto refuse = [](const std::string &m) { throw FrontNotPorted(m, true); };
    if (crossing.size() > 1) {
        // `_binding_crossing_nodes`: each node at its first member's end with
        // the largest radius among its members, the pairs in `np.triu_indices`
        // order, numpy's hypot, the first argmin of separation / floor
        std::vector<std::array<double, 2>> pts;
        std::vector<double> node_a;
        for (int64_t j : crossing) {
            const auto &members = junctions[static_cast<size_t>(j)];
            const auto &m0 = members[0];
            const std::vector<double> &pl = polylines[static_cast<size_t>(m0.first)];
            const size_t at = m0.second ? 0 : pl.size() - 3;
            pts.push_back({pl[at], pl[at + 1]});
            double a = radii[static_cast<size_t>(m0.first)];
            for (const auto &m : members) a = std::max(a, radii[static_cast<size_t>(m.first)]);
            node_a.push_back(a);
        }
        double best = 0.0, best_sep = 0.0, best_a = 0.0, best_floor = 0.0;
        size_t bi = 0, bj = 0;
        bool first = true;
        for (size_t i = 0; i < pts.size(); i++)
            for (size_t j = i + 1; j < pts.size(); j++) {
                const double sep = std::hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]);
                if (std::isnan(sep)) throw FrontNotPorted("a NaN crossing-node separation");
                const double a = std::max(node_a[i], node_a[j]);
                const double lim = mw::crossing_node_floor(a);
                const double ratio = sep / lim;
                if (first || ratio < best) {
                    best = ratio;
                    best_sep = sep;
                    best_a = a;
                    best_floor = lim;
                    bi = i;
                    bj = j;
                    first = false;
                }
            }
        if (best_sep < best_floor)
            refuse(mw::crossing_node_floor_refusal(crossing[bi], crossing[bj], pts[bi].data(), pts[bj].data(),
                                                   best_sep, best_a));
    }
    for (int64_t j : crossing) {
        int64_t n_above = 0;
        for (const auto &m : junctions[static_cast<size_t>(j)])
            if (!below[static_cast<size_t>(m.first)]) n_above++;
        if (n_above != 1)
            refuse("crossing junction with more than one above member: the crossing serve joins ONE above wire "
                   "to N below wires at the interface (momwire#524 fan widening); the above-tent x above-tent "
                   "interface corner has no measured convention");
    }
    for (size_t j = 0; j < junctions.size(); j++) {
        if (std::find(crossing.begin(), crossing.end(), static_cast<int64_t>(j)) != crossing.end()) continue;
        const auto &m0 = junctions[j][0];
        const bool grounded = std::fabs(end_z(m0.first, m0.second) - gz) <= tol[static_cast<size_t>(m0.first)];
        bool a = false, b = false;
        for (const auto &m : junctions[j]) (below[static_cast<size_t>(m.first)] ? b : a) = true;
        if (!grounded && !(a && b)) continue;
        refuse("a deck with a crossing junction and an in-plane or media-mixing OTHER junction is not served: "
               "the complete crossing spelling completes every value-1 end on its axes, and a junction standing "
               "in the interface sits where the corner and image terms live, which has no measured completion "
               "(momwire#524 phase 2, momwire#1133)");
    }
    double rmin = radii[0], rmax = radii[0];
    for (double r : radii) {
        rmin = std::min(rmin, r);
        rmax = std::max(rmax, r);
    }
    if (rmax - rmin > 0.0) {
        // `crossing_side_radii(media, radii, crossing_above_member(...),
        // crossing_below_member(...))`: each side is the node's member on it
        // when there is one (the below side's only when the deck has ONE node
        // with ONE below member, momwire#2192; the above side's with several
        // nodes when every node's above member has one radius, momwire#2209);
        // otherwise the side's spread refuses
        int64_t above_member = -1, below_member = -1;
        for (size_t c = 0; c < crossing.size(); c++) {
            int64_t mine = -1;
            for (const auto &m : junctions[static_cast<size_t>(crossing[c])])
                if (!below[static_cast<size_t>(m.first)]) {
                    mine = m.first;
                    break;
                }
            if (c == 0)
                above_member = mine;
            else if (mine < 0 || above_member < 0 ||
                     radii[static_cast<size_t>(mine)] != radii[static_cast<size_t>(above_member)])
                above_member = -1;
        }
        if (above_member < 0 && crossing.size() > 1)
            refuse("a TWO-RADIUS crossing deck with " + std::to_string(crossing.size()) +
                   " crossing junctions whose above members differ in radius: the node's above radius a_above is "
                   "one value per deck, measured with several crossing nodes only when every node's above member "
                   "has one radius (momwire#2209); crossing nodes whose above members disagree have no measured "
                   "completion");
        if (crossing.size() == 1) {
            int64_t n_below = 0;
            for (const auto &m : junctions[static_cast<size_t>(crossing[0])])
                if (below[static_cast<size_t>(m.first)] && n_below++ == 0) below_member = m.first;
            if (n_below != 1) below_member = -1;
        }
        for (int side = 0; side < 2; side++) {
            if ((side == 0 ? above_member : below_member) >= 0) continue;
            double lo = std::numeric_limits<double>::infinity(), hi = -lo;
            for (size_t w = 0; w < below.size(); w++)
                if ((below[w] != 0) == (side == 1)) {
                    lo = std::min(lo, radii[w]);
                    hi = std::max(hi, radii[w]);
                }
            if (hi - lo > 0.0)
                refuse(std::string("crossing serve with per-wire radii that differ within the ") +
                       (side == 0 ? "above" : "below") +
                       " wires: the two-radius rule serves one radius per side of the interface (the node's point "
                       "tests at the buried radius, antennaknobs plan U5); a spread within one side has no measured "
                       "node radius");
        }
    }
    return below;
}

namespace {

// `int(np.argmin(np.abs(arc - s_f)))`: the first nearest knot.
size_t nearest_knot(const std::vector<double> &arc, double s_f) {
    size_t k = 0;
    double best = std::fabs(arc[0] - s_f);
    for (size_t i = 1; i < arc.size(); i++) {
        const double d = std::fabs(arc[i] - s_f);
        if (d < best) {
            best = d;
            k = i;
        }
    }
    return k;
}

// `_congruent_elements.wire_to_element(polylines)` (tol 1e-6): per wire its
// element, ids in order of first appearance.
std::vector<int64_t> wire_to_element(const std::vector<std::vector<double>> &polylines, double tol) {
    const size_t n_w = polylines.size();
    std::vector<int64_t> parent(n_w);
    for (size_t w = 0; w < n_w; w++) parent[w] = static_cast<int64_t>(w);
    const auto find = [&](int64_t a) {
        while (parent[static_cast<size_t>(a)] != a) {
            parent[static_cast<size_t>(a)] = parent[static_cast<size_t>(parent[static_cast<size_t>(a)])];
            a = parent[static_cast<size_t>(a)];
        }
        return a;
    };
    std::map<std::array<int64_t, 3>, int64_t> coord_to_wire;
    for (size_t w = 0; w < n_w; w++) {
        const std::vector<double> &pl = polylines[w];
        for (size_t p = 0; p + 2 < pl.size(); p += 3) {
            // `np.round(pt / tol).astype(np.int64)`: round half to even
            const std::array<int64_t, 3> key = {static_cast<int64_t>(std::nearbyint(pl[p] / tol)),
                                                static_cast<int64_t>(std::nearbyint(pl[p + 1] / tol)),
                                                static_cast<int64_t>(std::nearbyint(pl[p + 2] / tol))};
            const auto it = coord_to_wire.find(key);
            if (it == coord_to_wire.end()) {
                coord_to_wire.emplace(key, static_cast<int64_t>(w));
            } else {
                const int64_t ra = find(it->second), rb = find(static_cast<int64_t>(w));
                if (ra != rb) parent[static_cast<size_t>(std::max(ra, rb))] = std::min(ra, rb);
            }
        }
    }
    std::map<int64_t, int64_t> label_of_root;
    std::vector<int64_t> wire_elem(n_w);
    for (size_t w = 0; w < n_w; w++) {
        const int64_t r = find(static_cast<int64_t>(w));
        const auto it = label_of_root.find(r);
        const int64_t label = it == label_of_root.end() ? static_cast<int64_t>(label_of_root.size()) : it->second;
        if (it == label_of_root.end()) label_of_root.emplace(r, label);
        wire_elem[w] = label;
    }
    return wire_elem;
}

// `_congruent_elements.element_signature`: the element's segments in its
// canonical order (midpoints less their mean, rounded to `tol`, sorted
// lexicographically, stable), with the rounded keys and radii in that order
// as its signature.
struct ElementSig {
    std::vector<int64_t> keys;
    std::vector<double> radii;
    std::vector<int64_t> by_rank;  // canonical rank -> global segment
    bool operator<(const ElementSig &o) const {
        if (keys != o.keys) return keys < o.keys;
        if (radii.size() != o.radii.size()) return radii.size() < o.radii.size();
        for (size_t i = 0; i < radii.size(); i++) {
            uint64_t a, b;
            std::memcpy(&a, &radii[i], sizeof a);
            std::memcpy(&b, &o.radii[i], sizeof b);
            if (a != b) return a < b;
        }
        return false;
    }
};

ElementSig element_signature(const Geometry &g, const std::vector<double> &seg_a, const std::vector<int64_t> &segs,
                             double tol) {
    const size_t n = segs.size();
    std::vector<double> mids(3 * n);
    double mean[3] = {0.0, 0.0, 0.0};
    for (size_t i = 0; i < n; i++)
        for (int c = 0; c < 3; c++) {
            const size_t q = static_cast<size_t>(3 * segs[i] + c);
            mids[3 * i + c] = 0.5 * (g.seg_l[q] + g.seg_r[q]);
        }
    // `mids.mean(axis=0)`: a running sum over the rows, then / n
    for (size_t i = 0; i < n; i++)
        for (int c = 0; c < 3; c++) mean[c] = i == 0 ? mids[c] : mean[c] + mids[3 * i + c];
    for (int c = 0; c < 3; c++) mean[c] = mean[c] / static_cast<double>(n);
    std::vector<int64_t> key(3 * n);
    for (size_t i = 0; i < n; i++)
        for (int c = 0; c < 3; c++)
            key[3 * i + c] = static_cast<int64_t>(std::nearbyint((mids[3 * i + c] - mean[c]) / tol));
    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; i++) order[i] = i;
    // `np.lexsort((k2, k1, k0))`: by k0, then k1, then k2, stable
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        for (int c = 0; c < 3; c++)
            if (key[3 * a + c] != key[3 * b + c]) return key[3 * a + c] < key[3 * b + c];
        return false;
    });
    ElementSig out;
    for (size_t r = 0; r < n; r++) {
        for (int c = 0; c < 3; c++) out.keys.push_back(key[3 * order[r] + c]);
        out.radii.push_back(seg_a[static_cast<size_t>(segs[order[r]])]);
        out.by_rank.push_back(segs[order[r]]);
    }
    return out;
}

// `_congruent_elements.sibling_sites` (momwire#2407): see `FeedRefine`.
// `kept` the kept ports' (wire, u); `placed` every feed's (wire, u), u < 0
// when it sits on no site.
struct SiblingSite {
    int64_t wire, u;
    double arc;
};
std::vector<SiblingSite> sibling_sites(const WireArgs &args, const std::vector<std::pair<int64_t, int64_t>> &kept,
                                       const std::vector<std::pair<int64_t, int64_t>> &placed) {
    std::vector<SiblingSite> result;
    if (kept.empty()) return result;
    const double tol = 1e-6;
    const size_t n_w = args.polylines.size();
    const std::vector<int64_t> wire_elem = wire_to_element(args.polylines, tol);
    int64_t n_elem = 0;
    for (int64_t e : wire_elem) n_elem = std::max(n_elem, e + 1);
    const Geometry g = build_geometry(args.polylines, args.n_per_edge, nullptr);
    std::vector<double> seg_a(static_cast<size_t>(g.n_segs_total));
    std::vector<int64_t> wire_of_seg(static_cast<size_t>(g.n_segs_total));
    for (size_t w = 0; w < n_w; w++)
        for (int64_t q = g.seg_offsets[w]; q < g.seg_offsets[w + 1]; q++) {
            seg_a[static_cast<size_t>(q)] = args.radius_per_wire ? args.radius[w] : args.radius[0];
            wire_of_seg[static_cast<size_t>(q)] = static_cast<int64_t>(w);
        }
    std::vector<ElementSig> canon;
    std::vector<std::map<int64_t, int64_t>> rank_of(static_cast<size_t>(n_elem));
    for (int64_t e = 0; e < n_elem; e++) {
        std::vector<int64_t> segs;
        for (size_t w = 0; w < n_w; w++)
            if (wire_elem[w] == e)
                for (int64_t q = g.seg_offsets[w]; q < g.seg_offsets[w + 1]; q++) segs.push_back(q);
        canon.push_back(element_signature(g, seg_a, segs, tol));
        for (size_t r = 0; r < canon.back().by_rank.size(); r++)
            rank_of[static_cast<size_t>(e)][canon.back().by_rank[r]] = static_cast<int64_t>(r);
    }
    // the classes, keyed by signature (keys and radii; `by_rank` is not compared)
    const auto same = [&](int64_t a, int64_t b) {
        return !(canon[static_cast<size_t>(a)] < canon[static_cast<size_t>(b)]) &&
               !(canon[static_cast<size_t>(b)] < canon[static_cast<size_t>(a)]);
    };
    // each kept site in canonical terms: (kind, rank, rank) with kind 0 a
    // segment centre (second rank -1), 1 the knot between two segments
    std::map<int64_t, std::set<std::array<int64_t, 3>>> wanted;  // class's first element -> sites
    for (const auto &kv : kept) {
        const int64_t w = kv.first, u = kv.second;
        const int64_t e = wire_elem[static_cast<size_t>(w)];
        int64_t first = e;
        for (int64_t f = 0; f < e; f++)
            if (same(f, e)) {
                first = f;
                break;
            }
        const auto &rank = rank_of[static_cast<size_t>(e)];
        const int64_t base = g.seg_offsets[static_cast<size_t>(w)];
        if (u % 2) {
            wanted[first].insert({0, rank.at(base + (u - 1) / 2), -1});
        } else {
            const int64_t r1 = rank.at(base + u / 2 - 1), r2 = rank.at(base + u / 2);
            wanted[first].insert({1, std::min(r1, r2), std::max(r1, r2)});
        }
    }
    std::set<std::pair<int64_t, int64_t>> have(kept.begin(), kept.end());
    std::set<std::pair<int64_t, int64_t>> out;
    for (const auto &kv : wanted) {
        std::vector<int64_t> group;
        for (int64_t e = 0; e < n_elem; e++)
            if (same(kv.first, e)) group.push_back(e);
        if (group.size() < 2) continue;
        for (int64_t e : group) {
            const std::vector<int64_t> &by_rank = canon[static_cast<size_t>(e)].by_rank;
            for (const auto &site : kv.second) {
                int64_t w, u;
                if (site[0] == 0) {
                    const int64_t q = by_rank[static_cast<size_t>(site[1])];
                    w = wire_of_seg[static_cast<size_t>(q)];
                    u = 2 * (q - g.seg_offsets[static_cast<size_t>(w)]) + 1;
                } else {
                    const int64_t q1 = std::min(by_rank[static_cast<size_t>(site[1])],
                                                by_rank[static_cast<size_t>(site[2])]);
                    const int64_t q2 = std::max(by_rank[static_cast<size_t>(site[1])],
                                                by_rank[static_cast<size_t>(site[2])]);
                    w = wire_of_seg[static_cast<size_t>(q1)];
                    if (wire_of_seg[static_cast<size_t>(q2)] != w || q2 != q1 + 1) continue;
                    u = 2 * (q2 - g.seg_offsets[static_cast<size_t>(w)]);
                }
                if (have.count({w, u})) continue;
                bool off_site = false;  // a feed on no knot or centre
                for (const auto &p : placed)
                    off_site = off_site || (p.first == w && p.second < 0);
                if (off_site) continue;
                out.insert({w, u});
            }
        }
    }
    for (const auto &wu : out) {
        // `_wire_arc`: the caller's knots, `np.cumsum` of each edge's h
        const int64_t w = wu.first, u = wu.second;
        const std::vector<double> &pl = args.polylines[static_cast<size_t>(w)];
        std::vector<double> arc(1, 0.0);
        double run = 0.0;
        bool first = true;
        for (size_t e = 0; e < args.n_per_edge[static_cast<size_t>(w)].size(); e++) {
            const double *p0 = &pl[3 * e], *p1 = &pl[3 * e + 3];
            const double v[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
            const double edge_len = std::sqrt((v[0] * v[0] + v[1] * v[1]) + v[2] * v[2]);
            const int64_t n_e = args.n_per_edge[static_cast<size_t>(w)][e];
            const double h = edge_len / static_cast<double>(n_e);
            for (int64_t i = 0; i < n_e; i++) {
                run = first ? h : run + h;
                first = false;
                arc.push_back(run);
            }
        }
        const size_t k = static_cast<size_t>(u / 2);
        result.push_back({w, u, u % 2 == 0 ? arc[k] : 0.5 * (arc[k] + arc[k + 1])});
    }
    return result;
}

// `_congruent_elements.symmetry_actions` (momwire#2407): every element but
// the identity of the deck's largest group of rotations about a vertical
// axis and reflections in vertical planes through it
// (`_mirror_symmetry.find_group`, read at `_rotational_symmetry.TOL_REL` =
// 1e-6 of the deck's extent), as (perm, flip) over the wires, kept where
// every wire's image carries its per-edge counts (reversed for a reversed
// image) and radius; none unless a rotation carries a wire onto another. The decisions are tolerance tests, as Python's are;
// the image search scans the wires in order, which is what Python's k-d
// tree, visited in list order, picks.
struct WireAction {
    std::vector<int64_t> perm;
    std::vector<char> flip;
};

double py_mod(double x, double m) {  // Python's `x % m`, m > 0
    double r = std::fmod(x, m);
    if (r < 0) r += m;
    return r;
}

// Python's `math.pi`, the same double (M_PI is not standard C++)
constexpr double kPi = 3.141592653589793;

double wrap_angle(double x) { return py_mod(x + kPi, 2 * kPi) - kPi; }

// `_mirror_symmetry._act`: the wire action of the xy matrix `M` about
// `centre`, or false when some wire has no image.
bool act_of(const std::vector<std::vector<double>> &pls, const double c0, const double c1, const double M[2][2],
            double tol, WireAction &out) {
    const size_t n_w = pls.size();
    out.perm.assign(n_w, -1);
    out.flip.assign(n_w, 0);
    std::vector<char> taken(n_w, 0);
    std::vector<double> a;
    for (size_t w = 0; w < n_w; w++) {
        const std::vector<double> &pl = pls[w];
        a.assign(pl.size(), 0.0);
        for (size_t p = 0; p + 2 < pl.size(); p += 3) {
            const double x = pl[p] - c0, y = pl[p + 1] - c1;
            a[p] = (M[0][0] * x + M[0][1] * y) + c0;
            a[p + 1] = (M[1][0] * x + M[1][1] * y) + c1;
            a[p + 2] = pl[p + 2];
        }
        const size_t n_p = pl.size() / 3;
        int64_t found = -1;
        bool back = false;
        for (int pass = 0; pass < 2 && found < 0; pass++) {
            for (size_t u = 0; u < n_w && found < 0; u++) {
                if (taken[u] || pls[u].size() != pl.size()) continue;
                double d = 0.0;
                for (size_t i = 0; i < n_p && d <= tol; i++) {
                    const size_t j = pass ? n_p - 1 - i : i;
                    const double dx = a[3 * j] - pls[u][3 * i], dy = a[3 * j + 1] - pls[u][3 * i + 1],
                                 dz = a[3 * j + 2] - pls[u][3 * i + 2];
                    d = std::max(d, std::sqrt(dx * dx + dy * dy + dz * dz));
                }
                if (d <= tol) {
                    found = static_cast<int64_t>(u);
                    back = pass == 1;
                }
            }
        }
        if (found < 0) return false;
        out.perm[w] = found;
        out.flip[w] = back;
        taken[static_cast<size_t>(found)] = 1;
    }
    return true;
}

// `_mirror_symmetry._compose`: a after b
WireAction compose(const WireAction &a, const WireAction &b) {
    WireAction out;
    out.perm.resize(b.perm.size());
    out.flip.resize(b.perm.size());
    for (size_t w = 0; w < b.perm.size(); w++) {
        const size_t pb = static_cast<size_t>(b.perm[w]);
        out.perm[w] = a.perm[pb];
        out.flip[w] = static_cast<char>(b.flip[w] ^ a.flip[pb]);
    }
    return out;
}

std::vector<WireAction> symmetry_actions(const WireArgs &args) {
    std::vector<WireAction> result;
    const std::vector<std::vector<double>> &pls = args.polylines;
    const size_t n_w = pls.size();
    if (n_w == 0) return result;
    double extent = 0.0, sx = 0.0, sy = 0.0;
    size_t n_pts = 0;
    for (const auto &pl : pls)
        for (size_t p = 0; p + 2 < pl.size(); p += 3) {
            extent = std::max({extent, std::fabs(pl[p]), std::fabs(pl[p + 1]), std::fabs(pl[p + 2])});
            sx += pl[p];
            sy += pl[p + 1];
            n_pts++;
        }
    const double tol = 1e-6 * extent;
    const double c0 = sx / static_cast<double>(n_pts), c1 = sy / static_cast<double>(n_pts);
    // the reference vertex: the first farthest from the axis
    std::vector<double> rho, zz, xs, ys;
    for (const auto &pl : pls)
        for (size_t p = 0; p + 2 < pl.size(); p += 3) {
            rho.push_back(std::hypot(pl[p] - c0, pl[p + 1] - c1));
            xs.push_back(pl[p]);
            ys.push_back(pl[p + 1]);
            zz.push_back(pl[p + 2]);
        }
    size_t ip = 0;
    for (size_t i = 1; i < rho.size(); i++)
        if (rho[i] > rho[ip]) ip = i;
    const double rp = rho[ip];
    if (rp <= tol) return result;
    const double zp = zz[ip];
    std::vector<double> phi;
    for (size_t i = 0; i < rho.size(); i++)
        if (std::fabs(rho[i] - rp) <= 2 * tol && std::fabs(zz[i] - zp) <= 2 * tol)
            phi.push_back(std::atan2(ys[i] - c1, xs[i] - c0));
    const double php = std::atan2(ys[ip] - c1, xs[ip] - c0);
    WireAction ident;
    ident.perm.resize(n_w);
    ident.flip.assign(n_w, 0);
    for (size_t w = 0; w < n_w; w++) ident.perm[w] = static_cast<int64_t>(w);
    int64_t n_rot = 1;
    WireAction rot = ident;
    for (int64_t n = static_cast<int64_t>(phi.size()); n > 1; n--) {
        const double th = 2 * kPi / static_cast<double>(n);
        bool any = false;
        for (double q : phi) any = any || std::fabs(wrap_angle((q - php) - th)) * rp <= 2 * tol;
        if (!any) continue;
        const double M[2][2] = {{std::cos(th), -std::sin(th)}, {std::sin(th), std::cos(th)}};
        WireAction act;
        if (act_of(pls, c0, c1, M, tol, act)) {
            n_rot = n;
            rot = act;
            break;
        }
    }
    // only a group whose rotations carry some wire onto another wire (the
    // rotation's powers move no wire when its generator moves none)
    if (n_rot < 2 || rot.perm == ident.perm) return result;
    bool has_mirror = false;
    WireAction sig;
    std::vector<double> tried;
    for (double q : phi) {
        const double psi = py_mod(0.5 * (php + q), kPi);
        bool seen = false;
        for (double t : tried) seen = seen || std::fabs(wrap_angle(2 * (psi - t))) * rp <= 4 * tol;
        if (seen) continue;
        tried.push_back(psi);
        const double c2 = std::cos(2 * psi), s2 = std::sin(2 * psi);
        const double M[2][2] = {{c2, s2}, {s2, -c2}};
        if (act_of(pls, c0, c1, M, tol, sig)) {
            has_mirror = true;
            break;
        }
    }
    std::vector<WireAction> elements;
    WireAction rk = ident;
    for (int64_t k = 0; k < n_rot; k++) {
        elements.push_back(rk);
        if (has_mirror) elements.push_back(compose(rk, sig));
        rk = compose(rot, rk);
    }
    for (const WireAction &e : elements) {
        bool moves = false, ok = true;
        for (size_t w = 0; w < n_w && ok; w++) {
            const size_t u = static_cast<size_t>(e.perm[w]);
            moves = moves || u != w || e.flip[w];
            std::vector<int64_t> want = args.n_per_edge[w];
            if (e.flip[w]) std::reverse(want.begin(), want.end());
            const double ra = args.radius_per_wire ? args.radius[w] : args.radius[0];
            const double rb = args.radius_per_wire ? args.radius[u] : args.radius[0];
            ok = args.n_per_edge[u] == want && ra == rb;
        }
        if (moves && ok) result.push_back(e);
    }
    return result;
}

// `_congruent_elements._wire_arc`: the caller's knots of one wire
std::vector<double> caller_arc(const WireArgs &args, size_t w) {
    const std::vector<double> &pl = args.polylines[w];
    std::vector<double> arc(1, 0.0);
    double run = 0.0;
    bool first = true;
    for (size_t e = 0; e < args.n_per_edge[w].size(); e++) {
        const double *p0 = &pl[3 * e], *p1 = &pl[3 * e + 3];
        const double v[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
        const double edge_len = std::sqrt((v[0] * v[0] + v[1] * v[1]) + v[2] * v[2]);
        const int64_t n_e = args.n_per_edge[w][e];
        const double h = edge_len / static_cast<double>(n_e);
        for (int64_t i = 0; i < n_e; i++) {
            run = first ? h : run + h;
            first = false;
            arc.push_back(run);
        }
    }
    return arc;
}

// `_congruent_elements.image_sites` (momwire#2407): the breaks on every
// image of `breaks` (the kept ports' and their translates') under
// `symmetry_actions`, all or none; `placed` as for `sibling_sites`.
std::vector<SiblingSite> image_sites(const WireArgs &args, const std::vector<std::pair<int64_t, int64_t>> &breaks,
                                     const std::vector<std::pair<int64_t, int64_t>> &placed) {
    std::vector<SiblingSite> result;
    if (breaks.empty()) return result;
    const std::vector<WireAction> actions = symmetry_actions(args);
    if (actions.empty()) return result;
    std::vector<int64_t> n_seg;
    for (const auto &npe : args.n_per_edge) {
        int64_t n = 0;
        for (int64_t x : npe) n += x;
        n_seg.push_back(n);
    }
    const std::set<std::pair<int64_t, int64_t>> have(breaks.begin(), breaks.end());
    std::set<std::pair<int64_t, int64_t>> fresh;
    for (const WireAction &a : actions)
        for (const auto &wu : have) {
            const size_t w = static_cast<size_t>(wu.first);
            const int64_t v = a.flip[w] ? 2 * n_seg[w] - wu.second : wu.second;
            const std::pair<int64_t, int64_t> img(a.perm[w], v);
            if (!have.count(img)) fresh.insert(img);
        }
    for (const auto &wu : fresh) {
        const int64_t w = wu.first, u = wu.second;
        if (!(0 < u && u < 2 * n_seg[static_cast<size_t>(w)])) return {};
        for (const auto &p : placed)
            if (p.first == w && p.second < 0) return {};
        const std::vector<double> arc = caller_arc(args, static_cast<size_t>(w));
        const size_t k = static_cast<size_t>(u / 2);
        result.push_back({w, u, u % 2 == 0 ? arc[k] : 0.5 * (arc[k] + arc[k + 1])});
    }
    return result;
}

}  // namespace

FeedRefine feed_refine_sites(const WireArgs &args, bool keep_short) {
    FeedRefine out;
    // per feed: its wire and half-segment position (2k on knot k, 2s + 1 on
    // segment s's centre), wire -1 when declined
    std::vector<std::pair<int64_t, int64_t>> placed;
    std::vector<std::vector<double>> hs;  // each feed's caller segment lengths
    for (const WireArgs::Feed &f : args.feeds) {
        const size_t w = static_cast<size_t>(f.wire);
        const std::vector<double> &pl = args.polylines[w];
        // the caller's mesh: `np.full(n_e, edge_len / n_e)` per edge, cumsum
        std::vector<double> h;
        for (size_t e = 0; e < args.n_per_edge[w].size(); e++) {
            const double *p0 = &pl[3 * e], *p1 = &pl[3 * e + 3];
            const double v[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
            const double edge_len = std::sqrt((v[0] * v[0] + v[1] * v[1]) + v[2] * v[2]);
            const int64_t n_e = args.n_per_edge[w][e];
            h.insert(h.end(), static_cast<size_t>(n_e), edge_len / static_cast<double>(n_e));
        }
        std::vector<double> arc(1, 0.0);
        double run = 0.0;
        for (size_t i = 0; i < h.size(); i++) {
            run = i == 0 ? h[0] : run + h[i];
            arc.push_back(run);
        }
        const double wire_arc = arc.back();
        const double s_f = f.arc;
        const double slack = 1e-9 * std::max(wire_arc, 1.0);
        const size_t k = nearest_knot(arc, s_f);
        hs.push_back(h);
        if (std::fabs(arc[k] - s_f) <= slack) {
            if (!(0 < k && k + 1 < arc.size())) {
                out.declined = true;
                placed.emplace_back(-1, 0);
            } else {
                placed.emplace_back(f.wire, static_cast<int64_t>(2 * k));
            }
            continue;
        }
        // `np.clip(np.searchsorted(arc, s_f, side="right") - 1, 0, h.size - 1)`
        int64_t seg = search_right(arc, s_f) - 1;
        seg = std::min<int64_t>(std::max<int64_t>(seg, 0), static_cast<int64_t>(h.size()) - 1);
        if (std::fabs(0.5 * (arc[static_cast<size_t>(seg)] + arc[static_cast<size_t>(seg) + 1]) - s_f) <= slack) {
            placed.emplace_back(f.wire, 2 * seg + 1);
        } else {
            out.declined = true;
            placed.emplace_back(-1, 0);
        }
    }
    std::map<int64_t, std::set<int64_t>> sites;
    out.ports.assign(placed.size(), false);
    for (size_t i = 0; i < placed.size(); i++) {
        const int64_t w = placed[i].first, u = placed[i].second;
        if (w < 0) continue;
        // `_feed_spread_loads`: only a load, an equal one within a segment
        bool spread = false;
        if (args.feeds[i].load >= 0 && args.feeds[i].load_only)
            for (size_t j = 0; j < placed.size() && !spread; j++)
                spread = j != i && args.feeds[j].load == args.feeds[i].load && placed[j].first == w &&
                         std::llabs(placed[j].second - u) <= 2;
        if (spread) continue;
        // the guard (`FEED_BREAK_MIN_H_OVER_A`): the solved segments beside
        // the break, half the caller's at a centre port, both neighbours at
        // a knot port
        const std::vector<double> &h = hs[i];
        const double a = args.radius_per_wire ? args.radius[static_cast<size_t>(w)] : args.radius[0];
        const double h_s = (u % 2) ? 0.5 * h[static_cast<size_t>((u - 1) / 2)]
                                   : std::min(h[static_cast<size_t>(u / 2 - 1)], h[static_cast<size_t>(u / 2)]);
        if (h_s < FEED_BREAK_MIN_H_OVER_A * a) {
            if (!keep_short) {
                out.declined = true;
                continue;
            }
            out.short_kept = true;
        }
        out.ports[i] = true;
        if (u % 2) sites[w].insert((u - 1) / 2);
        else out.on_knot = true;
    }
    // momwire#2407: each broken element's congruent siblings, broken alike
    {
        std::vector<std::pair<int64_t, int64_t>> kept, all;
        for (size_t i = 0; i < placed.size(); i++) {
            if (out.ports[i]) kept.emplace_back(placed[i].first, placed[i].second);
            all.emplace_back(args.feeds[i].wire, placed[i].first < 0 ? -1 : placed[i].second);
        }
        std::vector<std::pair<int64_t, int64_t>> breaks = kept;
        for (const SiblingSite &sb : sibling_sites(args, kept, all)) {
            if (sb.u % 2) sites[sb.wire].insert((sb.u - 1) / 2);
            out.siblings.emplace_back(sb.wire, sb.arc);
            breaks.emplace_back(sb.wire, sb.u);
        }
        // ... and every break's images under the deck's own symmetry
        // (`_congruent_elements.image_sites`), all or none
        for (const SiblingSite &im : image_sites(args, breaks, all)) {
            if (im.u % 2) sites[im.wire].insert((im.u - 1) / 2);
            out.siblings.emplace_back(im.wire, im.arc);
        }
    }
    for (const auto &kv : sites) out.sites[kv.first] = std::vector<int64_t>(kv.second.begin(), kv.second.end());
    return out;
}

WireSites feed_break_sites(const WireArgs &args, const Geometry &g, const FeedRefine &refine) {
    std::map<int64_t, std::set<int64_t>> sites;
    const auto place = [&](int64_t wire, double s_f) {
        const std::vector<double> &arc = g.per_wire[static_cast<size_t>(wire)].arc_at_knot;
        const double slack = 1e-9 * std::max(arc.back(), 1.0);
        const size_t k = nearest_knot(arc, s_f);
        if (0 < k && k + 1 < arc.size() && std::fabs(arc[k] - s_f) <= slack)
            sites[wire].insert(static_cast<int64_t>(k));
    };
    for (size_t i = 0; i < args.feeds.size(); i++) {
        if (i >= refine.ports.size() || !refine.ports[i]) continue;
        place(args.feeds[i].wire, args.feeds[i].arc);
    }
    for (const auto &sb : refine.siblings) place(sb.first, sb.second);
    WireSites out;
    for (const auto &kv : sites) out[kv.first] = std::vector<int64_t>(kv.second.begin(), kv.second.end());
    return out;
}

Basis build_basis(const Geometry &g, const std::vector<std::vector<double>> &polylines,
                  const std::vector<std::vector<std::pair<int64_t, bool>>> &junctions,
                  const std::vector<double> &radii, bool has_ground, double ground_z,
                  int degree, bool lower_medium,
                  const std::vector<std::pair<int64_t, bool>> &gap_members,
                  const std::vector<std::vector<int64_t>> *labels, const WireSites *breaks) {
    const int d = degree;
    if (d < 1 || d > 3) throw FrontNotPorted("degree");
    Basis b;
    b.degree = d;
    const size_t n_w = polylines.size();
    const int64_t FREE = -1, GROUND = -2;
    b.start_dir.assign(n_w, -1);
    b.end_dir.assign(n_w, -1);
    b.start_status.assign(n_w, FREE);
    b.end_status.assign(n_w, FREE);
    for (size_t j = 0; j < junctions.size(); j++)
        for (const auto &m : junctions[j])
            (m.second ? b.start_status : b.end_status)[static_cast<size_t>(m.first)] =
                static_cast<int64_t>(j);
    std::vector<bool> grounded_junction(junctions.size(), false);
    b.below_wire.assign(n_w, 0);
    if (has_ground) {
        const double gz = ground_z;
        b.below_wire = wire_media(polylines, junctions, gz, lower_medium, radii, b.crossing);
        for (size_t w = 0; w < n_w; w++) {
            // strictly below the interface: no contact to tag, no in-plane
            // edge to diagnose (`_wire_endpoint_status`)
            if (b.below_wire[w]) continue;
            const std::vector<double> &pl = polylines[w];
            const double tol = polyline_touch_tol(pl);
            const size_t m = pl.size() / 3;
            std::vector<bool> z_at(m);
            for (size_t i = 0; i < m; i++) z_at[i] = std::fabs(pl[3 * i + 2] - gz) <= tol;
            for (size_t i = 0; i + 1 < m; i++)
                if (z_at[i] && z_at[i + 1])
                    throw FrontValueError(mw::wire_name(labels, static_cast<long long>(w)) +
                                          " has an edge lying in the ground plane (both endpoints "
                                          "at ground_z) \xe2\x80\x94 degenerate over a conducting ground");
            // the bare conductor's stand-off floor, 2a (momwire#865)
            const double h_floor = 2.0 * radii[w];
            std::vector<bool> low(m);
            for (size_t i = 0; i < m; i++) {
                const double h = pl[3 * i + 2] - gz;
                low[i] = h > tol && h < h_floor;
            }
            bool floor_refused = false;
            for (size_t i = 0; i + 1 < m; i++) floor_refused = floor_refused || (low[i] && low[i + 1]);
            if (floor_refused) {
                // `_wire_endpoint_status`' StandOffFloorError, bare form (an
                // insulated wire declines before it reaches this front).
                // h_min is over every low vertex, paired or not, as Python's.
                double h_min = std::numeric_limits<double>::infinity();
                bool interior = false;
                for (size_t i = 0; i < m; i++)
                    if (low[i]) {
                        h_min = std::min(h_min, pl[3 * i + 2] - gz);
                        interior = interior || (i > 0 && i + 1 < m);
                    }
                // Python appends a node-grading sentence when the wire is a
                // junction arm ending on the plane with a low interior vertex
                // (momwire#926); it needs `node_panel_floor`, not ported.
                const bool node_end =
                    (z_at[0] && b.start_status[w] != FREE) || (z_at[m - 1] && b.end_status[w] != FREE);
                if (node_end && m > 2 && interior) throw FrontNotPorted("low-stand-off");
                char h_mm[64], h_over_a[64];
                std::snprintf(h_mm, sizeof h_mm, "%.3f", h_min * 1e3);  // `:.3f`
                std::snprintf(h_over_a, sizeof h_over_a, "%.2f", h_min / radii[w]);
                // `SURFACE_HEIGHT_CLASS`: floor_h_over_a 2, mesh_move_pct_at_floor 4, issue #865
                throw FrontStandOffFloor(
                    mw::wire_name(labels, static_cast<long long>(w)) + " runs at h = " + h_mm + " mm above the interface, h/a = " +
                    h_over_a +
                    ", below the h/a = 2 validity floor for a BARE conductor, which is mesh stability rather than "
                    "physics: the check moves 4 % at the floor itself. Raise the wire, or give it the jacket it "
                    "really has \xe2\x80\x94 an insulated conductor lying on soil is served down to h = b, and for "
                    "No. 18 with a 0.4 mm wall that is h/a = 1.76, below this bare bound; the razor2p and sg "
                    "bases serve a wire this low (this floor is the B-spline bases' own, momwire#1687). See "
                    "stevenmburns/momwire#865");
            }
            if (b.start_status[w] == FREE && z_at[0]) b.start_status[w] = GROUND;
            if (b.end_status[w] == FREE && z_at[m - 1]) b.end_status[w] = GROUND;
        }
        // `grounded_junctions`: the first member's end in the plane
        for (size_t j = 0; j < junctions.size(); j++) {
            const auto &m0 = junctions[j][0];
            const std::vector<double> &pl = polylines[static_cast<size_t>(m0.first)];
            const double z = m0.second ? pl[2] : pl[pl.size() - 1];
            if (std::fabs(z - ground_z) <= polyline_touch_tol(pl)) grounded_junction[j] = true;
        }
    }

    // `_V_UNIT_INV[d]`
    static const double V1[4] = {1.0, 0.0, -1.0, 1.0};
    static const double V2[9] = {1.0, 0.0, 0.0, -3.0, 4.0, -1.0, 2.0, -4.0, 2.0};
    static const double V3[16] = {1.0, 0.0, 0.0, 0.0, -5.5, 9.0, -4.5, 1.0,
                                  9.0, -22.5, 18.0, -4.5, -4.5, 13.5, -13.5, 4.5};
    const double *V = d == 1 ? V1 : d == 2 ? V2 : V3;
    const int W = d + 1;
    std::vector<std::vector<std::pair<int64_t, double>>> junction_dirs(junctions.size());
    b.wire_globals.resize(g.per_wire.size());
    b.breaks.resize(g.per_wire.size());
    b.seg_first.resize(g.per_wire.size());
    int64_t m_global = 0;
    for (size_t w = 0; w < g.per_wire.size(); w++) {
        const WireGeometry &pw = g.per_wire[w];
        const std::vector<double> &arc = pw.arc_at_knot;
        const double wire_arc = arc.back();
        std::vector<double> knots(static_cast<size_t>(d), 0.0);
        const auto br = breaks != nullptr ? breaks->find(static_cast<int64_t>(w)) : WireSites::const_iterator();
        const bool broken = breaks != nullptr && br != breaks->end();
        std::vector<int64_t> &seg_first = b.seg_first[w];
        if (broken) {
            // `_feed_break_knots`: each break knot at multiplicity d (C0
            // there), and `_feed_break_seg_first`: each adds d - 1 bases,
            // all after it
            b.breaks[w] = br->second;
            std::vector<int64_t> reps(arc.size(), 1);
            for (int64_t k : br->second) reps[static_cast<size_t>(k)] = d;
            for (size_t i = 0; i < arc.size(); i++) knots.insert(knots.end(), static_cast<size_t>(reps[i]), arc[i]);
            seg_first.assign(arc.size() - 1, 0);
            for (size_t s2 = 0; s2 + 1 < arc.size(); s2++) seg_first[s2] = static_cast<int64_t>(s2);
            for (int64_t k : br->second)
                for (size_t s2 = static_cast<size_t>(k); s2 + 1 < arc.size(); s2++) seg_first[s2] += d - 1;
        } else {
            knots.insert(knots.end(), arc.begin(), arc.end());
        }
        knots.insert(knots.end(), static_cast<size_t>(d), wire_arc);
        b.wire_knots.push_back(knots);
        const int64_t n_basis_w = static_cast<int64_t>(knots.size()) - d - 1;
        struct Kept {
            int64_t j;
            int kind;  // 0 interior, 1 directional, 2 ground
            int64_t junction;
            bool start;
        };
        std::vector<Kept> kept;
        if (b.start_status[w] == GROUND) kept.push_back({0, 2, -1, true});
        else if (b.start_status[w] >= 0) kept.push_back({0, 1, b.start_status[w], true});
        for (int64_t j = 1; j < n_basis_w - 1; j++) kept.push_back({j, 0, -1, false});
        if (b.end_status[w] == GROUND) kept.push_back({n_basis_w - 1, 2, -1, false});
        else if (b.end_status[w] >= 0) kept.push_back({n_basis_w - 1, 1, b.end_status[w], false});

        const int64_t seg_off = g.seg_offsets[w];
        const int64_t N = pw.n_total;
        // the samples: `arc[:-1, None] + h[:, None] * linspace(0, 1, d + 1)`
        const std::vector<double> unit = linspace(0.0, 1.0, W);
        std::vector<double> x(static_cast<size_t>(N * W));
        for (int64_t s2 = 0; s2 < N; s2++)
            for (int i = 0; i < W; i++)
                x[static_cast<size_t>(s2 * W + i)] =
                    arc[static_cast<size_t>(s2)] + pw.h_per_seg[static_cast<size_t>(s2)] * unit[static_cast<size_t>(i)];
        // `_bspline_basis_rows(x, knots, d)`
        const int64_t n = static_cast<int64_t>(knots.size()) - d - 1;
        const double lo = knots[static_cast<size_t>(d)], hi = knots[static_cast<size_t>(n)];
        for (double v : x)
            if (!std::isfinite(v) || v < lo || v > hi) throw FrontNotPorted("a sample outside the knots");
        std::vector<double> vals(static_cast<size_t>(N * W * W));
        std::vector<int64_t> first(static_cast<size_t>(N * W));
        for (size_t q = 0; q < x.size(); q++) {
            const double xv = x[q];
            int64_t ell = search_right(knots, xv) - 1;
            ell = std::min(std::max<int64_t>(ell, d), n - 1);
            double h[4] = {1.0, 0.0, 0.0, 0.0}, hh[4];
            for (int j = 1; j <= d; j++) {
                for (int c = 0; c < j; c++) hh[c] = h[c];
                h[0] = 0.0;
                for (int nn = 1; nn <= j; nn++) {
                    const double xb = knots[static_cast<size_t>(ell + nn)];
                    const double xa = knots[static_cast<size_t>(ell + nn - j)];
                    const bool same = xb == xa;
                    const double wgt = hh[nn - 1] / (xb - xa);
                    h[nn - 1] = same ? h[nn - 1] : h[nn - 1] + wgt * (xb - xv);
                    h[nn] = same ? 0.0 : wgt * (xv - xa);
                }
            }
            for (int c = 0; c < W; c++) vals[q * W + static_cast<size_t>(c)] = h[c];
            first[q] = ell - d;
        }
        // `_design_matrix_band`, then `einsum("ij,sjk->sik", V, DM)` and the
        // `h ** -p` scaling
        std::vector<double> pps(static_cast<size_t>(N * W * W));  // (s, p, col)
        for (int64_t s2 = 0; s2 < N; s2++) {
            double DM[4][4] = {};
            // `_design_matrix_band_broken` on a broken wire: band column b of
            // segment s is basis seg_first[s] + b, and a sample on a break
            // knot can start its row up to d bases past it
            const int64_t base = broken ? seg_first[static_cast<size_t>(s2)] : s2;
            const int64_t off_max = broken ? d : 1;
            for (int i = 0; i < W; i++) {
                const int64_t off = first[static_cast<size_t>(s2 * W + i)] - base;
                if (off < 0 || off > off_max) throw FrontNotPorted("design-matrix span offset");
                for (int c = 0; c < W; c++) {
                    const int64_t col = c + off;
                    const double v = vals[static_cast<size_t>((s2 * W + i) * W + c)];
                    if (col >= W) {
                        if (v != 0.0) throw FrontNotPorted("design-matrix band");
                    } else {
                        DM[i][col] = v;
                    }
                }
            }
            const double hs = pw.h_per_seg[static_cast<size_t>(s2)];
            for (int i = 0; i < W; i++) {
                const double scale = std::pow(hs, -static_cast<double>(i));
                for (int k = 0; k < W; k++) {
                    double acc = 0.0;
                    for (int j = 0; j < W; j++) acc += V[i * W + j] * DM[j][k];
                    pps[static_cast<size_t>((s2 * W + i) * W + k)] = acc * scale;
                }
            }
        }
        for (const Kept &kb : kept) {
            b.wire_globals[w].push_back({kb.j, m_global});
            // the wings: segments seg_lo.. on an unbroken wire, and on a
            // broken one `_basis_support` (seg_first[s] <= j <= seg_first[s]
            // + d), ascending, basis j at band column j - seg_first[s]
            std::vector<int64_t> rows;
            if (broken) {
                for (int64_t s2 = 0; s2 < N; s2++)
                    if (seg_first[static_cast<size_t>(s2)] <= kb.j && kb.j <= seg_first[static_cast<size_t>(s2)] + d)
                        rows.push_back(s2);
            } else {
                for (int64_t s2 = std::max<int64_t>(0, kb.j - d); s2 < std::min<int64_t>(N, kb.j + 1); s2++)
                    rows.push_back(s2);
            }
            for (int a = 0; a < W; a++) {
                const bool on = static_cast<size_t>(a) < rows.size();
                const int64_t s2 = on ? rows[static_cast<size_t>(a)] : 0;
                const int64_t col = on ? kb.j - (broken ? seg_first[static_cast<size_t>(s2)] : s2) : 0;
                b.supp_seg.push_back(on ? seg_off + s2 : 0);
                for (int p2 = 0; p2 < W; p2++)
                    b.polys.push_back(on ? pps[static_cast<size_t>((s2 * W + p2) * W + col)] : 0.0);
            }
            if (kb.kind == 1) {
                junction_dirs[static_cast<size_t>(kb.junction)].push_back({m_global, kb.start ? 1.0 : -1.0});
                (kb.start ? b.start_dir : b.end_dir)[w] = m_global;
            }
            m_global++;
        }
    }
    b.n_basis = m_global;
    b.grounded_junction = grounded_junction;
    // `_node_gap_crossing_junctions`: the grounded junctions a node gap
    // names, with a wire below the interface, that are crossing junctions
    // (momwire#1282): each keeps its KCL row (`_kcl_row_junctions`)
    b.gap_crossing.assign(junctions.size(), false);
    {
        bool any_below = false;
        for (uint8_t v : b.below_wire) any_below = any_below || v != 0;
        // a TWO-RADIUS crossing deck (`_two_radius_crossing`, antennaknobs
        // plan U5) closes every crossing junction with its KCL row
        bool spread = false;
        for (double r : radii) spread = spread || r != radii[0];
        if (has_ground && any_below && spread)
            for (int64_t j : b.crossing)
                if (grounded_junction[static_cast<size_t>(j)]) b.gap_crossing[static_cast<size_t>(j)] = true;
        if (has_ground && any_below && !gap_members.empty())
            for (int64_t j : b.crossing) {
                if (!grounded_junction[static_cast<size_t>(j)]) continue;
                for (const auto &m : junctions[static_cast<size_t>(j)])
                    for (const auto &gm : gap_members)
                        if (m == gm) b.gap_crossing[static_cast<size_t>(j)] = true;
            }
    }
    std::vector<size_t> rows;
    for (size_t j = 0; j < junctions.size(); j++)
        if (!grounded_junction[j] || b.gap_crossing[j]) rows.push_back(j);
    b.n_kcl = static_cast<int64_t>(rows.size());
    b.kcl_A.assign(static_cast<size_t>(b.n_kcl * b.n_basis), 0.0);
    for (size_t r = 0; r < rows.size(); r++)
        for (const auto &ms : junction_dirs[rows[r]])
            b.kcl_A[r * static_cast<size_t>(b.n_basis) + static_cast<size_t>(ms.first)] = ms.second;
    return b;
}

void check_ports(const WireArgs &args) {
    const int64_t n_w = static_cast<int64_t>(args.polylines.size());
    if (args.feeds.empty() && args.node_gaps.empty())
        throw FrontValueError("feeds must contain at least one entry");
    for (size_t i = 0; i < args.feeds.size(); i++)
        if (!(0 <= args.feeds[i].wire && args.feeds[i].wire < n_w))
            throw FrontValueError("feeds[" + std::to_string(i) + "]: wire_index " +
                                  std::to_string(args.feeds[i].wire) + " out of range [0, " +
                                  std::to_string(n_w) + ")");
    // `check_junction_coincidence`: every member within
    // max(floor, 1e-3 of the shortest terminal segment) of the first
    for (const auto &group : args.junctions) {
        std::vector<const double *> anchors;
        double min_seg = 0.0;
        for (size_t q = 0; q < group.size(); q++) {
            const std::vector<double> &pl = args.polylines[static_cast<size_t>(group[q].first)];
            const std::vector<int64_t> &npe = args.n_per_edge[static_cast<size_t>(group[q].first)];
            const size_t m = pl.size() / 3;
            const double *a = group[q].second ? &pl[0] : &pl[3 * (m - 1)];
            const double *o = group[q].second ? &pl[3] : &pl[3 * (m - 2)];
            const double e[3] = {o[0] - a[0], o[1] - a[1], o[2] - a[2]};
            const int64_t count = group[q].second ? npe.front() : npe.back();
            const double len = std::sqrt((e[0] * e[0] + e[1] * e[1]) + e[2] * e[2]) /
                               static_cast<double>(std::max<int64_t>(count, 1));
            min_seg = q == 0 ? len : std::min(min_seg, len);
            anchors.push_back(a);
        }
        // the floor is `_JUNCTION_COINCIDENCE_FLOOR`; a deck the seam meshed
        // shares one node key, far inside any tolerance, so the check is
        // asked conservatively here and anything near it declines
        const double tol = 1e-3 * min_seg;
        for (size_t q = 1; q < anchors.size(); q++) {
            const double d[3] = {anchors[q][0] - anchors[0][0], anchors[q][1] - anchors[0][1],
                                 anchors[q][2] - anchors[0][2]};
            if (std::sqrt((d[0] * d[0] + d[1] * d[1]) + d[2] * d[2]) > tol)
                throw FrontNotPorted("junction-coincidence");
        }
    }
    // `normalize_node_gaps` (no junction ports)
    std::map<std::pair<int64_t, bool>, size_t> end_to_junction;
    for (size_t j = 0; j < args.junctions.size(); j++)
        for (const auto &m : args.junctions[j]) end_to_junction[m] = j;
    std::set<std::pair<int64_t, bool>> seen_members;
    std::set<size_t> seen_junctions;
    for (size_t i = 0; i < args.node_gaps.size(); i++) {
        const auto &gp = args.node_gaps[i];
        const std::string end = gp.at_start ? "start" : "end";
        const std::string at = "node_gaps[" + std::to_string(i) + "]: ";
        if (!(0 <= gp.wire && gp.wire < n_w))
            throw FrontValueError(at + "wire_index " + std::to_string(gp.wire) + " out of range [0, " +
                                  std::to_string(n_w) + ")");
        const std::pair<int64_t, bool> member{gp.wire, gp.at_start};
        auto it = end_to_junction.find(member);
        if (it == end_to_junction.end())
            throw FrontValueError(at + "the " + end + " of wire " + std::to_string(gp.wire) +
                                  " is not a member of any junction group \xe2\x80\x94 a series node gap "
                                  "lives at a junction; for a feed inside a wire use feeds=");
        const size_t j = it->second;
        if (args.junctions[j].size() < 2)
            throw FrontValueError(at + "junction " + std::to_string(j) +
                                  " has a single member \xe2\x80\x94 there is no through-current path "
                                  "to be in series with (a lone-end attachment is junction_ports=; a "
                                  "lone end standing in the ground plane is fed by feeds=(wire, "
                                  "arclength of that end, V), the ground-contact feed, momwire#1120)");
        if (seen_members.count(member))
            throw FrontValueError(at + "the " + end + " of wire " + std::to_string(gp.wire) +
                                  " is listed twice");
        if (seen_junctions.count(j) && args.junctions[j].size() == 2)
            throw FrontValueError(at + "junction " + std::to_string(j) +
                                  " already carries a node gap and joins only two wire ends, so a "
                                  "gap through the other member is the far side of the same cut "
                                  "\xe2\x80\x94 one series gap per two-wire junction (sum the EMFs "
                                  "into one)");
        seen_members.insert(member);
        seen_junctions.insert(j);
    }
}

std::vector<double> node_gap_columns(const WireArgs &args, const Basis &b) {
    const size_t n_g = args.node_gaps.size();
    std::vector<double> cols(static_cast<size_t>(b.n_basis) * n_g, 0.0);
    std::map<std::pair<int64_t, bool>, size_t> end_to_junction;
    for (size_t j = 0; j < args.junctions.size(); j++)
        for (const auto &m : args.junctions[j]) end_to_junction[m] = j;
    for (size_t p = 0; p < n_g; p++) {
        const auto &gp = args.node_gaps[p];
        const size_t j = end_to_junction.at({gp.wire, gp.at_start});
        if (b.grounded_junction[j] && !b.gap_crossing[j])
            throw FrontValueError("node_gaps[" + std::to_string(p) + "]: junction " +
                                  std::to_string(j) +
                                  " is grounded \xe2\x80\x94 a series gap between a wire and the "
                                  "ground stake is not supported (#151 grounds the node through "
                                  "the image instead)");
        const int64_t m = (gp.at_start ? b.start_dir : b.end_dir)[static_cast<size_t>(gp.wire)];
        if (m < 0) throw std::logic_error("a node gap with no directional basis");
        cols[static_cast<size_t>(m) * n_g + p] = gp.at_start ? 1.0 : -1.0;
    }
    return cols;
}

std::vector<double> port_columns(const WireArgs &args, const Geometry &g, const Basis &b) {
    (void)g;
    const int d = b.degree;
    const size_t n_f = args.feeds.size(), n_g = args.node_gaps.size(), n_p = n_f + n_g;
    std::vector<double> B(static_cast<size_t>(b.n_basis) * n_p, 0.0);
    for (size_t f = 0; f < n_f; f++) {
        const int64_t wi = args.feeds[f].wire;
        const std::vector<double> &knots = b.wire_knots[static_cast<size_t>(wi)];
        double s_f = args.feeds[f].arc;
        // the wire-end clip
        const double s_lo = knots[static_cast<size_t>(d)], s_hi = knots[knots.size() - d - 1];
        const double slack = 1e-9 * std::max(s_hi - s_lo, 1.0);
        if (s_lo - slack <= s_f && s_f < s_lo)
            s_f = s_lo;
        else if (s_hi < s_f && s_f <= s_hi + slack)
            s_f = s_hi;
        // `_bspline_design_matrix_dense([s_f], knots, d)[0]`
        const int64_t n = static_cast<int64_t>(knots.size()) - d - 1;
        if (!std::isfinite(s_f) || s_f < knots[static_cast<size_t>(d)] || s_f > knots[static_cast<size_t>(n)])
            throw FrontNotPorted("a feed off its wire's knots");
        int64_t ell = search_right(knots, s_f) - 1;
        ell = std::min(std::max<int64_t>(ell, d), n - 1);
        double h[4] = {1.0, 0.0, 0.0, 0.0}, hh[4];
        for (int j = 1; j <= d; j++) {
            for (int c = 0; c < j; c++) hh[c] = h[c];
            h[0] = 0.0;
            for (int nn = 1; nn <= j; nn++) {
                const double xb = knots[static_cast<size_t>(ell + nn)];
                const double xa = knots[static_cast<size_t>(ell + nn - j)];
                const bool same = xb == xa;
                const double wgt = hh[nn - 1] / (xb - xa);
                h[nn - 1] = same ? h[nn - 1] : h[nn - 1] + wgt * (xb - s_f);
                h[nn] = same ? 0.0 : wgt * (s_f - xa);
            }
        }
        std::vector<double> row(static_cast<size_t>(n), 0.0);
        for (int c = 0; c <= d; c++) row[static_cast<size_t>(ell - d + c)] = h[c];
        for (const auto &jm : b.wire_globals[static_cast<size_t>(wi)])
            B[static_cast<size_t>(jm.second) * n_p + f] = row[static_cast<size_t>(jm.first)];
    }
    const std::vector<double> gc = node_gap_columns(args, b);
    for (int64_t m = 0; m < b.n_basis; m++)
        for (size_t q = 0; q < n_g; q++)
            B[static_cast<size_t>(m) * n_p + n_f + q] = gc[static_cast<size_t>(m) * n_g + q];
    return B;
}

}  // namespace bspline
}  // namespace mw
