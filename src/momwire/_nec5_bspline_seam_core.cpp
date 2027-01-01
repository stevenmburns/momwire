// momwire#1517 step 1: the B-spline basis' answers to the seam --
// see `_nec5_bspline_seam_core.h`.
#include "_nec5_bspline_seam_core.h"
#include "_py_text.h"
#include "_near_interface_eval.h"  // `py_repr`
#include "_served_note.h"  // line 2's feed_break record (momwire#2407)

#if defined(_MSC_VER)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <stdexcept>

namespace mw {
namespace nec5 {

const BSplinePrepared &bspline_part(const Prepared &p) {
    const BSplinePrepared *b = dynamic_cast<const BSplinePrepared *>(p.engine.get());
    if (b == nullptr) throw std::logic_error("a preparation bspline's engine did not make");
    return *b;
}

BSplinePrepared &bspline_part(Prepared &p) {
    BSplinePrepared *b = dynamic_cast<BSplinePrepared *>(p.engine.get());
    if (b == nullptr) throw std::logic_error("a preparation bspline's engine did not make");
    return *b;
}

int bspline_degree(const std::string &basis) {
    return basis == "bs1" ? 1 : basis == "bs2" ? 2 : basis == "bs3" ? 3 : 0;
}

BSplineSeamEngine::BSplineSeamEngine(const std::string &basis) : degree_(bspline_degree(basis)) {
    if (degree_ == 0) throw std::invalid_argument("'" + basis + "' is not a B-spline basis");
    row_.name = basis;
    row_.cut_spelling = true;            // `_CUT_SPELLING = (BSplineSolver,)`
    row_.crossing_node_spelling = true;  // node gaps and junction ports
}

const SeamBasis &BSplineSeamEngine::basis() const { return row_; }

// BSplineSolver's row refuses none of `_check_basis_can_host`'s four.
void BSplineSeamEngine::check_can_host(const Deck &d, const Prepared &p, bool has_ground) const {
    (void)d;
    (void)p;
    (void)has_ground;
}

void BSplineSeamEngine::solver_arguments(const Deck &d, Prepared &p, bool has_ground) const {
    const SeamMesh &mesh = p.mesh;
    // `RazorSolver(wires=[])`'s twin: `BSplineSolver` refuses an empty census
    // the same way (every GW a phantom, momwire#1139)
    if (mesh.pieces.empty()) throw SeamRaised{"ValueError", "wires must be non-empty"};
    auto part = std::make_shared<BSplinePrepared>();
    BSplineFrontInputs &in = part->inputs;
    bool named = true;
    for (const SeamPiece &piece : mesh.pieces) {
        in.points.insert(in.points.end(), piece.points.begin(), piece.points.end());
        in.wire_points.push_back(piece.n_points());
        const std::vector<long long> edges = piece.edge_elements();
        in.n_per_edge.emplace_back(edges.begin(), edges.end());
        // `_serve`'s `wire_labels=[piece.labels ...]` (momwire#2111): the
        // card's tag, or every tag of a chain (momwire#2507)
        std::vector<int64_t> label;
        if (piece.tags.empty()) {
            named = named && piece.tag.fits_i64();
            label.push_back(named ? static_cast<int64_t>(piece.tag.i64()) : 0);
        } else {
            for (const Int &t : piece.tags) {
                named = named && t.fits_i64();
                label.push_back(named ? static_cast<int64_t>(t.i64()) : 0);
            }
        }
        in.labels.push_back(label);
    }
    if (!named) in.labels.clear();
    for (long long s : mesh.feeds)
        in.feeds.push_back({mesh.sites[static_cast<size_t>(s)].piece, mesh.sites[static_cast<size_t>(s)].arclength});
    for (long long s : mesh.gaps)
        in.node_gaps.push_back({mesh.sites[static_cast<size_t>(s)].piece,
                                mesh.sites[static_cast<size_t>(s)].end == SeamSite::at_start ? End::start : End::end});
    in.junctions = mesh.junctions;
    // momwire#1649 (`_solver_for`): the pieces cut at z = 0 are not asked
    for (size_t i = 0; i < mesh.pieces.size(); i++)
        if (mesh.pieces[i].cut_start || mesh.pieces[i].cut_end) in.exact_auto_skip.push_back(static_cast<int64_t>(i));
    bool uniform = true;
    for (const SeamPiece &piece : mesh.pieces)
        if (!(piece.radius == mesh.pieces[0].radius)) uniform = false;
    if (uniform) {
        in.radius.assign(1, mesh.pieces[0].radius);
    } else {
        for (const SeamPiece &piece : mesh.pieces) in.radius.push_back(piece.radius);
        in.radius_per_wire = true;
    }
    in.wavelength = p.wavelength;
    in.degree = degree_;
    in.exact_kernel_auto = degree_ == 2;
    // the extended kernel by default; over a buried wire served in part
    // (`extended_kernel_partial`), and the reduced kernel when EVERY wire is
    // below the plane
    long long below = 0;
    if (has_ground)
        for (const SeamPiece &piece : mesh.pieces)
            if (piece.zmin() < 0.0 - piece.touch_tol())
                below++;
    in.extended_kernel = !(below > 0 && below == static_cast<long long>(mesh.pieces.size()));
    if (!d.wire_conductivity.empty()) {
        in.has_conductivity = true;
        for (const SeamPiece &piece : mesh.pieces) {
            double sigma = std::numeric_limits<double>::quiet_NaN();
            for (const auto &tc : d.wire_conductivity)
                if (tc.first == piece.tag) {
                    sigma = tc.second;
                    break;
                }
            in.conductivity.push_back(sigma);
        }
    }
    if (!d.wire_distributed_rlc.empty()) {
        in.has_rlc = true;
        for (const SeamPiece &piece : mesh.pieces) {
            BSplineFrontInputs::RLC e;
            for (const auto &tr : d.wire_distributed_rlc)
                if (tr.first == piece.tag) {
                    e.kind = tr.second.kind == "series" ? 1 : 2;
                    e.r = tr.second.r;
                    e.l = tr.second.l;
                    e.c = tr.second.c;
                    break;
                }
            in.rlc.push_back(e);
        }
    }
    in.has_ground = has_ground;
    in.ground_z = 0.0;
    if (d.ground.kind == Ground::sommerfeld) {
        in.ground_eps_given = true;
        in.ground_eps_r = p.medium_eps_r;
        in.ground_sigma = p.medium_sigma;
    }
    p.engine = std::move(part);
}

namespace {

// The seam's arguments as the constructor's wire-indexed ones.
bspline::WireArgs wire_args(const BSplineFrontInputs &in) {
    bspline::WireArgs wa;
    size_t at = 0;
    for (size_t w = 0; w < in.n_per_edge.size(); w++) {
        const size_t n = static_cast<size_t>(3 * in.wire_points[w]);
        wa.polylines.emplace_back(in.points.begin() + at, in.points.begin() + at + n);
        at += n;
        std::vector<int64_t> row(in.n_per_edge[w].begin(), in.n_per_edge[w].end());
        wa.n_per_edge.push_back(row);
    }
    wa.radius = in.radius;
    wa.radius_per_wire = in.radius_per_wire;
    wa.has_conductivity = in.has_conductivity;
    wa.conductivity = in.conductivity;
    wa.has_rlc = in.has_rlc;
    for (const auto &e : in.rlc) wa.rlc.push_back({e.kind, e.r, e.l, e.c, e.skin});
    for (const auto &f : in.feeds) wa.feeds.push_back({f.wire, f.arc, f.load, f.load_only});
    for (const auto &g : in.node_gaps) wa.node_gaps.push_back({g.wire, g.end == End::start});
    wa.labels = in.labels;
    wa.junctions_given = !in.junctions.empty();
    for (const auto &g : in.junctions) {
        std::vector<std::pair<int64_t, bool>> mm;
        for (const auto &e : g) mm.push_back({e.first, e.second == End::start});
        wa.junctions.push_back(mm);
    }
    return wa;
}

// `configure_loading`'s conductivity check: a finite entry at or below zero
// raises `ValueError(f"wire_conductivity[{w}] must be > 0 S/m, got {c}")`
// (momwire#1615), the first such wire's. Empty when every entry passes. The
// deck reader refuses LD 5 at or below zero at the card, so no deck reaches
// it today; the sentence is Python's all the same. A ValueError, not a
// refusal: it escapes to the INTERNAL ERROR frame, as the others here do.
std::string loading_value_error(const bspline::WireArgs &wa) {
    if (wa.has_conductivity)
        for (size_t w = 0; w < wa.conductivity.size(); w++) {
            const double c = wa.conductivity[w];
            if (std::isfinite(c) && c <= 0.0)
                return "wire_conductivity[" + std::to_string(w) + "] must be > 0 S/m, got " +
                       ::ni_eval::py_repr(c);
        }
    return std::string();
}

}  // namespace

SeamEngine::Built BSplineSeamEngine::build(Prepared &p) const {
    BSplinePrepared &part = bspline_part(p);
    const BSplineFrontInputs &in = part.inputs;
    Built b;
    const auto decline = [&](const std::string &why) {
        part.front.reset();
        b.kind = Built::declined;
        b.message = "front:" + why;
        b.unsolved = true;
        return b;
    };
    // step 1's scope (momwire#1517): free space; ground is step 3

    auto fr = std::make_shared<BSplineFront>();
    fr->args = wire_args(in);
    // `exact_kernel="auto"` (`_resolve_exact_kernel_auto`) on the front as
    // formed so far: on when the route serves it and some segment it can
    // correct is shorter than 3 radii -- every segment, a buried one included
    // (momwire#2418) -- or the error estimate at a reduced-kernel node gap or
    // `feed_break` break exceeds `EXACT_KERNEL_AUTO_GAP_ERROR` -- a buried one
    // `EXACT_KERNEL_AUTO_BURIED_GAP_ERROR`, momwire#2498 -- (a break's
    // segments asked where `break_segment_asked`, momwire#2407). A coaxial line
    // across a radius step takes its cross job in `add_exact_correction`.
    const auto auto_kernel = [&in](const BSplineFront &f) {
        if (!in.exact_kernel_auto) return false;  // `exact_kernel=False`
        // `_solved_wires`: the skipped seam pieces as solved wires
        std::vector<uint8_t> skip(f.args.polylines.size(), 0);
        for (size_t w = 0; w < skip.size(); w++) {
            const int64_t input = f.dedup.active ? f.dedup.kept[w] : static_cast<int64_t>(w);
            for (int64_t k : in.exact_auto_skip)
                if (k == input) skip[w] = 1;
        }
        // momwire#2418: every segment, a buried one included (bs2 corrects
        // both media's coaxial pairs); else the node gaps' error estimate
        if (bspline::exact_kernel_auto(f.geom, f.radii, nullptr, &skip)) return true;
        // `omega` and `k` as below (`self.k`), and `_buried_medium()`'s k_m
        const double c = 1.0 / std::sqrt(BSPLINE_EPS * BSPLINE_MU);
        const double omega = (2.0 * 3.141592653589793) * (c / in.wavelength);
        const double k = omega / c;
        double k_below = 0.0;
        if (f.buried)
            k_below = std::abs(bspline::buried_medium(in.ground_eps_r, in.ground_sigma, omega, BSPLINE_EPS, k).k_m);
        std::vector<std::pair<int64_t, bool>> gaps;
        for (const auto &gp : f.args.node_gaps) gaps.emplace_back(gp.wire, gp.at_start);
        const bspline::GapEstimate est = bspline::exact_kernel_gap_estimate(
            f.geom, f.radii, gaps, f.args.junctions, f.buried ? &f.basis.below_wire : nullptr, &skip,
            in.extended_kernel, k, k_below, f.feed_breaks.empty() ? nullptr : &f.feed_breaks);
        return bspline::exact_kernel_gap_engages(est);
    };
    try {
        fr->dedup = bspline::drop_duplicated_wires(fr->args);
        // momwire#2222: `BSplineSolver.__init__`'s order, the dedup first
        if (in.has_ground) bspline::soil_free_ends(fr->args, in.ground_z);
        bspline::check_ports(fr->args);
        // momwire#2407 (`feed_break`, read from the requested set as the
        // solver reads its flag): each point feed at a segment centre has
        // that segment solved as two halves (`_feed_refine_sites`), and every
        // point feed on an interior knot of the solved mesh puts a C0 break
        // in the basis there (`_feed_break_sites`). Off, neither is formed:
        // the geometry and the basis of the flag-off route, bit for bit.
        // At degree 1 a knot is C0 already and Python forms neither
        // (`_feed_break_runs`' `degree >= 2`).
        const bool feed_break = ::ni_eval::requested_features().feed_break && in.degree >= 2;
        bspline::FeedRefine refine;
        if (feed_break) {
            // every short port kept for now: the guard is decided below, on
            // the front as broken (`_feed_refine_sites`' order)
            refine = bspline::feed_refine_sites(fr->args, /*keep_short=*/true);
            // a declined port is solved without the break, as Python solves
            // it (whose FeedBreakDeclined advisory, written only when the
            // feature was asked for, this copy does not write)
        }
        fr->radii = fr->args.radius;
        if (!fr->args.radius_per_wire) fr->radii.assign(fr->args.polylines.size(), fr->args.radius[0]);
        std::vector<std::pair<int64_t, bool>> gap_members;
        for (const auto &gp : fr->args.node_gaps) gap_members.emplace_back(gp.wire, gp.at_start);
        // the solved mesh, the breaks and the basis `refine` gives
        const auto form = [&](const bspline::FeedRefine &r) {
            fr->geom = bspline::build_geometry(fr->args.polylines, fr->args.n_per_edge,
                                               r.sites.empty() ? nullptr : &r.sites);
            fr->feed_breaks =
                feed_break ? bspline::feed_break_sites(fr->args, fr->geom, r) : bspline::WireSites();
            fr->basis = bspline::build_basis(fr->geom, fr->args.polylines, fr->args.junctions, fr->radii,
                                             in.has_ground, in.ground_z, in.degree, in.has_ground && in.ground_eps_given,
                                             gap_members, fr->args.labels.empty() ? nullptr : &fr->args.labels,
                                             fr->feed_breaks.empty() ? nullptr : &fr->feed_breaks);
            // a wire below the interface (momwire#1517 step 4): the buried
            // fill, wholly below so far (step 4a)
            fr->buried = false;
            for (uint8_t v : fr->basis.below_wire) fr->buried = fr->buried || v != 0;
        };
        form(refine);
        // momwire#2407's guard (`FEED_BREAK_MIN_H_OVER_A`) holds only where
        // the exact kernel does not run: with short ports kept, "auto" is
        // asked on that front, and when it stays off they are declined
        // together and the front formed again without them
        // (`_feed_break_kernel_runs`; at degree 3 the kernel is off and every
        // short port is declined).
        if (refine.short_kept && !auto_kernel(*fr)) {
            refine = bspline::feed_refine_sites(fr->args, /*keep_short=*/false);
            form(refine);
        }
        // whether the break acts, for line 2 (`_served.record_feature`)
        if (feed_break) served::feed_break(!fr->feed_breaks.empty());
        // a crossing junction's ports are its own
        // (`_node_gap_crossing_junctions`), so before the port columns
        if (fr->buried && !partial_buried) {
            const auto &cj = fr->basis.crossing;
            if (cj.empty()) {
                // wires on both sides with no crossing node: the transmitted
                // blocks (step 4c), filled over the below->above grid
                // (`_somm_transmitted_core`, momwire#1718 S12)
            } else {
                // a two-radius node (antennaknobs plan U5) and a node gap on
                // a crossing node keep the junction's KCL row (`build_basis`'
                // `gap_crossing`, momwire#1282 / #1569); the two-radius
                // blocks are `crossing_serve`'s
            }
        }
        fr->B = bspline::port_columns(fr->args, fr->geom, fr->basis);
    } catch (const bspline::FrontNotPorted &e) {
        // a NotImplementedError in Python's words (the crossing serve's
        // scope) is `_prepare`'s refusal, raised in Python where the basis
        // builds its junctions in the solve (census 11-17); the rest decline
        if (e.python) {
            b.kind = Built::refused;
            b.error_kind = "NotImplementedError";
            b.message = e.what();
            return b;
        }
        return decline(std::string("bspline-") + e.what());
    } catch (const bspline::FrontStandOffFloor &e) {
        // `_prepare` refuses StandOffFloorError by name
        b.kind = Built::refused;
        b.error_kind = "ValueError";
        b.message = e.what();
        return b;
    } catch (const bspline::FrontDuplicateWire &e) {
        // `_prepare` refuses a ValueError carrying `duplicate` in the deck's
        // GW tags (momwire#2107). The NEC-4.2 slot's bs2 route builds through
        // this engine with no NEC-5 mesh, and keeps the ValueError.
        if (p.mesh.pieces.size() <= std::max(e.copy, e.twin)) {
            b.kind = Built::raised;
            b.error_kind = "ValueError";
            b.message = e.what();
            return b;
        }
        b.kind = Built::refused;
        b.error_kind = "ValueError";
        b.message = duplicate_wire_refusal(p.mesh, e.copy, e.twin, e.why);
        return b;
    } catch (const bspline::FrontValueError &e) {
        // Python's ValueError, which escapes to the INTERNAL ERROR frame
        b.kind = Built::raised;
        b.error_kind = "ValueError";
        b.message = e.what();
        return b;
    } catch (const std::invalid_argument &e) {  // `_build_geometry`'s zero-length edge
        b.kind = Built::raised;
        b.error_kind = "ValueError";
        b.message = e.what();
        return b;
    }
    fr->n_ports = static_cast<int64_t>(fr->args.feeds.size() + fr->args.node_gaps.size());
    {
        const std::string why = loading_value_error(fr->args);
        if (!why.empty()) {
            b.kind = Built::raised;
            b.error_kind = "ValueError";
            b.message = why;
            return b;
        }
    }
    fr->loading.has_conductivity = fr->args.has_conductivity;
    fr->loading.conductivity = fr->args.conductivity;
    fr->loading.has_rlc = fr->args.has_rlc;
    for (const auto &e : fr->args.rlc) {
        razor::WireRLC r;
        r.kind = static_cast<razor::WireRLC::Kind>(e.kind);
        r.r = e.r;
        r.l = e.l;
        r.c = e.c;
        r.skin = e.skin;
        fr->loading.rlc.push_back(r);
    }
    // `exact_kernel="auto"` (`_resolve_exact_kernel_auto`), on the front as
    // formed (`auto_kernel`)
    fr->exact_kernel = auto_kernel(*fr);
    // `self.c = 1 / np.sqrt(self.eps * self.mu)`, `freq = c / wavelength`,
    // `omega = 2 * np.pi * freq`, `k = omega / c`
    fr->c = 1.0 / std::sqrt(BSPLINE_EPS * BSPLINE_MU);
    const double freq = fr->c / in.wavelength;
    fr->omega = (2.0 * 3.141592653589793) * freq;
    fr->k = fr->omega / fr->c;
    fr->extended_kernel = in.extended_kernel;
    fr->has_ground = in.has_ground;
    fr->ground_z = in.ground_z;
    // the Sommerfeld composition (`ground_model="sommerfeld"`)
    fr->compose = in.has_ground && in.ground_eps_given;
    if (fr->compose && !fr->buried) {
        // `_Z_sommerfeld_remainder`'s own check (a ValueError in the fill)
        double zl = INFINITY, zr = INFINITY;
        for (int64_t q = 0; q < fr->geom.n_segs_total; q++) {
            zl = std::min(zl, fr->geom.seg_l[3 * static_cast<size_t>(q) + 2]);
            zr = std::min(zr, fr->geom.seg_r[3 * static_cast<size_t>(q) + 2]);
        }
        const double zmin = std::min(zl, zr) - fr->ground_z;
        if (zmin < -1e-12) {
            b.kind = Built::raised;
            b.error_kind = "ValueError";
            b.message = std::string("ground_model='sommerfeld' requires every wire at or above ground_z (min "
                                    "height above plane: ") +
                        ::mw::pytext::py_format_g(zmin, 3) + ")";
            return b;
        }
    }
    fr->ground_eps_r = in.ground_eps_r;
    fr->ground_sigma = in.ground_sigma;

    part.front = std::move(fr);
    return b;
}

SeamResult bspline_seam(const std::string &latin1_text, bool open_end, bool partial_buried,
                        const std::string &basis) {
    BSplineSeamEngine engine(basis);
    engine.partial_buried = partial_buried;
    return seam(latin1_text, engine, open_end);
}

}  // namespace nec5
}  // namespace mw
