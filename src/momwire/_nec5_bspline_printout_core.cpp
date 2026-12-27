// momwire#1517 step 1: bs2's answers to the run half -- see
// `_nec5_bspline_printout_core.h`.
#include <chrono>
#include "_nec5_bspline_printout_core.h"

#include "_bend_bs2_core.h"

#if defined(_MSC_VER)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#endif

#include "_somm_grid_core.h"
#include "_near_interface_eval.h"  // the requested fill-reuse features
#include "_served_note.h"
#include "_bspline_crossing_core.h"  // the keyed cross family's counters (momwire#2237)
#include "_bspline_close_pairs_inline.h"  // the close off-edge pairs (momwire#2296)

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace mw {
namespace nec5 {

namespace {

const BSplineFront &front_of(const Prepared &p) {
    const BSplinePrepared &part = bspline_part(p);
    if (!part.front) throw PrintoutDecline{"bspline: no front (released or never built)"};
    return *part.front;
}

// The spline expansion at the walk's subdivided arcs
// (`currents_at_knots(coeffs, arcs)` for one solved wire).
class SplineSampler final : public CurrentSampler {
  public:
    SplineSampler(const BSplineFront &fr, const std::vector<cd> &coeffs) : fr_(fr), coeffs_(coeffs) {}
    std::vector<cd> at(std::size_t w, const WireWalk &ww, const std::vector<double> &arcs) const override {
        (void)w;
        return bspline::spline_eval_wire(fr_.basis, fr_.geom, coeffs_, static_cast<std::size_t>(ww.solved),
                                         arcs, false);
    }
    // `BSplineSolver._far_halved` (momwire#1664)
    std::vector<int64_t> halved(std::size_t w, const WireWalk &ww) const override {
        (void)w;
        return far_halved_of(fr_.geom.per_wire.at(static_cast<std::size_t>(ww.solved)).inserted_knots);
    }

  private:
    const BSplineFront &fr_;
    const std::vector<cd> coeffs_;
};

// `BSplineSolver._add_close_pair_correction` (momwire#2296): the close
// off-edge pairs' graded-minus-product moments, assembled into Z after the
// direct fill (`_close_pair_census` labels each segment with its edge, as
// `_same_edge_slices` orders them, and reads `_seg_radius`).
void add_close_pairs(std::vector<cd> &Z, const BSplineFront &fr, const bspline::FillParams &fp) {
    const bspline::Geometry &g = fr.geom;
    const int64_t n = g.n_segs_total;
    std::vector<int64_t> edge_of(static_cast<size_t>(n));
    std::vector<double> a_row(static_cast<size_t>(n));
    int64_t e = 0;
    for (size_t w = 0; w < g.per_wire.size(); w++) {
        const bspline::WireGeometry &pw = g.per_wire[w];
        const int64_t base = g.seg_offsets[w];
        for (size_t ie = 0; ie + 1 < pw.edge_offsets.size(); ie++, e++)
            for (int64_t s = pw.edge_offsets[ie]; s < pw.edge_offsets[ie + 1]; s++)
                edge_of[static_cast<size_t>(base + s)] = e;
        for (int64_t s = 0; s < pw.n_total; s++) a_row[static_cast<size_t>(base + s)] = fr.radii[w];
    }
    std::vector<int64_t> I, J;
    const std::vector<uint8_t> owned(static_cast<size_t>(n), 1);
    bspline::close_pairs::census(g.seg_l.data(), g.seg_r.data(), edge_of.data(), a_row.data(), n, I, J,
                                 fp.close_pairs_exact ? owned.data() : nullptr);
    if (I.empty()) return;
    std::vector<int64_t> rows, cols;
    std::vector<cd> vals;
    bspline::close_pairs::triplets(g.seg_l.data(), g.seg_r.data(), g.tangents.data(), a_row.data(), n, I, J,
                                   fr.basis.supp_seg.data(), fr.basis.polys.data(), fr.basis.n_basis,
                                   fr.basis.degree, fp.k, fp.n_qp_pair, fp.extended_kernel, fr.omega, BSPLINE_EPS,
                                   BSPLINE_MU, rows, cols, vals);
    bspline::close_pairs::scatter(Z.data(), fr.basis.n_basis, rows, cols, vals);
}

// `BSplineSolver._add_bend_exact_kernel` (momwire#2497): Z += the Galerkin
// assembly of (exact - base) moments over the near non-coaxial pairs, on the
// plan of `_bend_exact_kernel_bs2` (`_bend_bs2_core.h`). The plan is
// geometry and basis only and comes from the process-wide store
// (`bend_bs2::plan_for`): each FR step is its own run with its own front,
// so the store is what lets a sweep build it once. The moments are per
// wavenumber.
void add_bend_exact_kernel(std::vector<cd> &Z, const BSplineFront &fr) {
    const bspline::Geometry &g = fr.geom;
    std::vector<double> seg_a;  // `_seg_radius`
    for (size_t w = 0; w < g.per_wire.size(); w++)
        seg_a.insert(seg_a.end(), static_cast<size_t>(g.per_wire[w].n_total), fr.radii[w]);
    const std::shared_ptr<const bend_bs2::Plan> plan =
        bend_bs2::plan_for(g.seg_l.data(), g.seg_r.data(), g.tangents.data(), seg_a.data(), g.n_segs_total,
                           fr.basis.supp_seg.data(), fr.basis.polys.data(), fr.basis.n_basis, fr.basis.degree + 1, 0);
    if (plan->n_pairs == 0) return;
    const std::vector<cd> dN = bend_bs2::moment_difference(*plan, fr.k, fr.extended_kernel, 0);
    bend_bs2::apply(*plan, dN, fr.omega, BSPLINE_EPS, BSPLINE_MU, Z.data());
}

// Each segment's edge label and radius, as `add_close_pairs` reads them.
void close_pair_labels(const BSplineFront &fr, std::vector<int64_t> &edge_of, std::vector<double> &a_row) {
    const bspline::Geometry &g = fr.geom;
    edge_of.assign(static_cast<size_t>(g.n_segs_total), 0);
    a_row.assign(static_cast<size_t>(g.n_segs_total), 0.0);
    int64_t e = 0;
    for (size_t w = 0; w < g.per_wire.size(); w++) {
        const bspline::WireGeometry &pw = g.per_wire[w];
        const int64_t base = g.seg_offsets[w];
        for (size_t ie = 0; ie + 1 < pw.edge_offsets.size(); ie++, e++)
            for (int64_t s = pw.edge_offsets[ie]; s < pw.edge_offsets[ie + 1]; s++)
                edge_of[static_cast<size_t>(base + s)] = e;
        for (int64_t s = 0; s < pw.n_total; s++) a_row[static_cast<size_t>(base + s)] = fr.radii[w];
    }
}

// `_near_image_edge_blocks`' rule (the fill core's `near_image_edge`):
// each segment of an edge flat above the plane whose image is nearer than
// half its shortest segment is labelled with the edge's first segment.
std::vector<int64_t> near_image_skip(const BSplineFront &fr, double gz) {
    const bspline::Geometry &g = fr.geom;
    std::vector<int64_t> skip(static_cast<size_t>(g.n_segs_total), -1);
    for (size_t w = 0; w < g.per_wire.size(); w++) {
        const bspline::WireGeometry &pw = g.per_wire[w];
        const double a_w = fr.radii[w];
        for (size_t e = 0; e + 1 < pw.edge_offsets.size(); e++) {
            const int64_t s0 = g.seg_offsets[w] + pw.edge_offsets[e], s1 = g.seg_offsets[w] + pw.edge_offsets[e + 1];
            const std::vector<double> &arc = pw.edge_arc_edges[e];
            const double h = g.seg_l[3 * static_cast<size_t>(s0) + 2] - gz;
            const double atol = std::max(a_w, 1e-12);
            bool flat = true;
            for (int64_t s = s0; s < s1; s++)
                for (double z : {g.seg_l[3 * static_cast<size_t>(s) + 2], g.seg_r[3 * static_cast<size_t>(s) + 2]})
                    if (!(std::fabs((z - gz) - h) <= atol + 0.0 * std::fabs(h))) flat = false;
            if (!flat || h <= 0.0) continue;
            double delta = arc[1] - arc[0];
            for (size_t i = 1; i + 1 < arc.size(); i++) delta = std::min(delta, arc[i + 1] - arc[i]);
            if (delta <= 0.5 * (2.0 * h)) continue;
            for (int64_t s = s0; s < s1; s++) skip[static_cast<size_t>(s)] = s0;
        }
    }
    return skip;
}

// One class of `_add_close_pair_buried_correction` / the image correction:
// the census pairs whose two segments `keep` admits, their terms at k
// (real when its imaginary part is zero, as the Python binding dispatches),
// weighted, combined and scattered.
void close_pair_class(std::vector<cd> &Z, const BSplineFront &fr, const bspline::FillParams &fp,
                      const std::vector<double> &a_row, const std::vector<int64_t> &I0,
                      const std::vector<int64_t> &J0, const std::vector<uint8_t> *keep, bool image, cd k, cd eps,
                      bool ek, cd coef, double scale) {
    const bspline::Geometry &g = fr.geom;
    std::vector<int64_t> I, J;
    for (size_t p = 0; p < I0.size(); p++)
        if (keep == nullptr || ((*keep)[static_cast<size_t>(I0[p])] && (*keep)[static_cast<size_t>(J0[p])])) {
            I.push_back(I0[p]);
            J.push_back(J0[p]);
        }
    if (I.empty()) return;
    std::vector<double> src_l(g.seg_l), src_r(g.seg_r);
    if (image)
        for (size_t s = 0; s < a_row.size(); s++) {
            src_l[3 * s + 2] = 2 * fr.ground_z - g.seg_l[3 * s + 2];
            src_r[3 * s + 2] = 2 * fr.ground_z - g.seg_r[3 * s + 2];
        }
    std::vector<int64_t> pi, pj, rows, cols, pidx;
    std::vector<cd> sA, sP, w_A, w_P, vals;
    const int64_t n = g.n_segs_total;
    if (k.imag() == 0.0)
        bspline::close_pairs::terms(g.seg_l.data(), g.seg_r.data(), src_l.data(), src_r.data(), a_row.data(), n, I,
                                    J, fr.basis.supp_seg.data(), fr.basis.polys.data(), fr.basis.n_basis,
                                    fr.basis.degree, k.real(), fp.n_qp_pair, fp.ladder, ek, pi, pj, rows, cols, pidx,
                                    sA, sP);
    else
        bspline::close_pairs::terms(g.seg_l.data(), g.seg_r.data(), src_l.data(), src_r.data(), a_row.data(), n, I,
                                    J, fr.basis.supp_seg.data(), fr.basis.polys.data(), fr.basis.n_basis,
                                    fr.basis.degree, k, fp.n_qp_pair, fp.ladder, ek, pi, pj, rows, cols, pidx, sA,
                                    sP);
    bspline::close_pairs::weights(g.tangents.data(), pi, pj, image, coef, w_A, w_P);
    bspline::close_pairs::combine(pidx, sA, sP, w_A, w_P, fr.omega, eps, BSPLINE_MU, scale, vals);
    bspline::close_pairs::scatter(Z.data(), fr.basis.n_basis, rows, cols, vals);
}

// `_add_close_pair_image_correction` over a PEC ground or the Sommerfeld
// composition's exact image (C2), after the image term.
void add_close_pair_images(std::vector<cd> &Z, const BSplineFront &fr, const bspline::FillParams &fp, cd coef) {
    std::vector<int64_t> edge_of;
    std::vector<double> a_row;
    close_pair_labels(fr, edge_of, a_row);
    const std::vector<int64_t> skip = near_image_skip(fr, fr.ground_z);
    std::vector<int64_t> I, J;
    bspline::close_pairs::census_image(fr.geom.seg_l.data(), fr.geom.seg_r.data(), a_row.data(),
                                       fr.geom.n_segs_total, fr.ground_z, skip.data(), I, J, true);
    close_pair_class(Z, fr, fp, a_row, I, J, nullptr, true, cd(fp.k, 0.0), cd(BSPLINE_EPS, 0.0),
                     fp.extended_kernel, coef, -1.0);
}

}  // namespace

Solved bspline_solve_front(const BSplineFront &fr, const razor::Lapack &lapack, const bspline::SymLapack &sym,
                           const NumpyLinalg &np, std::vector<cd> *Z_out, std::vector<double> *B_out,
                           bool sweep_shared) {
    if (np.dsyrk == nullptr) throw PrintoutDecline{"bspline: no dsyrk for the assembler"};
    if (np.host.zgemm != nullptr) throw PrintoutDecline{"bspline: the host BLAS route is not ported"};
    bspline::FillParams fp;
    fp.k = fr.k;
    fp.degree = fr.basis.degree;
    fp.n_qp_pair = 8;
    fp.ladder = bspline::default_ladder(8);
    fp.n_qp_same_edge = 4;
    fp.extended_kernel = fr.extended_kernel;
    fp.close_pairs_exact = fr.exact_kernel;
    // the one fill-reuse switch, as the executable requested it: the census
    // and the same-edge Toeplitz form together (momwire#2063, #1809), as
    // `BSplineSolver` sets `_reuse_on` and `_offset_reuse`
    fp.pair_reuse = ni_eval::requested_features().pair_reuse;
    fp.offset_reuse = fp.pair_reuse;
    // `_compute_Z_operator`: the dense tensor within `swept_mem_mb` (256),
    // else the chunked fill; a deck with a wire below the plane takes the
    // buried fill (`_compute_Z_operator_buried`) at the buried pair-order
    // ladder (`BURIED_PAIR_ORDER_LADDER`)
    std::vector<cd> Z;
    if (!fr.buried) {
        // `_reuse_plan(geom)`: the census of the free-space fill, which the
        // Sommerfeld remainder's own plan (momwire#2063 step 2b) waits on
        // with its image block over a ground (momwire#2063 step 2a), the
        // values the direct fill evaluates held for the image fill
        fp.image = fr.has_ground;
        fp.image_gz = fr.ground_z;
        fp.held = std::make_shared<bspline::FillParams::HeldValues>();
        std::string why;
        fp.plan = bspline::reuse_plan(fr.geom, fr.radii, fp, &why);
        // the served note's outcome for this solve (`_served.record_fill`):
        // a plan is what the fill below reads, Python's `reused > 0`
        if (fp.pair_reuse) served::pair_reuse(fp.plan != nullptr, why);
        // `_serve._port_solution` with a sweep state (`sweep_shared`) reads
        // its same-edge blocks from the sweep's hoisted prep, the same doubles
        // the one-point fill forms, so it moves no byte here
        (void)sweep_shared;
    }
    if (fr.buried) {
        // the buried fill reads no `pair_reuse` plan (`_decline_unread_plan`);
        // the switch reads its same-edge blocks in their Toeplitz form, and
        // keys the crossing serve's cross family (momwire#2237 step 6)
        // `BURIED_PAIR_ORDER_LADDER` (momwire#1752 S2); the order is the free-space 8
        // (`DEFAULT_N_QP_PAIR`, one for every deck since momwire#2374)
        fp.ladder = {{4.0, 4}};
        // the served note's outcome for this solve, as
        // `BSplineSolver._compute_Z_operator_buried` decides it: keyed, else
        // declined by a main sandwich, else the buried fill's reason
        // (`bspline.BURIED_REUSE_UNREAD` / `BURIED_CROSS_DECLINED`)
        const bspline::CrossTripleRoutes before = bspline::cross_triple_routes();
        try {
            Z = bspline::fill_buried(fr.geom, fr.basis, fr.radii, fp, fr.omega, BSPLINE_EPS, BSPLINE_MU, fr.ground_z,
                                     fr.ground_eps_r, fr.ground_sigma, 3, 256, np);
            if (fp.pair_reuse) {
                const bspline::CrossTripleRoutes after = bspline::cross_triple_routes();
                if (after.keyed_main_splits > before.keyed_main_splits)
                    served::pair_reuse(true, "", served::CROSS_KEYED);
                else if (after.keyed_declined > before.keyed_declined)
                    served::pair_reuse(false, "the buried cross family repeats too little to key");
                else
                    served::pair_reuse(false, "the buried fill does not read the hint");
            }
        } catch (const bspline::FrontNotPorted &e) {
            throw PrintoutDecline{std::string("bspline: ") + e.what()};
        } catch (const bspline::FrontValueError &e) {
            // the buried plan's grazing refusal, Python's ValueError (the
            // run half refuses it by name, `_refuse_if_grazing`)
            throw PrintoutRaise{"ValueError", e.what()};
        }
    } else if (bspline::dense_tensor_fits(fp.degree, fr.geom.n_segs_total, fp.swept_mem_mb)) {
        // the tensor route (`_compute_Z_operator`); under a plan its Z is
        // assembled from the class values, the tensor never written
        // (`_tensor_reuse_Z`, momwire#2063)
        if (fp.plan && fp.degree <= 2) {
            Z = bspline::compute_Z_tensor_reuse(fr.geom, fr.basis, fr.radii, fp, fr.omega, BSPLINE_EPS, BSPLINE_MU);
        } else {
            const bspline::CArray J = bspline::build_J_blocks(fr.geom, fr.radii, fp);
            Z = bspline::assemble_Z(J, fr.basis, fr.geom, fr.omega, BSPLINE_EPS, BSPLINE_MU, np.dsyrk);
        }
    } else {
        Z = bspline::compute_Z_chunked(fr.geom, fr.basis, fr.radii, fp, fr.omega, BSPLINE_EPS, BSPLINE_MU, 256.0);
    }
    // `_add_close_pair_correction` (momwire#2296), after the direct fill
    if (!fr.buried) add_close_pairs(Z, fr, fp);
    // `_add_exact_kernel_correction` (after the fill, before the loading)
    if (fr.exact_kernel && !fr.buried)
        bspline::add_exact_correction(Z, fr.geom, fr.basis, fr.radii, fp, fr.omega, BSPLINE_EPS, BSPLINE_MU, 256.0);
    // `_bend_exact_kernel_fill` (momwire#2497): on exactly the fills the
    // coaxial correction acts on, after it, on the free-space block (an image
    // pair keeps the fill's kernel). Python steps aside on a buried deck and
    // where the kernel is off; there this copy adds nothing either, and
    // writes no BendExactKernelDeclined advisory (as feed_break's declined
    // port, `BSplineSeamEngine::build`).
    if (fr.exact_kernel && !fr.buried && ni_eval::requested_features().bend_exact_kernel)
        add_bend_exact_kernel(Z, fr);
    // the ground's image term (`_accumulate_Z_image_chunked`)
    if (fr.has_ground && !fr.buried) {
        bspline::ImageGround gr;
        gr.ground_z = fr.ground_z;
        cd eps_t;
        if (fr.compose) {
            // `eps_tilde`: complex(float(eps_r), -float(sigma) / (omega * eps0));
            // C2 = (eps_t - 1.0) / (eps_t + 1.0), CPython's complex arithmetic
            eps_t = cd(fr.ground_eps_r, (-fr.ground_sigma) / (fr.omega * BSPLINE_EPS));
            gr.compose = true;
            gr.c2 = somm_core::py_quot(cd(eps_t.real() - 1.0, eps_t.imag() - 0.0),
                                       cd(eps_t.real() + 1.0, eps_t.imag() + 0.0));
        }
        bspline::accumulate_image(Z, fr.geom, fr.basis, fr.radii, fp, fr.omega, BSPLINE_EPS, BSPLINE_MU, gr, 256.0, np);
        // `Z -= remainder.evaluate(supp_seg, polys)`
        if (fr.compose)
            bspline::subtract_sommerfeld_remainder(Z, fr.geom, fr.basis, fr.ground_z, eps_t, fr.k, fr.omega,
                                                   BSPLINE_MU, 3, np, &fp, &fr.radii);
        // `_add_close_pair_image_correction` (momwire#2296)
        add_close_pair_images(Z, fr, fp, fr.compose ? gr.c2 : cd(1.0, 0.0));
    }
    // `_apply_loading(Z)`: the distributed series loading, last
    if (fr.loading.active()) {
        BSplineFront &mf = const_cast<BSplineFront &>(fr);
        if (!mf.has_gram) {
            mf.gram = bspline::loading_gram(fr.geom, fr.basis, np);
            mf.has_gram = true;
        }
        bspline::add_wire_scaled(Z, fr.basis.n_basis, fr.gram,
                                 razor::series_impedance_per_wire(fr.omega, fr.radii, fr.loading));
    }
    // momwire#1619 stage 1: on a buried deck the correction follows the whole
    // buried fill, its loading included (`_compute_Z_operator`), over the
    // above-ground coaxial pairs only
    if (fr.exact_kernel && fr.buried) {
        bspline::add_exact_correction(Z, fr.geom, fr.basis, fr.radii, fp, fr.omega, BSPLINE_EPS, BSPLINE_MU, 256.0,
                                      &fr.basis.below_wire);
        // momwire#2418: then the buried coaxial pairs, at Re(k_m) in the
        // lower medium's permittivity (`below_kernel_wavenumber`)
        const bspline::BuriedMedium bm =
            bspline::buried_medium(fr.ground_eps_r, fr.ground_sigma, fr.omega, BSPLINE_EPS, fr.k);
        bspline::add_exact_correction(Z, fr.geom, fr.basis, fr.radii, fp, fr.omega, BSPLINE_EPS, BSPLINE_MU, 256.0,
                                      &fr.basis.below_wire, true, bm.k_m.real(), bm.eps_m);
    }
    if (Z_out) *Z_out = Z;
    if (B_out) *B_out = fr.B;
    const auto t_factor = std::chrono::steady_clock::now();
    const bspline::PortSolve ps =
        // Z moves in: the solve's LU runs in its buffer (Z_out took its copy)
        bspline::solve_ports(std::move(Z), fr.basis.n_basis, fr.B, fr.n_ports, fr.basis.kcl_A, fr.basis.n_kcl,
                             lapack, np, &sym);
    const double factor_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_factor).count();
    // A singular system: SciPy warns or raises in its own words, per solver
    if (ps.info != 0) throw PrintoutDecline{"bspline: a singular system"};
    Solved s;
    s.n_basis = fr.basis.n_basis;
    s.n_ports = fr.n_ports;
    s.x_c_order = ps.x_c_order;
    s.x = ps.X;
    s.y = CMat(s.n_ports, s.n_ports);
    s.y.v = ps.Y;
    s.factor_seconds = factor_seconds;
    return s;
}

Solved BSplinePrintoutEngine::solve(const Prepared &p, const NumpyLinalg &np) {
    // A binding's host stays in charge of its arrays (numpy's, which Python
    // sees and drops); with none, the recycling host serves this solve.
    if (nd::installed_host() != nullptr)
        return bspline_solve_front(front_of(p), lapack_, sym_, np, nullptr, nullptr, p.sweep_shared);
    const nd::HostScope scope(recycle_);
    return bspline_solve_front(front_of(p), lapack_, sym_, np, nullptr, nullptr, p.sweep_shared);
}

void BSplinePrintoutEngine::release(Prepared &p) { bspline_part(p).front.reset(); }

std::vector<std::vector<cd>> BSplinePrintoutEngine::currents_at_knots(const Prepared &p,
                                                                      const std::vector<cd> &coeffs) const {
    const BSplineFront &fr = front_of(p);
    return bspline::spline_readout(fr.basis, fr.geom, fr.dedup, coeffs, nullptr, false);
}

std::vector<std::vector<cd>> BSplinePrintoutEngine::current_slopes(
    const Prepared &p, const std::vector<cd> &coeffs, const std::vector<std::vector<cd>> &knots,
    const std::vector<std::vector<double>> &centres_per_piece) const {
    (void)knots;
    const BSplineFront &fr = front_of(p);
    return bspline::spline_readout(fr.basis, fr.geom, fr.dedup, coeffs, &centres_per_piece, true);
}

// `element_currents`' walk: the caller's wires, a dropped copy over its
// twin's polyline and per-edge counts (reversed when it runs the other way).
std::vector<WireWalk> BSplinePrintoutEngine::wire_walk(const Prepared &p) const {
    const BSplineFront &fr = front_of(p);
    const bspline::WireDedup &dd = fr.dedup;
    const auto of_solved = [&](int64_t s, WireWalk &ww) {
        const std::vector<double> &poly = fr.args.polylines[static_cast<std::size_t>(s)];
        ww.polyline = poly;
        ww.npe = fr.args.n_per_edge[static_cast<std::size_t>(s)];
    };
    std::vector<WireWalk> out;
    if (!dd.active) {
        for (std::size_t w = 0; w < fr.args.polylines.size(); w++) {
            WireWalk ww;
            ww.solved = static_cast<int64_t>(w);
            of_solved(ww.solved, ww);
            out.push_back(std::move(ww));
        }
        return out;
    }
    const auto solved_of = [&](int64_t input) -> int64_t {
        for (std::size_t i = 0; i < dd.kept.size(); i++)
            if (dd.kept[i] == input) return static_cast<int64_t>(i);
        return -1;
    };
    for (int64_t w = 0; w < dd.n_input; w++) {
        WireWalk ww;
        ww.solved = solved_of(w);
        if (ww.solved >= 0) {
            of_solved(ww.solved, ww);
        } else {
            for (const auto &d : dd.removed)
                if (d.copy == w) {
                    of_solved(solved_of(d.twin), ww);
                    if (d.reversed) {
                        const std::size_t m = ww.polyline.size() / 3;
                        std::vector<double> r(ww.polyline.size());
                        for (std::size_t i = 0; i < m; i++)
                            for (int c = 0; c < 3; c++) r[3 * i + c] = ww.polyline[3 * (m - 1 - i) + c];
                        ww.polyline = r;
                        std::reverse(ww.npe.begin(), ww.npe.end());
                    }
                }
        }
        out.push_back(std::move(ww));
    }
    return out;
}

std::unique_ptr<CurrentSampler> BSplinePrintoutEngine::sampler(const Prepared &p, const std::vector<cd> &coeffs,
                                                               const std::vector<std::vector<cd>> &knots) const {
    (void)knots;
    return std::unique_ptr<CurrentSampler>(new SplineSampler(front_of(p), coeffs));
}

// `BSplineSolver._far_integrates` (momwire#1664): degree 2 and up.
bool BSplinePrintoutEngine::far_integrates(const Prepared &p) const { return front_of(p).basis.degree >= 2; }

// `wire_loss_power(coeffs, omega)[0]`: 0.0 when unloaded; no jacket term
// (the NEC-5 seam never jackets a wire).
double BSplinePrintoutEngine::wire_loss_power(const Prepared &p, const std::vector<cd> &coeffs,
                                              double omega) const {
    const BSplineFront &fr = front_of(p);
    if (!fr.loading.active()) return 0.0;
    if (!fr.has_gram) throw PrintoutDecline{"bspline: the loss read before the solve"};
    return bspline::wire_loss_power(fr.gram, coeffs, razor::series_impedance_per_wire(omega, fr.radii, fr.loading),
                                    fr.args.polylines.size());
}

double BSplinePrintoutEngine::solver_omega(const Prepared &p) const { return front_of(p).omega; }

double BSplinePrintoutEngine::eps0() const { return BSPLINE_EPS; }

PrintoutResult bspline_printout(const std::string &latin1_text, const std::string &basis,
                                const EngineStamp &stamp, const razor::Lapack &lapack,
                                const bspline::SymLapack &sym, const NumpyLinalg &np,
                                std::vector<RunArrays> *arrays, bool open_end) {
    BSplinePrintoutEngine engine(lapack, sym);
    return printout(latin1_text, basis, stamp, engine, np, arrays, open_end);
}

}  // namespace nec5
}  // namespace mw
