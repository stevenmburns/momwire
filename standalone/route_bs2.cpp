// The C++ route of `momwire-nec5-bs2` (route.h, momwire#1517 Phase A):
// `momwire-nec5-bs2`'s printout for the decks bs2's C++ serves, on the
// executable's OpenBLAS. Compiled once per namespace, as route.cpp.
//
// PYTHON'S TWO LIBRARIES. The launcher runs bs2 on two OpenBLAS builds:
// numpy's ILP64 one (the products: `tangents @ tangents.T`, the image
// weights, the loading Gram, the run half's matmuls) and SciPy's LP64 one
// (the LU and the symmetric factor). On Linux the executable links both, at
// their wheels' commits (build_openblas.sh, momwire#1751): numpy's CBLAS
// calls go to numpy's (MWN, through the LP64 adapters below), the LAPACK to
// SciPy's (MWX). Elsewhere one library answers both. The gate
// (exe_compare --basis bs2) is what says their bits agree.
//
// MW_ROUTE_NEC4 (momwire#1607 Phase C2): the same route for `momwire-nec42`,
// the NEC-4.2 slot's default basis: bs2 on the slot's run half
// (`_bspline_nec4_run_core.h`, `_nec4.render(text, basis="bs2")`), on the
// same adapters.
//
// THE DEGREE is the run's (`configure_basis`, momwire#1782): bs1, bs2 or bs3,
// the roster's `BSplineSolver` rows. bs2 is the default and the only one that
// binds `exact_kernel="auto"`; every core below reads the degree from the
// front it built.
#include "route.h"

#include "_near_interface_eval.h"  // the features this run asked for (momwire#1860)
#include "_served_note.h"  // the printout's served notes (momwire#2186)
#include "_bspline_pair_reuse_core.h"  // the reuse plans' counters (momwire#2063)
#include "_bspline_core.h"  // the fused windows' counters (momwire#2166)
#include "_bspline_fill_core.h"  // the port solve's kcl routes (momwire#1898)
#include "_bspline_crossing_core.h"  // the keyed cross family's counters (momwire#2237)
#include "_bend_bs2_core.h"  // `bend_exact_kernel`'s plan counters (momwire#2494)
#if MW_ROUTE_NEC4
#include "_bspline_nec4_run_core.h"
#endif

#include "_nec5_bspline_printout_core.h"
#include "_nec5_bspline_seam_core.h"

#include <algorithm>
#include <complex>
#include <cstdint>
#include <vector>

#include "blas.h"

extern "C" {
// SciPy's symmetric factor (LP64), the launcher's `_lapack` one.
void MWX(zsytrf_)(char *, int *, std::complex<double> *, int *, int *, std::complex<double> *, int *, int *);
void MWX(zsytrs_)(char *, int *, int *, std::complex<double> *, int *, int *, std::complex<double> *, int *,
                  int *);
}

#define MW_ROUTE_LP64 1
#define MW_ROUTE_CROSSING_CHEB 1
#define MW_ROUTE_OWN_BS2_COUNTERS 1
#include "route_common.h"

namespace mw {
namespace exe {

// The port solve's routes under `kcl_nullspace` (momwire#1898), both
// dialects' (`bspline::solve_ports`).
void kcl_routes(long long &reduced, long long &schur) {
    reduced = schur = 0;
    for (const auto &kv : bspline::kcl_nullspace_counts())
        (kv.first == "reduced" ? reduced : schur) += static_cast<long long>(kv.second);
}

// The crossing serve's keyed main sandwiches under `pair_reuse`
// (momwire#2237 step 6), both dialects'.
void cross_keyed(long long &keyed, long long &declined) {
    const bspline::CrossTripleRoutes r = bspline::cross_triple_routes();
    keyed = static_cast<long long>(r.keyed_main_splits);
    declined = static_cast<long long>(r.keyed_declined);
}

// `bend_exact_kernel`'s plans (momwire#2494), both dialects'.
void bend_plans(long long &built, long long &found) { bend_bs2::plan_counts(built, found); }

// This route's reuse is bs2's census (`pair_reuse`, momwire#2063): its
// plans, not razor2p's.
void reuse_plans(long long &built, long long &declined, long long &found) {
    plan_counts(bspline::reuse::cache_counters(), built, declined, found);
}

// The direct fill's windows assembled from the class values (momwire#2166),
// the chunked route's and the tensor route's one (momwire#2063), process
// totals: tiled where the lane kernel is compiled, whole elsewhere,
// so a gate can prove the fused assembly ran and not the gathered window.
// The image block's (momwire#2063 step 2a) follow when it ran.
std::string reuse_outcome() {
    const bspline::WindowTileCounts c = bspline::window_tile_counts();
    if (c.tiled + c.whole + c.wtiled + c.wwhole == 0) return std::string();
    std::string out = "windows from the class values " + std::to_string(c.tiled) + " tiled, " +
                      std::to_string(c.whole) + " whole";
    if (c.wtiled + c.wwhole > 0)
        out += ", image " + std::to_string(c.wtiled) + " tiled, " + std::to_string(c.wwhole) + " whole";
    return out;
}

namespace {
// The run's basis (`configure_basis`), set before any deck is read.
std::string &route_basis() {
    static std::string name = "bs2";
    return name;
}
}  // namespace

bool configure_basis(const std::string &basis) {
    if (nec5::bspline_degree(basis) == 0) return false;
    route_basis() = basis;
    return true;
}

long long largest_solve(const std::string &latin1_text, bool open_end, long long *crossing_pairs,
                        long long *below_pairs) {
    if (crossing_pairs) *crossing_pairs = 0;
    if (below_pairs) *below_pairs = 0;
#if MW_ROUTE_NEC4
    // the size policy reads n_basis alone here
    return nec4::largest_solve(latin1_text, route_basis(), open_end);
#endif
    const nec5::SeamResult r = nec5::bspline_seam(latin1_text, open_end, false, route_basis());
    if (r.route != nec5::SeamResult::served) return -1;
    long long n = 0;
    for (const nec5::Prepared &p : r.prepared) {
        const nec5::BSplineFront *f = nec5::bspline_part(p).front.get();
        if (!f) continue;
        n = std::max<long long>(n, f->basis.n_basis);
        // The size policy's other two measures, as the razor route reports
        // them (route.cpp): a buried fill's (`fill_buried`) above segments x
        // below segments when it has both sides (the crossing serve, which
        // takes a deck with no crossing node too since momwire#2354), and a
        // wholly-buried one's segments squared. Reported as 0 before
        // momwire#1956, so a crossing deck under 128 basis ran on the serial
        // copy: d3_hub without its near field (109 basis, 1,312 crossing
        // pairs) took 103 ms at the policy's one thread and takes 46 at
        // every core (Skylake, 4 cores, Sommerfeld store off, median of 3),
        // the printout byte for byte the same. 30 of the 168 decks with a
        // ground card in tests/fixtures move from 1 thread to every core this
        // way, each printing what it printed before.
        if (!f->buried) continue;
        const std::vector<uint8_t> &below_wire = f->basis.below_wire;
        const std::vector<int64_t> &offsets = f->geom.seg_offsets;
        long long above = 0, below = 0;
        for (size_t w = 0; w < below_wire.size() && w + 1 < offsets.size(); w++)
            (below_wire[w] != 0 ? below : above) += offsets[w + 1] - offsets[w];
        if (crossing_pairs && above > 0) *crossing_pairs = std::max(*crossing_pairs, above * below);
        if (below_pairs && above == 0) *below_pairs = std::max(*below_pairs, below * below);
    }
    return n;
}

bool answer(const std::string &latin1_text, const std::string &version, const std::string &variant,
            const std::string &arrays_dir, std::string &printout, std::string &reason, bool *failed,
            std::string *failure_kind, std::string *failure_message, std::string *raised_kind,
            bool open_end, bool *served) {
    // the solves this answer makes, for the headers it prints (momwire#2186)
    const served::Armed armed;
    const point_gap::Armed advising;  // and its advisories (momwire#2539)
    if (served) *served = false;
    razor::Lapack lp;
    lp.getrf = reinterpret_cast<razor::zgetrf_fn>(&MWX(zgetrf_));
    lp.getrs = reinterpret_cast<razor::zgetrs_fn>(&MWX(zgetrs_));
    bspline::SymLapack sym;
    sym.sytrf = &MWX(zsytrf_);
    sym.sytrs = &MWX(zsytrs_);
    nec5::NumpyLinalg np;
    np.dsyrk = &a_dsyrk;
    np.dgemm = &a_dgemm;
    np.dgemv = &a_dgemv;
    np.ddot = &a_ddot;
    np.zgemm = &a_zgemm;
    np.zgemv = &a_zgemv;
    np.zdotu_sub = &a_zdotu;
    np.zdotc_sub = &a_zdotc;  // `np.vdot` (the crossing split's ACA)
    np.zgesv = &a_zgesv;
    np.zgesvx = &MWX(zgesvx_);  // the network solve's expert driver (SciPy's)
    const nec5::EngineStamp stamp = line2_stamp(version, variant);
#if MW_ROUTE_NEC4
    // the NEC-4.2 slot's printout (route_sin.cpp's handling, over bs2)
    (void)arrays_dir;
    if (failed) *failed = false;
    if (raised_kind) raised_kind->clear();
    bspline_nec4::Linalg la;
    la.lu = lp;
    la.sym = sym;
    la.np = np;
    std::string out;
    bool go_on = false;
    const bool ok = classify_failure(
        [&] {
            std::string why;
            const bool done = open_end ? bspline_nec4::printout_piece(latin1_text, stamp, la, out, why, go_on, route_basis())
                                       : bspline_nec4::printout(latin1_text, stamp, la, out, why, nullptr, route_basis());
            if (!done) reason = why;
            return done;
        },
        reason, failed, failure_kind, failure_message);
    if (!ok) return false;
    printout = nec5::printout_bytes(out);
    if (served) *served = go_on;
    return true;
#else
    std::vector<nec5::RunArrays> arrays;
    const nec5::PrintoutResult r = nec5::bspline_printout(latin1_text, route_basis(), stamp, lp, sym, np,
                                                          arrays_dir.empty() ? nullptr : &arrays, open_end);
    return take_printout(r, arrays, arrays_dir, printout, reason, failed, failure_kind, failure_message,
                         raised_kind, served);
#endif
}

}  // namespace exe
}  // namespace mw
