// The C++ route of `momwire-nec42-sinusoidal` (route.h, momwire#1607 B4b):
// the NEC-4.2 slot's printout for the sinusoidal basis
// (`_nec4.render(text, basis="sinusoidal")`, `_sinusoidal_run_core.h`), on
// the executable's OpenBLAS. Compiled once per namespace, as route.cpp.
//
// PYTHON'S TWO LIBRARIES, as route_bs2.cpp: the launcher runs the basis on
// numpy's ILP64 OpenBLAS (the dense reduction's zgemm, the drive block's
// zgesv, the element match's dgemm, the run half's matmuls) and SciPy's LP64
// one (`scipy.linalg.solve`'s getrf / getrs). On Linux the executable links
// both at their wheels' commits (build_openblas.sh, momwire#1751) and sends
// numpy's CBLAS calls to numpy's (MWN, through LP64 adapters), the LAPACK to
// SciPy's (MWX); elsewhere one library answers both. The audit
// (scratch/standalone-audit-1021/run_audit_nec42.py in antennaknobs) is what
// says their bits agree.
#include "route.h"

#include "_near_interface_eval.h"  // the features this run asked for (momwire#1860)
#include "_served_note.h"  // the printout's served notes (momwire#2186)
#include "_sin_pair_reuse_core.h"  // the reuse plans' counters (momwire#1911)

#include "_sinusoidal_run_core.h"
#if MW_ROUTE_NEC2
#include "_nec2_printout_core.h"  // the NEC-2 portal's printout (momwire#2065)
#endif
#define MW_ROUTE_ENGINE sinusoidal
#define MW_ROUTE_BASIS "sinusoidal"

#include <memory>
#include <vector>

#define MW_ROUTE_LP64 1
#define MW_ROUTE_CROSSING_CHEB 0
#define MW_ROUTE_OWN_BS2_COUNTERS 0
#include "route_common.h"

namespace mw {
namespace exe {

namespace {

sinusoidal::FillLinalg linalg() {
    sinusoidal::FillLinalg la;
    la.lu.getrf = reinterpret_cast<razor::zgetrf_fn>(&MWX(zgetrf_));
    la.lu.getrs = reinterpret_cast<razor::zgetrs_fn>(&MWX(zgetrs_));
    la.np.dgemm = &a_dgemm;
    la.np.dgemv = &a_dgemv;
    la.np.ddot = &a_ddot;
    la.np.zgemm = &a_zgemm;
    la.np.zgemv = &a_zgemv;
    la.np.zdotu_sub = &a_zdotu;
    la.np.zgesv = &a_zgesv;
    la.np.zgesvx = &MWX(zgesvx_);  // the network solve's expert driver (SciPy's)
    return la;
}

}  // namespace

// This route's reuse is the sinusoidal fill's (`pair_reuse`, momwire#1911):
// its plans, not razor2p's.
void reuse_plans(long long &built, long long &declined, long long &found) {
    plan_counts(sinusoidal::pair_reuse::counters(), built, declined, found);
}

std::string reuse_outcome() { return sinusoidal::pair_reuse::last_outcome(); }

long long largest_solve(const std::string &latin1_text, bool open_end, long long *crossing_pairs,
                        long long *below_pairs) {
    // the size policy reads n_basis alone here
    if (crossing_pairs) *crossing_pairs = 0;
    if (below_pairs) *below_pairs = 0;
    return nec4::largest_solve(latin1_text, MW_ROUTE_BASIS, open_end);
}

bool answer(const std::string &latin1_text, const std::string &version, const std::string &variant,
            const std::string &arrays_dir, std::string &printout, std::string &reason, bool *failed,
            std::string *failure_kind, std::string *failure_message, std::string *raised_kind,
            bool open_end, bool *served) {
    // the solves this answer makes, for the headers it prints (momwire#2186)
    const served::Armed armed;
    const point_gap::Armed advising;  // and its advisories (momwire#2539)
    (void)arrays_dir;
    if (served) *served = false;
    if (failed) *failed = false;
    if (raised_kind) raised_kind->clear();
    const sinusoidal::FillLinalg la = linalg();
    const nec5::EngineStamp stamp = line2_stamp(version, variant);
    std::string out;
    bool go_on = false;
    const bool ok = classify_failure(
        [&] {
            std::string why;
            const bool done = open_end ? MW_ROUTE_ENGINE::printout_piece(latin1_text, stamp, la, out, why, go_on)
                                       : MW_ROUTE_ENGINE::printout(latin1_text, stamp, la, out, why);
            if (!done) reason = why;
            return done;
        },
        reason, failed, failure_kind, failure_message);
    if (!ok) return false;
    printout = nec5::printout_bytes(out);
    if (served) *served = go_on;
    return true;
}

#if MW_ROUTE_NEC2
namespace {

// One engine per deck: the point-matched sinusoidal basis over its build.
class SinEngines : public nec4::EngineFactory {
  public:
    explicit SinEngines(const sinusoidal::FillLinalg &la) : la_(la) {}
    nec4::RunEngine &engine_for(const nec4::StructureBuild &structure) override {
        engine_.reset(new sinusoidal::Engine(structure, la_));
        return *engine_;
    }

  private:
    sinusoidal::FillLinalg la_;
    std::unique_ptr<sinusoidal::Engine> engine_;
};

}  // namespace

bool nec2_render(const std::string &latin1_body, int end_cap, std::vector<std::string> &out,
                 std::vector<std::string> &err, std::string &reason, bool *failed, std::string *failure_kind,
                 std::string *failure_message) {
    const point_gap::Armed advising;  // this deck's advisories (momwire#2539)
    if (failed) *failed = false;
    const sinusoidal::FillLinalg la = linalg();
    nec2::DeckOptions options;
    options.basis = MW_ROUTE_BASIS;
    options.nec2_end_cap = end_cap;
    bool threw = false;
    const bool ok = classify_failure(
        [&] {
            SinEngines engines(la);
            return nec2::render_deck(latin1_body, options, engines, la.np, out, err, reason);
        },
        reason, failed, failure_kind, failure_message, &threw);
    if (threw) {
        out.clear();
        err.clear();
    }
    return ok;
}

long long nec2_largest_solve(const std::string &latin1_body) { return nec2::largest_solve(latin1_body); }
#endif

}  // namespace exe
}  // namespace mw
