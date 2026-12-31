// The C++ route (route.h): compiled once per namespace, see there.
#include "route.h"

#include "_near_interface_eval.h"  // the features this run asked for (momwire#1860)
#include "_served_note.h"  // the printout's served notes (momwire#2186)
#include "_razor_pair_reuse_core.h"  // the reuse plans' counters (momwire#1971)

#include "_nec5_razor_printout_core.h"
#include "_nec5_razor_seam_core.h"
#include "_razor_solve_core.h"

#include <algorithm>
#include <vector>

#define MW_ROUTE_LP64 MW_ROUTE_NUMPY_CALLS
#define MW_ROUTE_CROSSING_CHEB 1
#define MW_ROUTE_OWN_BS2_COUNTERS 0
#include "route_common.h"

namespace mw {
namespace exe {

void reuse_plans(long long &built, long long &declined, long long &found) {
    plan_counts(razor::reuse::cache_counters(), built, declined, found);
}

std::string reuse_outcome() { return std::string(); }

long long largest_solve(const std::string &latin1_text, bool open_end, long long *crossing_pairs,
                        long long *below_pairs) {
    if (crossing_pairs) *crossing_pairs = 0;
    if (below_pairs) *below_pairs = 0;
    const nec5::SeamResult r = nec5::razor_seam(latin1_text, open_end);
    if (r.route != nec5::SeamResult::served) return -1;
    long long n = 0;
    for (const nec5::Prepared &p : r.prepared) {
        const razor::Front *f = nec5::razor_part(p).front.get();
        if (!f) continue;
        n = std::max<long long>(n, f->n_basis);
        // The crossing block's size (`crossing_blocks`, which a detached or
        // a crossing buried deck runs): above segments x below segments.
        if (crossing_pairs && (f->buried == razor::Buried::detached || f->buried == razor::Buried::crossing)) {
            long long above = 0, below = 0;
            for (int64_t w = 0; w < f->n_wires; w++) {
                const size_t k = static_cast<size_t>(w);
                const long long segs = f->seg_offsets[k + 1] - f->seg_offsets[k];
                (f->media_below[k] != 0 ? below : above) += segs;
            }
            *crossing_pairs = std::max(*crossing_pairs, above * below);
        }
        // A wholly-buried run (`_assemble_Z_below_plane`): every segment pair
        // is a below/below Sommerfeld pair, so its fill work goes as the
        // segments squared, not as the basis count the dipole rule reads.
        if (below_pairs && f->buried == razor::Buried::below_plane) {
            const long long segs = f->seg_offsets[static_cast<size_t>(f->n_wires)];
            *below_pairs = std::max(*below_pairs, segs * segs);
        }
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
    nec5::NumpyLinalg np;
#if MW_ROUTE_NUMPY_CALLS
    // numpy's route, not the host table (momwire#1563). The host route makes
    // ONE fixed BLAS call per shape on C-ordered copies (`_lapack.matmul`
    // with a table published), which is what this build's embedded-Python
    // twin runs; the launcher publishes nothing, so its `@` picks the call by
    // the operands' strides. The two agree when every product's inner
    // dimension is 1 (one port) and can part in the last bit otherwise:
    // razor2p's `solution.coeffs` is column-major (the LU's output), so on a
    // two-source deck numpy's `coeffs @ w` is zgemv 'N' on the column-major
    // (n, 2) array, and the host's is zgemv('T') on a C-ordered copy, another
    // kernel with another rounding. The printout shows it only where a value
    // cancels to nothing (a current's 1e-17 imaginary part beside 0.5). The
    // stacked solves move the same way: the host's getrf + getrs on SciPy's
    // library against numpy.linalg.solve's zgesv on numpy's.
    np.zgemm = &a_zgemm;
    np.zgemv = &a_zgemv;
    np.zdotu_sub = &a_zdotu;
    np.zgesv = &a_zgesv;
#else
    // The embedded fallback publishes this table (`sys._mw_host_lapack`), so
    // the C++ route makes the fallback's calls, on the same library.
    np.host.zgemm = &MWN(zgemm_);
    np.host.zgemv = &MWN(zgemv_);
    np.host.getrf = lp.getrf;
    np.host.getrs = lp.getrs;
#endif
    np.zgesvx = &MWX(zgesvx_);  // the network solve's expert driver
    const nec5::EngineStamp stamp = line2_stamp(version, variant);
    razor::SolveContext ctx;
    std::vector<nec5::RunArrays> arrays;
    const nec5::PrintoutResult r =
        nec5::razor_printout(latin1_text, "razor2p", stamp, ctx, lp, np,
                             arrays_dir.empty() ? nullptr : &arrays, open_end);
    return take_printout(r, arrays, arrays_dir, printout, reason, failed, failure_kind, failure_message,
                         raised_kind, served);
}

}  // namespace exe
}  // namespace mw
