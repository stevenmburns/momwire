// The C++ route (route.h): compiled once per namespace, see there.
#include "route.h"

#include "_near_interface_eval.h"  // the features this run asked for (momwire#1860)
#include "_served_note.h"  // the printout's served notes (momwire#2186)
#include "_razor_pair_reuse_core.h"  // the reuse plans' counters (momwire#1971)

#include "_somm_below_fill_core.h"

#include "_nec5_razor_printout_core.h"
#include "_nec5_razor_seam_core.h"
#include "_razor_solve_core.h"
#include "_somm_grid_core.h"

#include <algorithm>
#include <cstdio>
#include <utility>
#include <vector>

#include "blas.h"

namespace mw {
namespace exe {

bool configure_features(const std::vector<std::string> &names, bool stamped) {
    bool ok = true;
    for (const std::string &n : names) ok = ni_eval::request_feature(n, stamped) && ok;
    return ok;
}

bool withdraw_features(const std::vector<std::string> &names) {
    bool ok = true;
    for (const std::string &n : names) ok = ni_eval::withdraw_feature(n) && ok;
    return ok;
}

void stamp_uncertified(bool on) { ni_eval::stamp_uncertified(on); }

// Line 2's last note (a deprecated executable name's, momwire#2090), after
// the features' tail. Function-local, so no avx2 copy gains a start-up entry.
namespace {
// Line 2's two notes, the deck's pragma note then the rename note, apart from
// the features so `nec5::engine_stamp` can cut them first (momwire#2158).
std::pair<std::string, std::string> &line2_notes() {
    static std::pair<std::string, std::string> notes;
    return notes;
}
}  // namespace
void stamp_notes(const std::string &pragma, const std::string &rename) { line2_notes() = {pragma, rename}; }

void reset_features() {
    ni_eval::reset_requested();
    line2_notes() = {};
}

void reuse_plans(long long &built, long long &declined, long long &found) {
    const razor::reuse::CacheCounters c = razor::reuse::cache_counters();
    built = static_cast<long long>(c.built);
    declined = static_cast<long long>(c.declined);
    found = static_cast<long long>(c.found);
}

std::string reuse_outcome() { return std::string(); }

void kcl_routes(long long &reduced, long long &schur) { reduced = schur = 0; }

void cross_keyed(long long &keyed, long long &declined) { keyed = declined = 0; }

void configure_grid_cache(const std::string &tag) {
    somm_core::configure_disk_cache(tag);
    // The below/below table (momwire#1512 B5): filled here, kept in the same
    // store, its anchors' seen list beside it.
    somm_below::configure_below_store(true);
    somm_below::set_source(somm_below::fill_source());
}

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

namespace {

void dump_arrays(const std::string &dir, const std::vector<nec5::RunArrays> &arrays) {
    for (std::size_t k = 0; k < arrays.size(); k++) {
        const nec5::RunArrays &a = arrays[k];
        const std::pair<const char *, const std::vector<cd> *> named[] = {
            {"y", &a.y},         {"coeffs", &a.coeffs}, {"v_applied", &a.v_applied},
            {"v_gap", &a.v_gap}, {"i_port", &a.i_port}, {"i_source", &a.i_source}};
        for (const auto &nv : named) {
            const std::string name = dir + "/" + std::to_string(k) + "_" + nv.first + ".bin";
            if (std::FILE *w = std::fopen(name.c_str(), "wb")) {
                std::fwrite(nv.second->data(), sizeof(cd), nv.second->size(), w);
                std::fclose(w);
            }
        }
    }
}

}  // namespace

bool answer(const std::string &latin1_text, const std::string &version, const std::string &variant,
            const std::string &arrays_dir, std::string &printout, std::string &reason, bool *failed,
            std::string *failure_kind, std::string *failure_message, std::string *raised_kind,
            bool open_end, bool *served) {
    // the solves this answer makes, for the headers it prints (momwire#2186)
    const served::Armed armed;
    if (served) *served = false;
    razor::Lapack lp;
    lp.getrf = reinterpret_cast<razor::zgetrf_fn>(&MWX(zgetrf_));
    lp.getrs = reinterpret_cast<razor::zgetrs_fn>(&MWX(zgetrs_));
    nec5::NumpyLinalg np;
    np.host.zgemm = &MWN(zgemm_);
    np.host.zgemv = &MWN(zgemv_);
    np.host.getrf = lp.getrf;
    np.host.getrs = lp.getrs;
    np.zgesvx = &MWX(zgesvx_);  // the network solve's expert driver
    nec5::EngineStamp stamp;
    stamp.version = version;
    stamp.variant = variant;
    stamp.marker = ni_eval::requested_stamp();  // `_features.stamp()`'s tail
    stamp.pragma_note = line2_notes().first;
    stamp.rename_note = line2_notes().second;
    razor::SolveContext ctx;
    std::vector<nec5::RunArrays> arrays;
    const nec5::PrintoutResult r =
        nec5::razor_printout(latin1_text, "razor2p", stamp, ctx, lp, np,
                             arrays_dir.empty() ? nullptr : &arrays, open_end);
    if (r.route != nec5::PrintoutResult::printed) {
        reason = r.reason;
        if (failed) *failed = r.cxx_failed;
        if (failure_kind) *failure_kind = r.failure_kind;
        if (failure_message) *failure_message = r.failure_message;
        return false;
    }
    printout = r.printout;
    if (raised_kind) *raised_kind = r.raised_kind;
    if (served) *served = r.seam == nec5::SeamResult::served && r.raised_kind.empty();
    if (!arrays_dir.empty()) dump_arrays(arrays_dir, arrays);
    return true;
}

}  // namespace exe
}  // namespace mw
