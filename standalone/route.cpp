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

#if MW_ROUTE_NUMPY_CALLS
extern "C" {
// The CBLAS face of numpy's library, and its zgesv (LP64: int dimensions).
void MWN(cblas_zgemm)(int, int, int, int, int, int, const void *, const void *, int, const void *, int,
                      const void *, void *, int);
void MWN(cblas_zgemv)(int, int, int, int, const void *, const void *, int, const void *, int, const void *,
                      void *, int);
void MWN(cblas_zdotu_sub)(int, const void *, int, const void *, int, void *);
void MWN(zgesv_)(const int *, const int *, void *, const int *, int *, void *, const int *, int *);
}
#endif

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

void crossing_cheb_rows(long long &fills, long long &declined, long long &table_rows, long long &twin_rows,
                        long long &small) {
    const ni_eval::CrossingChebCounts c = ni_eval::crossing_cheb_counts(false);
    fills = static_cast<long long>(c.fills);
    declined = static_cast<long long>(c.declined);
    table_rows = static_cast<long long>(c.table_rows);
    twin_rows = static_cast<long long>(c.exact_rows);
    small = static_cast<long long>(c.small);
}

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

#if MW_ROUTE_NUMPY_CALLS
// numpy's own calls, on numpy's library (the CBLAS face of the same archive,
// LP64), as route_bs2.cpp and route_sin.cpp wire them: the no-Python build's
// reference is the launcher, which runs `_lapack`'s DEFAULT route (nothing
// published), so every product is numpy's `@` and every stacked solve
// `numpy.linalg.solve` (zgesv).
using nec5::np_int;

int i32(np_int v) { return static_cast<int>(v); }

void a_zgemm(int order, int ta, int tb, np_int m, np_int n, np_int k, const void *alpha, const void *a, np_int lda,
             const void *b, np_int ldb, const void *beta, void *c, np_int ldc) {
    MWN(cblas_zgemm)(order, ta, tb, i32(m), i32(n), i32(k), alpha, a, i32(lda), b, i32(ldb), beta, c, i32(ldc));
}
void a_zgemv(int order, int trans, np_int m, np_int n, const void *alpha, const void *a, np_int lda, const void *x,
             np_int incx, const void *beta, void *y, np_int incy) {
    MWN(cblas_zgemv)(order, trans, i32(m), i32(n), alpha, a, i32(lda), x, i32(incx), beta, y, i32(incy));
}
void a_zdotu(np_int n, const void *x, np_int incx, const void *y, np_int incy, void *out) {
    MWN(cblas_zdotu_sub)(i32(n), x, i32(incx), y, i32(incy), out);
}
void a_zgesv(const np_int *n, const np_int *nrhs, void *a, const np_int *lda, np_int *ipiv, void *b,
             const np_int *ldb, np_int *info) {
    const int nn = i32(*n), nr = i32(*nrhs), la = i32(*lda), lb = i32(*ldb);
    std::vector<int> piv(static_cast<std::size_t>(std::max(nn, 1)));
    int inf = 0;
    MWN(zgesv_)(&nn, &nr, a, &la, piv.data(), b, &lb, &inf);
    for (int i = 0; i < nn; i++) ipiv[i] = piv[static_cast<std::size_t>(i)];
    *info = inf;
}
#endif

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
