// What every route file (route.cpp, route_bs2.cpp, route_sin.cpp) defines
// alike: the feature and line-2 entry points of route.h, the Sommerfeld
// store, the counters a route without that fill reads as zero, and the
// helpers each `answer` shares (line 2's fields, the exception
// classification, numpy's LP64 calls, the arrays the gate reads).
//
// DEFINITIONS, not declarations: each route file includes this once, after
// its own headers, so each copy (route.h: `mw`, and `mws` for the serial one)
// carries its own. The helpers stay in an unnamed namespace, as they were in
// each file, so no two variants of a fat build share a COMDAT through them.
//
// Before including it, a route file defines
// - MW_ROUTE_LP64 to 1 when it calls numpy's library through the LP64
//   adapters below (route_bs2.cpp, route_sin.cpp, and route.cpp's
//   MW_ROUTE_NUMPY_CALLS build);
// - MW_ROUTE_CROSSING_CHEB to 1 when its fill builds the crossing table
//   (razor2p's and bs2's: `ni_eval::crossing_cheb_counts`), else zeros;
// - MW_ROUTE_OWN_BS2_COUNTERS to 1 when it defines `kcl_routes`,
//   `cross_keyed` and `bend_plans` itself (bs2's port solve, crossing serve
//   and bend plans), else zeros.
// `reuse_plans`, `reuse_outcome` and `largest_solve` are each route's own.
#pragma once

// route.h first, by the route file: it has no include guard (momwire_razor2p.cpp
// includes it once per namespace), so it is not included again here.
#include "_near_interface_eval.h"
#include "_nec5_printout_core.h"
#include "_point_gap_core.h"
#include "_razor_bend_core.h"
#include "_somm_below_fill_core.h"
#include "_somm_grid_core.h"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "blas.h"

#ifndef MW_ROUTE_LP64
#error "define MW_ROUTE_LP64 before including route_common.h"
#endif
#ifndef MW_ROUTE_CROSSING_CHEB
#error "define MW_ROUTE_CROSSING_CHEB before including route_common.h"
#endif
#ifndef MW_ROUTE_OWN_BS2_COUNTERS
#error "define MW_ROUTE_OWN_BS2_COUNTERS before including route_common.h"
#endif

#if MW_ROUTE_LP64
extern "C" {
// The CBLAS face of numpy's library, and its zgesv (LP64: int dimensions).
void MWN(cblas_dsyrk)(int, int, int, int, int, double, const double *, int, double, double *, int);
void MWN(cblas_dgemm)(int, int, int, int, int, int, double, const double *, int, const double *, int, double,
                      double *, int);
void MWN(cblas_dgemv)(int, int, int, int, double, const double *, int, const double *, int, double, double *,
                      int);
double MWN(cblas_ddot)(int, const double *, int, const double *, int);
void MWN(cblas_zgemm)(int, int, int, int, int, int, const void *, const void *, int, const void *, int,
                      const void *, void *, int);
void MWN(cblas_zgemv)(int, int, int, int, const void *, const void *, int, const void *, int, const void *,
                      void *, int);
void MWN(cblas_zdotu_sub)(int, const void *, int, const void *, int, void *);
void MWN(cblas_zdotc_sub)(int, const void *, int, const void *, int, void *);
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

std::vector<std::string> take_advisories() { return point_gap::take(); }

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

// The Sommerfeld store: the masters a GN 2 / GN 3 deck's fill reads
// (`somm_core::get_grid`) and the below/below table a buried deck's fill
// reads (momwire#1512 B5, #1607 B6a), each kept on disk between runs, the
// table's anchors' seen list beside it. A stored value is the fill's, bit
// for bit, so a warm run prints what a cold one does; without it every run
// refilled both (exe warm == exe cold, the perf-1028 study's finding 3).
void configure_grid_cache(const std::string &tag) {
    somm_core::configure_disk_cache(tag);
    somm_below::configure_below_store(true);
    somm_below::set_source(somm_below::fill_source());
}

#if MW_ROUTE_CROSSING_CHEB
// razor2p's fill and bs2's crossing serve (`crossing_serve_cheb`) count into
// the same `ni_eval` totals.
void crossing_cheb_rows(long long &fills, long long &declined, long long &table_rows, long long &twin_rows,
                        long long &small) {
    const ni_eval::CrossingChebCounts c = ni_eval::crossing_cheb_counts(false);
    fills = static_cast<long long>(c.fills);
    declined = static_cast<long long>(c.declined);
    table_rows = static_cast<long long>(c.table_rows);
    twin_rows = static_cast<long long>(c.exact_rows);
    small = static_cast<long long>(c.small);
}
#else
void crossing_cheb_rows(long long &fills, long long &declined, long long &table_rows, long long &twin_rows,
                        long long &small) {
    fills = declined = table_rows = twin_rows = small = 0;
}
#endif

// razor2p's front fill counts its bent-pair corrections (`bend_exact_kernel`)
// on every route that links it; a route that never fills a razor2p front
// reads zeros.
void razor_bend_pairs(long long &corrections, long long &pairs, long long &evaluated) {
    const razor::BendCounts c = razor::bend_counts();
    corrections = c.corrections;
    pairs = c.pairs;
    evaluated = c.evaluated;
}

#if !MW_ROUTE_OWN_BS2_COUNTERS
void kcl_routes(long long &reduced, long long &schur) { reduced = schur = 0; }

void cross_keyed(long long &keyed, long long &declined) { keyed = declined = 0; }

void bend_plans(long long &built, long long &found) { built = found = 0; }
#endif

namespace {

// A reuse census's process totals (each route's `reuse_plans`), whichever
// family's counters type it is.
template <class Counters>
void plan_counts(const Counters &c, long long &built, long long &declined, long long &found) {
    built = static_cast<long long>(c.built);
    declined = static_cast<long long>(c.declined);
    found = static_cast<long long>(c.found);
}

// Line 2's fields for the answer being printed: the release and variant
// beside the features' tail (`_features.stamp()`) and the two notes.
nec5::EngineStamp line2_stamp(const std::string &version, const std::string &variant) {
    nec5::EngineStamp stamp;
    stamp.version = version;
    stamp.variant = variant;
    stamp.marker = ni_eval::requested_stamp();
    stamp.pragma_note = line2_notes().first;
    stamp.rename_note = line2_notes().second;
    return stamp;
}

// `run()` (a bool) with a C++ exception that escapes it turned into a
// decline, as route.h's `failed` / `failure_kind` / `failure_message` say:
// std::bad_alloc is Python's MemoryError, anything else a RuntimeError. False
// when it threw (`*threw` then true), else what `run()` returned.
template <class Run>
[[maybe_unused]] bool classify_failure(Run &&run, std::string &reason, bool *failed, std::string *failure_kind,
                                       std::string *failure_message, bool *threw = nullptr) {
    try {
        return run();
    } catch (const std::bad_alloc &) {
        if (failed) *failed = true;
        if (failure_kind) *failure_kind = "MemoryError";
        if (failure_message) *failure_message = "std::bad_alloc";
        reason = "an allocation failed";
    } catch (const std::exception &e) {
        if (failed) *failed = true;
        if (failure_kind) *failure_kind = "RuntimeError";
        if (failure_message) *failure_message = e.what();
        reason = e.what();
    }
    if (threw) *threw = true;
    return false;
}

// Each finished run's arrays, one file per array, for the gate
// (exe_compare.py's MW_EXE_ARRAYS).
[[maybe_unused]] void dump_arrays(const std::string &dir, const std::vector<nec5::RunArrays> &arrays) {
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

// A nec5 slot's printout result as `answer` hands it back (route.h): the
// decline's reason and failure, or the bytes, the raised kind, whether the
// stream goes on, and the arrays when asked for.
[[maybe_unused]] bool take_printout(const nec5::PrintoutResult &r, const std::vector<nec5::RunArrays> &arrays,
                                    const std::string &arrays_dir, std::string &printout, std::string &reason,
                                    bool *failed, std::string *failure_kind, std::string *failure_message,
                                    std::string *raised_kind, bool *served) {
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

#if MW_ROUTE_LP64
// numpy's calls on numpy's library, LP64: nec5's `np_int` (int64) operands
// narrowed to the CBLAS face's int.
using nec5::np_int;

int i32(np_int v) { return static_cast<int>(v); }

[[maybe_unused]] void a_dsyrk(int order, int uplo, int trans, np_int n, np_int k, double alpha, const double *a,
                              np_int lda, double beta, double *c, np_int ldc) {
    MWN(cblas_dsyrk)(order, uplo, trans, i32(n), i32(k), alpha, a, i32(lda), beta, c, i32(ldc));
}
[[maybe_unused]] void a_dgemm(int order, int ta, int tb, np_int m, np_int n, np_int k, double alpha,
                              const double *a, np_int lda, const double *b, np_int ldb, double beta, double *c,
                              np_int ldc) {
    MWN(cblas_dgemm)(order, ta, tb, i32(m), i32(n), i32(k), alpha, a, i32(lda), b, i32(ldb), beta, c, i32(ldc));
}
[[maybe_unused]] void a_dgemv(int order, int trans, np_int m, np_int n, double alpha, const double *a, np_int lda,
                              const double *x, np_int incx, double beta, double *y, np_int incy) {
    MWN(cblas_dgemv)(order, trans, i32(m), i32(n), alpha, a, i32(lda), x, i32(incx), beta, y, i32(incy));
}
[[maybe_unused]] double a_ddot(np_int n, const double *x, np_int incx, const double *y, np_int incy) {
    return MWN(cblas_ddot)(i32(n), x, i32(incx), y, i32(incy));
}
[[maybe_unused]] void a_zgemm(int order, int ta, int tb, np_int m, np_int n, np_int k, const void *alpha,
                              const void *a, np_int lda, const void *b, np_int ldb, const void *beta, void *c,
                              np_int ldc) {
    MWN(cblas_zgemm)(order, ta, tb, i32(m), i32(n), i32(k), alpha, a, i32(lda), b, i32(ldb), beta, c, i32(ldc));
}
[[maybe_unused]] void a_zgemv(int order, int trans, np_int m, np_int n, const void *alpha, const void *a,
                              np_int lda, const void *x, np_int incx, const void *beta, void *y, np_int incy) {
    MWN(cblas_zgemv)(order, trans, i32(m), i32(n), alpha, a, i32(lda), x, i32(incx), beta, y, i32(incy));
}
[[maybe_unused]] void a_zdotu(np_int n, const void *x, np_int incx, const void *y, np_int incy, void *out) {
    MWN(cblas_zdotu_sub)(i32(n), x, i32(incx), y, i32(incy), out);
}
[[maybe_unused]] void a_zdotc(np_int n, const void *x, np_int incx, const void *y, np_int incy, void *out) {
    MWN(cblas_zdotc_sub)(i32(n), x, i32(incx), y, i32(incy), out);
}
[[maybe_unused]] void a_zgesv(const np_int *n, const np_int *nrhs, void *a, const np_int *lda, np_int *ipiv,
                              void *b, const np_int *ldb, np_int *info) {
    const int nn = i32(*n), nr = i32(*nrhs), la = i32(*lda), lb = i32(*ldb);
    std::vector<int> piv(static_cast<std::size_t>(std::max(nn, 1)));
    int inf = 0;
    MWN(zgesv_)(&nn, &nr, a, &la, piv.data(), b, &lb, &inf);
    for (int i = 0; i < nn; i++) ipiv[i] = piv[static_cast<std::size_t>(i)];
    *info = inf;
}
#endif

}  // namespace

}  // namespace exe
}  // namespace mw
