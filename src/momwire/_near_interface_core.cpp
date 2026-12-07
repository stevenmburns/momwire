// The near-interface column twin and the plane-sheet interpolator with no
// Python (momwire#1512 B4a): the kernels behind `near_interface_six_columns`
// and `near_interface_grid_sheet`, moved verbatim from
// `_near_interface_accel.cpp`, which binds them. The TU keeps that file's
// preamble exactly -- the `omp declare simd` exp / cos / sin (libmvec, simdlen
// 4) and `MW_NI_SIMD` before `_near_interface_columns_inline.h` -- so the
// columns vectorize as they did. The standalone executable links it.
#define _USE_MATH_DEFINES

#include "_near_interface_core.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#if defined(__SSE2__) || defined(_M_X64)
#include <xmmintrin.h>  // _mm_getcsr / _mm_setcsr (`mw899::GridFlushGuard`)
#endif

// The sheet's fixed-width cell sums (MW_SHEET_FIXED below) mirror an
// mw_fma::fma chain, so the x86-64 baseline build may run them on the lane
// layer's unfused portable backend and keep its bits (_lanes.h). Only this
// TU opts in.
#define MW_LANES_BASELINE_UNFUSED 1
#include "_lanes.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#include "_contour_engine_inline.h"
#include "_contour_lanes_inline.h"
#include "_branch_cut_inline.h"
// The vendored xsf defines non-inline functions, so one link unit may hold one
// copy of each: this TU's are renamed (the extension's near module, and the
// standalone executable, which also links `_razor_wire_loading_core.cpp`'s;
// `mw` is the executable's serial copy's rename when it is one).
#undef xsf
#define MW_NI_CAT2(a, b) a##b
#define MW_NI_CAT(a, b) MW_NI_CAT2(a, b)
#define xsf MW_NI_CAT(mw, _ni_xsf)
#include "xsf/bessel.h"
#include <atomic>

#include "_lanes.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#include "_contour_engine_inline.h"
#include "_branch_cut_inline.h"
#include "xsf/bessel.h"
#include "xsf/faddeeva.h"

// The column entry's inner loop is exp + sincos per node per member, which
// is exactly what glibc's libmvec vectorizes (`-lmvec` is already on this
// extension's link line). Ubuntu's <cmath> carries no `omp declare simd`
// markers for them, so GCC cannot substitute `_ZGVdN4v_exp` / `_ZGVdN4v_cos`
// / `_ZGVdN4v_sin` inside an `omp simd` loop without these declarations; the
// std:: overloads still resolve to the same extern-C symbols, so the calls
// below pick the vectorized form up for free. Same block, same gating and
// same reason as `_accel_common.h`'s (the sibling extension's) — MSVC has no
// libmvec and would choke on redeclaring the CRT's exp/sin/cos, and macOS
// has neither libmvec nor the AVX2 simdlen(4) form.
#if defined(__GNUC__) && !defined(_MSC_VER) && !defined(__APPLE__) && \
    (defined(__x86_64__) || defined(__i386__)) && \
    (!defined(_WIN32) || (defined(MW_MINGW_VMATH_SHIM) && defined(__AVX2__)))
#pragma omp declare simd notinbranch simdlen(4)
extern "C" double exp(double);

#pragma omp declare simd notinbranch simdlen(4)
extern "C" double cos(double);

#pragma omp declare simd notinbranch simdlen(4)
extern "C" double sin(double);
#endif

// `omp simd` neutralization for MSVC, whose /openmp:llvm rejects the
// directive outright (the `_accel_common.h` note has the long form). The
// pragmas below are a vectorization hint and nothing else: the arithmetic is
// a plain reduction either way, so dropping them costs speed, never bits.
#if defined(_MSC_VER)
#define MW_NI_SIMD(clauses)
#else
#define MW_NI_PRAGMA_(x) _Pragma(#x)
#define MW_NI_SIMD(clauses) MW_NI_PRAGMA_(omp simd clauses)
#endif

#include "_vmath_inline.h"
#include "_near_interface_columns_inline.h"

#define NI_CANCEL_SETUP(flag_addr)                                          \
    const volatile int32_t *ni_cancel =                                        \
        reinterpret_cast<const volatile int32_t *>(flag_addr);                 \
    std::atomic<bool> ni_aborted { false }
#define NI_CANCEL_POLL()                                                    \
    if (ni_aborted.load(std::memory_order_relaxed)) continue;                  \
    if (ni_cancel && *ni_cancel) {                                             \
        ni_aborted.store(true, std::memory_order_relaxed);                     \
        continue;                                                              \
    }
#define NI_THROW_IF_ABORTED()                                               \
    if (ni_aborted.load(std::memory_order_relaxed) || (ni_cancel && *ni_cancel)) \
        throw ni_core::Aborted {}

namespace ni_core {
namespace {
using mw899::HeadMid;
using mw899::cd;
struct ColumnCacheImpl {
  public:
    explicit ColumnCacheImpl(size_t max_bytes) : max_bytes_(max_bytes) {}

    struct Key {
        uint64_t rho, a_head, lam_top;
        bool operator==(const Key &o) const {
            return rho == o.rho && a_head == o.a_head && lam_top == o.lam_top;
        }
    };
    struct KeyHash {
        size_t operator()(const Key &k) const {
            uint64_t h = k.rho * 0x9E3779B97F4A7C15ULL;
            h ^= k.a_head + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
            h ^= k.lam_top + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
            return static_cast<size_t>(h);
        }
    };
    static uint64_t bits(double x) {
        uint64_t u;
        std::memcpy(&u, &x, sizeof u);
        return u;
    }
    static Key key(double rho, double a_head, double lam_top) {
        return Key{bits(rho), bits(a_head), bits(lam_top)};
    }

    // Empties the cache unless (k_p, k_m, p, detour, gx, gw) are the ones its
    // entries were built under, bit for bit.
    void set_context(double k_p, const cd &k_m, int p, double detour,
                     const double *gx, const double *gw, int ng) {
        std::vector<uint64_t> c;
        c.reserve(6 + 2 * ng);
        c.push_back(bits(k_p));
        c.push_back(bits(k_m.real()));
        c.push_back(bits(k_m.imag()));
        c.push_back(static_cast<uint64_t>(p));
        c.push_back(bits(detour));
        c.push_back(static_cast<uint64_t>(ng));
        for (int i = 0; i < ng; ++i) c.push_back(bits(gx[i]));
        for (int i = 0; i < ng; ++i) c.push_back(bits(gw[i]));
        std::lock_guard<std::mutex> lk(mu_);
        if (c != context_) {
            map_.clear();
            order_.clear();
            bytes_ = 0;
            live_ = 0;
            context_.swap(c);
        }
    }

    std::shared_ptr<const HeadMid> find(const Key &k) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(k);
        if (it == map_.end() || !it->second.v) {  // a phantom is never served
            ++misses_;
            return nullptr;
        }
        ++hits_;
        return it->second.v;
    }

    // `v` null: a PHANTOM, an entry of `b` bytes whose factors were dropped
    // because the insert loop skips or evicts it (`FreshHold`).
    // It takes its place in the queue exactly as the entry would have, so
    // the evictions and skips around it are the ones the entry caused.
    void insert(const Key &k, std::shared_ptr<const HeadMid> v, size_t b) {
        std::lock_guard<std::mutex> lk(mu_);
        if (b > max_bytes_ || map_.count(k)) return;
        while (bytes_ + b > max_bytes_ && !order_.empty()) {
            auto it = map_.find(order_.front());
            bytes_ -= it->second.b;
            if (it->second.v) live_ -= it->second.b;
            map_.erase(it);
            order_.pop_front();
            ++evictions_;
        }
        if (v) live_ += b;
        map_.emplace(k, Entry{std::move(v), b});
        order_.push_back(k);
        bytes_ += b;
    }

    // A phantom `insert` laid down for `k` (`six_columns` runs the insert
    // loop before it builds anything, momwire#1389) takes its factors: the
    // queue, the byte count and the counters are the ones `insert` left, and
    // only the entry's `v` changes. False if `k` is not a phantom of `b`
    // bytes, which the plan rules out (`six_columns` refuses the call).
    bool fill(const Key &k, std::shared_ptr<const HeadMid> v, size_t b) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(k);
        if (it == map_.end() || it->second.v || it->second.b != b || !v) return false;
        it->second.v = std::move(v);
        live_ += b;
        return true;
    }

    // Bytes of the entries the cache holds with their factors (phantoms
    // weigh nothing here).
    size_t live() {
        std::lock_guard<std::mutex> lk(mu_);
        return live_;
    }

    // Which of the inserts `keys[i]` / `bytes[i]`, made in order by `insert`
    // from the cache as it stands, are still in it after the last one: the
    // same queue walk as `insert`'s, on keys and byte counts alone. 1 for a
    // survivor, 0 for an insert that is skipped (too big, or its key already
    // present) or evicted by a later one.
    std::vector<char> survivors(const std::vector<Key> &keys,
                                const std::vector<size_t> &bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        std::deque<std::pair<Key, std::ptrdiff_t>> q;  // -1: already held
        std::unordered_map<Key, size_t, KeyHash> held;
        for (const Key &k : order_) {
            q.emplace_back(k, -1);
            held.emplace(k, map_.at(k).b);
        }
        size_t total = bytes_;
        for (size_t i = 0; i < keys.size(); ++i) {
            const size_t b = bytes[i];
            if (b > max_bytes_ || held.count(keys[i])) continue;
            while (total + b > max_bytes_ && !q.empty()) {
                auto it = held.find(q.front().first);
                total -= it->second;
                held.erase(it);
                q.pop_front();
            }
            q.emplace_back(keys[i], static_cast<std::ptrdiff_t>(i));
            held.emplace(keys[i], b);
            total += b;
        }
        std::vector<char> out(keys.size(), 0);
        for (const auto &e : q)
            if (e.second >= 0) out[static_cast<size_t>(e.second)] = 1;
        return out;
    }

    // Phantoms still held after an insert loop (`FreshHold` guarantees none;
    // a find must never serve one). Removed, and counted.
    size_t clear_phantoms() {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (auto it = order_.begin(); it != order_.end();) {
            auto m = map_.find(*it);
            if (m->second.v) {
                ++it;
                continue;
            }
            bytes_ -= m->second.b;
            map_.erase(m);
            it = order_.erase(it);
            ++n;
        }
        return n;
    }

    size_t hits() const { return hits_; }
    size_t misses() const { return misses_; }
    size_t evictions() const { return evictions_; }
    size_t entries() const { return map_.size(); }
    size_t bytes() const { return bytes_; }
    size_t max_bytes() const { return max_bytes_; }
    size_t fresh_peak() const { return fresh_peak_; }
    size_t resident_peak() const { return resident_peak_; }
    size_t dropped() const { return dropped_; }
    // One call's tally (`FreshHold`), after its parallel regions.
    void note_call(size_t peak, size_t resident, size_t dropped, size_t phantoms) {
        std::lock_guard<std::mutex> lk(mu_);
        fresh_peak_ = std::max(fresh_peak_, peak);
        resident_peak_ = std::max(resident_peak_, resident);
        dropped_ += dropped;
        phantoms_left_ += phantoms;
    }
    size_t phantoms_left() const { return phantoms_left_; }
    // Held by `six_columns` for a whole call on this cache: its lookups, the
    // plan, the phantom insert loop, the build and the fill (momwire#1389).
    std::mutex &call_mutex() { return call_mu_; }

  private:
    size_t max_bytes_;
    size_t bytes_ = 0, hits_ = 0, misses_ = 0, evictions_ = 0;
    size_t fresh_peak_ = 0, resident_peak_ = 0, dropped_ = 0, phantoms_left_ = 0;
    size_t live_ = 0;  // bytes of the entries held with factors
    std::vector<uint64_t> context_;
    struct Entry {
        std::shared_ptr<const HeadMid> v;
        size_t b;
    };
    std::unordered_map<Key, Entry, KeyHash> map_;
    std::deque<Key> order_;
    std::mutex mu_;
    std::mutex call_mu_;
};

}  // namespace

struct ColumnCache::Impl : ColumnCacheImpl {
    using ColumnCacheImpl::ColumnCacheImpl;
};
ColumnCache::ColumnCache(size_t max_bytes) : impl(new Impl(max_bytes)) {}
ColumnCache::~ColumnCache() = default;
size_t ColumnCache::hits() const { return impl->hits(); }
size_t ColumnCache::misses() const { return impl->misses(); }
size_t ColumnCache::evictions() const { return impl->evictions(); }
size_t ColumnCache::entries() const { return impl->entries(); }
size_t ColumnCache::bytes() const { return impl->bytes(); }
size_t ColumnCache::max_bytes() const { return impl->max_bytes(); }
size_t ColumnCache::fresh_peak() const { return impl->fresh_peak(); }
size_t ColumnCache::resident_peak() const { return impl->resident_peak(); }
size_t ColumnCache::dropped() const { return impl->dropped(); }
size_t ColumnCache::phantoms_left() const { return impl->phantoms_left(); }

}  // namespace ni_core

namespace mw899 {

// One column's rule and factors into `s`, through `cache` when there is one:
// the head + mid factors from `hm` (a hit) or built here into `*fresh` (a
// miss), the tail built as always. Returns K, the rule's node count.
static size_t column_build(double rho, double k_p, const cd &kpc,
                           const cd &km, double s_min, double lam_mult, int p,
                           double detour, const double *gx, const double *gw,
                           int ng, bool cached, double a_head, double lam_top,
                           const HeadMid *hm,
                           std::shared_ptr<const HeadMid> *fresh, Scratch &s) {
    if (!cached) {
        column_rule(rho, k_p, km, s_min, lam_mult, p, detour, gx, gw, ng, s);
        column_factors(kpc, km, s);
        return s.lam.size();
    }
    if (hm == nullptr) {
        auto h = std::make_shared<HeadMid>();
        s.lam.clear();
        s.w.clear();
        column_head_mid(rho, k_p, km, a_head, lam_top, p, detour, gx, gw, ng, s);
        head_mid_factors(kpc, km, s, *h);
        hm = h.get();
        *fresh = std::move(h);
    }
    s.lam.clear();
    s.w.clear();
    column_tail(rho, s_min, lam_top, p, gx, gw, ng, s);
    return column_factors_joined(kpc, km, *hm, s);
}

// ---------------------------------------------------------------------------
// The GRID route (momwire#1860 L1), OPT-IN: `six_columns(..., grid=true)`,
// which Python asks for under the experimental feature `factored_columns`
// (`_features`, reach 1, native) and no executable asks for. With grid off
// nothing below runs and every column is the member route, bit for bit.
//
// A column whose members take few distinct heights z and depths z' -- the
// coaxial rod x vertical column of a buried rod under a vertical is every z
// x every z', 57k members over ~600 distinct values at efhw_hi -- pays
// `column_member`'s complex exponential per node per member, though
// e^{gamma_m z' - gamma_p z} is e^{-gamma_p z} e^{gamma_m z'}. Here each
// factor is taken ONCE per distinct value and node, into a (value x K)
// table, and a member forms the node's exponential as the product of its two
// rows, in a fixed order (one complex product, spelled through mw_fma). The
// six sums after that are `column_member`'s, line for line, for several
// members at a time (`grid_members`). No BLAS.
//
// NOT bit-identical to the member route: e^a e^b and e^{a+b} differ in the
// last bits, and a node under the smallest normal double is flushed to zero
// (`GridFlushGuard`). Both factors' exponents have the sign of the combined
// one (z >= 0 >= z', and the route is taken only when every Re gamma >= 0),
// so nothing cancels and the product is a few ulp from the fused
// exponential at every node; the #1860 PR has the measured Z and input
// impedance moves. Which columns take it depends on the members alone, so a
// column's answer does not depend on the call that carries it, the thread
// count or the parallel unit.
//
// Taken when the column has at least MW_GRID_MIN_MEMBERS members and at
// least MW_GRID_GAIN members per distinct value: the table costs (nz + nz')
// exponentials per node and the members one product each, against one
// exponential per member per node. The table is capped at
// MW_GRID_MAX_DOUBLES per column (64 MB); a column over it keeps the member
// route.
static const std::ptrdiff_t MW_GRID_MIN_MEMBERS = 64;
static const std::ptrdiff_t MW_GRID_GAIN = 4;
static const size_t MW_GRID_MAX_DOUBLES = size_t(1) << 23;
// ln of the smallest normal double, rounded up (e^{-708} = 3.3e-308 >
// DBL_MIN = 2.2e-308): see `grid_members`.
static const double MW_EXP_NORMAL = -708.0;

struct Grid {
    std::vector<double> uz, uzp;        // distinct z and z', ascending
    std::vector<std::int32_t> iz, izp;  // each member's row in them
    // Row r of (pr, pi) is e^{-gamma_p uz[r]} at every node; row r of
    // (mr, mi) is e^{gamma_m uzp[r]}. Stride K.
    std::vector<double> pr, pi, mr, mi;
};

// The distinct values of v[lo, hi), ascending, -0.0 folded into +0.0 so the
// row a member reads does not depend on which zero a library's sort kept.
static void grid_distinct(const double *v, std::ptrdiff_t lo, std::ptrdiff_t hi,
                          std::vector<double> &u) {
    u.clear();
    for (std::ptrdiff_t i = lo; i < hi; ++i) u.push_back(v[i] + 0.0);
    std::sort(u.begin(), u.end());
    u.erase(std::unique(u.begin(), u.end()), u.end());
}

static std::int32_t grid_row_of(const std::vector<double> &u, double x) {
    return static_cast<std::int32_t>(
        std::lower_bound(u.begin(), u.end(), x + 0.0) - u.begin());
}

// Whether column [lo, hi) is grid-shaped, and if so each member's rows.
static bool grid_index(const double *z, const double *zp, std::ptrdiff_t lo,
                       std::ptrdiff_t hi, Grid &g) {
    const std::ptrdiff_t n = hi - lo;
    if (n < MW_GRID_MIN_MEMBERS) return false;
    grid_distinct(z, lo, hi, g.uz);
    grid_distinct(zp, lo, hi, g.uzp);
    const std::ptrdiff_t nv =
        static_cast<std::ptrdiff_t>(g.uz.size() + g.uzp.size());
    if (MW_GRID_GAIN * nv > n) return false;
    g.iz.resize(static_cast<size_t>(n));
    g.izp.resize(static_cast<size_t>(n));
    for (std::ptrdiff_t i = lo; i < hi; ++i) {
        g.iz[i - lo] = grid_row_of(g.uz, z[i]);
        g.izp[i - lo] = grid_row_of(g.uzp, zp[i]);
    }
    return true;
}

// Whether the built rule (s, K) can take the grid's tables: within the cap,
// and every Re gamma >= 0, so each factor is at most 1 in modulus and the
// split exponential can neither overflow nor cancel. Sizes the tables.
static bool grid_ready(const Scratch &s, size_t K, Grid &g) {
    const size_t nv = g.uz.size() + g.uzp.size();
    if (K == 0 || nv * K * 2 > MW_GRID_MAX_DOUBLES) return false;
    for (size_t k = 0; k < K; ++k)
        if (!(s.gpr[k] >= 0.0 && s.gmr[k] >= 0.0)) return false;
    g.pr.resize(g.uz.size() * K);
    g.pi.resize(g.uz.size() * K);
    g.mr.resize(g.uzp.size() * K);
    g.mi.resize(g.uzp.size() * K);
    return true;
}

// Table row r: r < nz is e^{-gamma_p uz[r]}, else e^{gamma_m uzp[r - nz]}.
// The exponential is the member route's own step (libmvec, mw_vmath or libm
// by build, MW_BLOCK nodes at a time). Rows are independent, so filling them
// on any number of threads gives the same table.
static void grid_fill_row(const Scratch &s, size_t K, Grid &g, size_t r) {
    const size_t nz = g.uz.size();
    const bool above = r < nz;
    const double x = above ? g.uz[r] : g.uzp[r - nz];
    const double *gr = above ? s.gpr.data() : s.gmr.data();
    const double *gi = above ? s.gpi.data() : s.gmi.data();
    double *orow = above ? g.pr.data() + r * K : g.mr.data() + (r - nz) * K;
    double *oirow = above ? g.pi.data() + r * K : g.mi.data() + (r - nz) * K;
    // -gamma_p z above, +gamma_m z' below: a sign on the value, exact.
    const double xs = above ? -x : x;
    double ar[MW_BLOCK], ai[MW_BLOCK];
    for (size_t k0 = 0; k0 < K; k0 += MW_BLOCK) {
        const int nb = static_cast<int>(std::min<size_t>(MW_BLOCK, K - k0));
        for (int j = 0; j < nb; ++j) {
            ar[j] = gr[k0 + j] * xs;
            ai[j] = gi[k0 + j] * xs;
        }
        double *er = orow + k0, *ei = oirow + k0;
#if MW_NI_VMATH
        mw_vmath::exp_cis_lanes<vmath_backend>(ar, ai, er, ei, nb);
#else
        MW_NI_SIMD()
        for (int j = 0; j < nb; ++j) {
            const double ex = exp(ar[j]);
            er[j] = ex * cos(ai[j]);
            ei[j] = ex * sin(ai[j]);
        }
#endif
        // Below the smallest normal double, zero (`grid_members` says why):
        // the member reads this row as an operand of every product.
        MW_NI_SIMD()
        for (int j = 0; j < nb; ++j) {
            const bool keep = ar[j] >= MW_EXP_NORMAL;
            er[j] = keep ? er[j] : 0.0;
            ei[j] = keep ? ei[j] : 0.0;
        }
    }
}

// `column_member` on the grid, for M members of one column at once (i0 ..
// i0 + M): the same blocks, the same underflow skip (each member's combined
// exponent, spelled as there, so a block is dead for a member here exactly
// when it is dead there), and each member's six sums formed in the same
// order as `column_member` forms them -- node j into lane j % MW_LANES of
// its column, in order within the lane, the lanes combined pairwise per
// block. Only the node's exponential differs: the product of the member's
// two table rows.
//
// The M members share each load of the factor planes, which is what the
// member route cannot do (its exponential is per member, so it is one
// member's reduction at a time): there a member streams all twelve planes
// from L2 for six dot products, and that, not the arithmetic, was its cost
// once the exponential left the loop. A member's operations do not depend
// on which members share its group, so the answer is the same in any group
// (G-1860-2 permutes a column's members and asks for the same bits).
// Subnormals flushed to zero for the length of a group's sums (x86's FTZ and
// DAZ, restored on the way out). A tail node of a live block can sit far
// below the smallest normal double: the member route's exp returns a
// subnormal or 0 there, and the product here would too, but on x86 every
// operation that reads or writes a subnormal takes a microcode assist --
// 13 % of the live nodes of the efhw_hi coaxial column, enough that the
// route first ran at a third of its arithmetic speed. Flushing them drops
// what is under 2.3e-308 of a node and nothing else. The control word is
// per thread, so the guard is too. Elsewhere (arm64 handles subnormals at
// speed) it is nothing.
#if defined(__SSE2__) || defined(_M_X64)
struct GridFlushGuard {
    unsigned int saved;
    GridFlushGuard() : saved(_mm_getcsr()) { _mm_setcsr(saved | 0x8040u); }
    ~GridFlushGuard() { _mm_setcsr(saved); }
    GridFlushGuard(const GridFlushGuard &) = delete;
    GridFlushGuard &operator=(const GridFlushGuard &) = delete;
};
#else
struct GridFlushGuard {};
#endif

template <int M>
static void grid_members(const Scratch &s, size_t K, const Grid &g,
                         std::ptrdiff_t lo, std::ptrdiff_t i0, const double *z,
                         const double *zp, std::complex<double> *out) {
    double accr[M][6], acci[M][6];
    const double *Pr[M], *Pi[M], *Mr[M], *Mi[M];
    double zz[M], zzp[M];
    for (int m = 0; m < M; ++m) {
        for (int c = 0; c < 6; ++c) accr[m][c] = acci[m][c] = 0.0;
        const std::ptrdiff_t i = i0 + m;
        const size_t a = static_cast<size_t>(g.iz[i - lo]) * K;
        const size_t b = static_cast<size_t>(g.izp[i - lo]) * K;
        Pr[m] = g.pr.data() + a;
        Pi[m] = g.pi.data() + a;
        Mr[m] = g.mr.data() + b;
        Mi[m] = g.mi.data() + b;
        zz[m] = z[i];
        zzp[m] = zp[i];
    }
    double er[M][MW_BLOCK], ei[M][MW_BLOCK];
    const double *gpr = s.gpr.data(), *gmr = s.gmr.data();
    const GridFlushGuard flush;
    for (size_t k0 = 0; k0 < K; k0 += MW_BLOCK) {
        const int nb =
            static_cast<int>(std::min<size_t>(MW_BLOCK, K - k0));
        bool live[M];
        bool any = false;
        double ar[MW_BLOCK];
        for (int m = 0; m < M; ++m) {
            int lv = 0;
            const double zm = zz[m], zpm = zzp[m];
            // An OR is exact in any order (the #1193 rule allows it).
            MW_NI_SIMD(reduction(|: lv))
            for (int j = 0; j < nb; ++j) {
                ar[j] = mw_fma::fma(gmr[k0 + j], zpm, -(gpr[k0 + j] * zm));
                lv |= ar[j] >= MW_EXP_ZERO;
            }
            live[m] = lv != 0;
            any = any || live[m];
            if (!live[m]) continue;  // exactly zero on the member route too
            const double *pr = Pr[m] + k0, *pi = Pi[m] + k0;
            const double *mr = Mr[m] + k0, *mi = Mi[m] + k0;
            double *rr = er[m], *ri = ei[m];
            MW_NI_SIMD()
            for (int j = 0; j < nb; ++j) {
                rr[j] = mw_fma::fma(pr[j], mr[j], -(pi[j] * mi[j]));
                ri[j] = mw_fma::fma(pr[j], mi[j], pi[j] * mr[j]);
            }
        }
        if (!any) continue;
        static_assert(MW_LANES == 4, "the lane combine is written for four");
        for (int c = 0; c < 6; ++c) {
            const double *fr = s.fr.data() + c * K + k0;
            const double *fi = s.fi.data() + c * K + k0;
            mw_lanes sr[M], si[M];
            for (int m = 0; m < M; ++m) {
#if defined(__GNUC__)
                sr[m] = mw_lanes{0.0, 0.0, 0.0, 0.0};
                si[m] = mw_lanes{0.0, 0.0, 0.0, 0.0};
#else
                for (int l = 0; l < MW_LANES; ++l) sr[m][l] = si[m][l] = 0.0;
#endif
            }
            int j = 0;
            for (; j + MW_LANES <= nb; j += MW_LANES) {
#if defined(__GNUC__)
                mw_lanes x, y;  // memcpy: unaligned loads, no aliasing
                std::memcpy(&x, fr + j, sizeof x);
                std::memcpy(&y, fi + j, sizeof y);
                for (int m = 0; m < M; ++m) {
                    if (!live[m]) continue;
                    mw_lanes a, b;
                    std::memcpy(&a, er[m] + j, sizeof a);
                    std::memcpy(&b, ei[m] + j, sizeof b);
                    const mw_lanes by = b * y, bx = b * x;
                    mw_lanes p, q;
                    for (int l = 0; l < MW_LANES; ++l) {
                        p[l] = mw_fma::fma(a[l], x[l], -by[l]);
                        q[l] = mw_fma::fma(a[l], y[l], bx[l]);
                    }
                    sr[m] += p;
                    si[m] += q;
                }
#else
                for (int m = 0; m < M; ++m) {
                    if (!live[m]) continue;
                    for (int l = 0; l < MW_LANES; ++l) {
                        sr[m][l] += mw_fma::fma(er[m][j + l], fr[j + l],
                                                -(ei[m][j + l] * fi[j + l]));
                        si[m][l] += mw_fma::fma(er[m][j + l], fi[j + l],
                                                ei[m][j + l] * fr[j + l]);
                    }
                }
#endif
            }
            for (int m = 0; m < M; ++m) {
                if (!live[m]) continue;
                for (int jj = j, l = 0; jj < nb; ++jj, ++l) {
                    sr[m][l] += mw_fma::fma(er[m][jj], fr[jj], -(ei[m][jj] * fi[jj]));
                    si[m][l] += mw_fma::fma(er[m][jj], fi[jj], ei[m][jj] * fr[jj]);
                }
                accr[m][c] += (sr[m][0] + sr[m][1]) + (sr[m][2] + sr[m][3]);
                acci[m][c] += (si[m][0] + si[m][1]) + (si[m][2] + si[m][3]);
            }
        }
    }
    for (int m = 0; m < M; ++m)
        for (int c = 0; c < 6; ++c)
            out[6 * (i0 + m) + c] = std::complex<double>(accr[m][c], acci[m][c]);
}

// The members of grid column [lo, hi) from a to b (a - lo a multiple of
// MW_GRID_GROUP), MW_GRID_GROUP at a time and the remainder alone.
static const std::ptrdiff_t MW_GRID_GROUP = 4;

static void grid_span(const Scratch &s, size_t K, const Grid &g,
                      std::ptrdiff_t lo, std::ptrdiff_t a, std::ptrdiff_t b,
                      const double *z, const double *zp,
                      std::complex<double> *out) {
    std::ptrdiff_t i = a;
    for (; i + MW_GRID_GROUP <= b; i += MW_GRID_GROUP)
        grid_members<MW_GRID_GROUP>(s, K, g, lo, i, z, zp, out);
    for (; i < b; ++i) grid_members<1>(s, K, g, lo, i, z, zp, out);
}
}  // namespace mw899

// The steepest-descent route for FAR columns (momwire#1595 D1b):
// `_near_interface._six_columns_sdp`'s twin, the same nodes and the same
// decisions. With lam = k_p sin w and gamma_p = j k_p cos w, the H0^(2) half
// of the J0 integral is a Gaussian e^{-k_p R s^2} on the path cos(w - theta)
// = 1 - j s^2, so one fixed rule (96 Gauss nodes on s, plus a pseudo-node for
// the subtracted Zenneck pole and 2 x 32 keyhole nodes down k_m's cut when
// the path passes left of it) serves every far column that the head / mid /
// tail rule needs thousands of nodes for. The Python walk is the reference;
// the constants are its, transcribed (a twin that let them drift would not
// be a twin). The rule is built into the Scratch planes `column_factors`
// writes, so `column_member` sums it unchanged.
#include "_near_interface_sdp_inline.h"

namespace mw1595 {
using cd = std::complex<double>;
using mw899::Scratch;
// `_column_factors` at one node with both gammas given and the weight wk.
static inline void factors(const cd &lam, const cd &wk, const cd &g_p, const cd &g_m,
                           const cd &k_p, const cd &k_m, cd *f) {
    const cd u = 2.0 * lam / (g_p + g_m);
    const cd v = 2.0 * lam / (k_m * k_m * g_p + k_p * k_p * g_m);
    const cd wv = (g_p - g_m) * v;
    f[0] = u * wk;
    f[1] = v * wk;
    f[2] = wv * wk;
    f[3] = -g_p * wv * wk;
    f[4] = -g_p * g_m * v * wk;
    f[5] = g_m * wv * wk;
}

// `_sdp_factors` at one path point s, times the quadrature weight `ws`.
static inline void path_node(const cd &s, double theta, double rho, double k_p, const cd &k_m,
                             const cd &ws, cd *f, cd &g_p, cd &g_m) {
    cd w, dpsi;
    path(theta, s, w, dpsi);
    const cd lam = k_p * std::sin(w);
    const cd wn = 0.5 * hankel2_0(lam * rho) * (k_p * std::cos(w) * dpsi);
    g_p = cd(0.0, 1.0) * k_p * std::cos(w);
    g_m = mw_branch::gamma_cut(lam, k_m);
    factors(lam, wn * ws, g_p, g_m, cd(k_p, 0.0), k_m, f);
}

// `_sdp_pole`: the Zenneck pole's s_p and its residue in s, false when there
// is no pole on this sheet or the contour round it does not settle.
static bool pole(double k_p, const cd &k_m, double theta, double rho, cd &sp, cd *res) {
    const cd j(0.0, 1.0);
    const cd lam = k_p * k_m / std::sqrt(k_p * k_p + k_m * k_m);
    const cd cw = j * k_p * mw_branch::gamma_cut(lam, k_m) / (k_m * k_m);
    const cd wp = -j * std::log(cw + j * lam / k_p);
    sp = std::sqrt(-j * (1.0 - std::cos(wp - theta)));
    const cd guess = (wp - theta) / cd(1.0, 1.0);
    if (std::abs(-sp - guess) < std::abs(sp - guess)) sp = -sp;
    {
        cd w, dpsi;
        path(theta, sp, w, dpsi);
        const cd lam_p = k_p * std::sin(w);
        const cd d = k_m * k_m * (j * k_p * std::cos(w)) +
                     k_p * k_p * mw_branch::gamma_cut(lam_p, k_m);
        if (std::abs(d) > 1e-9 * std::norm(k_m) * k_p) return false;
    }
    // A trapezoid contour integral round s_p; two radii must agree.
    // A contour that is not finite is no pole (the walk's words: where the
    // formula's root is spurious the circle can cross gamma_p + gamma_m = 0).
    auto contour = [&](double radius, cd *out) {
        const int m = 64;
        for (int c = 0; c < 6; ++c) out[c] = 0.0;
        for (int i = 0; i < m; ++i) {
            const double ang = 2.0 * M_PI * (i + 0.5) / m;
            const cd off = radius * cd(std::cos(ang), std::sin(ang));
            cd f[6], gp, gm;
            path_node(sp + off, theta, rho, k_p, k_m, cd(1.0, 0.0), f, gp, gm);
            for (int c = 0; c < 6; ++c) out[c] += f[c] * off;
        }
        bool finite = true;
        for (int c = 0; c < 6; ++c) {
            out[c] /= double(m);
            finite = finite && std::isfinite(out[c].real()) && std::isfinite(out[c].imag());
        }
        return finite;
    };
    double radius = (sp != cd(0.0, 0.0)) ? std::min(1e-2, 0.5 * std::abs(sp)) : 1e-2;
    if (!contour(radius, res)) return false;
    for (int it = 0; it < 6; ++it) {
        cd half[6];
        if (!contour(0.5 * radius, half)) return false;
        double dmax = 0.0, rmax = 0.0;
        for (int c = 0; c < 6; ++c) {
            dmax = std::max(dmax, std::abs(half[c] - res[c]));
            rmax = std::max(rmax, std::abs(res[c]));
        }
        if (dmax <= 1e-12 * std::max(rmax, 1e-300)) return true;
        radius *= 0.5;
        for (int c = 0; c < 6; ++c) res[c] = half[c];
    }
    return false;
}

// `_sdp_nodes` into the Scratch planes (`column_factors`' layout). Returns K.
static size_t build(double rho, double k_p, const cd &k_m, double theta, double kr,
                    Scratch &s) {
    const cd j(0.0, 1.0);
    const Rule &g = rule_n();
    const double S = std::sqrt(SDP_TAIL / kr);
    std::vector<cd> F;  // node-major, 6 per node
    std::vector<cd> GP, GM;
    F.reserve(6 * (SDP_N + 1 + 2 * SDP_NCUT));
    auto push = [&](const cd *f, const cd &gp, const cd &gm) {
        for (int c = 0; c < 6; ++c) F.push_back(f[c]);
        GP.push_back(gp);
        GM.push_back(gm);
    };
    for (int i = 0; i < SDP_N; ++i) {
        cd f[6], gp, gm;
        path_node(cd(S * g.x[i], 0.0), theta, rho, k_p, k_m, cd(S * g.w[i], 0.0), f, gp, gm);
        push(f, gp, gm);
    }
    cd sp, res[6];
    if (pole(k_p, k_m, theta, rho, sp, res) && std::abs(std::sqrt(kr) * sp) <= SDP_A_MAX) {
        const cd a = std::sqrt(kr) * sp;
        const cd whole = a.imag() > 0.0 ? j * M_PI * Faddeeva::w(a, 0.0)
                                        : -j * M_PI * Faddeeva::w(-a, 0.0);
        cd gsum = 0.0;
        for (int i = 0; i < SDP_N; ++i) {
            const double si = S * g.x[i];
            gsum += std::exp(-kr * (si * si - sp * sp)) / (si - sp) * (S * g.w[i]);
        }
        const cd corr = std::exp(kr * sp * sp) * whole - gsum;
        cd f1[6], gp1, gm1;
        path_node(sp, theta, rho, k_p, k_m, cd(1.0, 0.0), f1, gp1, gm1);
        cd f[6];
        for (int c = 0; c < 6; ++c) f[c] = res[c] * corr;
        push(f, gp1, gm1);
    }
    if (k_m.imag() < 0.0 && encloses(k_p, k_m, theta, S)) {
        const Rule &c = rule_cut();
        const double t_max = SDP_CUT_T / rho;
        const double rt = std::sqrt(t_max);
        std::vector<cd> fb, gpb, gmb;
        for (int i = 0; i < SDP_NCUT; ++i) {
            const double u = 0.5 * (c.x[i] + 1.0) * rt;
            const double dt = 2.0 * u * 0.5 * rt * c.w[i];
            const cd lam(k_m.real(), k_m.imag() - u * u);
            const cd gp = mw_branch::gamma_cut(lam, cd(k_p, 0.0));
            const cd gm = mw_branch::gamma_cut(lam, k_m);
            const cd h = 0.5 * hankel2_0(lam * rho) * j * dt;
            cd f[6];
            factors(lam, h, gp, gm, cd(k_p, 0.0), k_m, f);
            push(f, gp, gm);
            factors(lam, -h, gp, -gm, cd(k_p, 0.0), k_m, f);
            for (int q = 0; q < 6; ++q) fb.push_back(f[q]);
            gpb.push_back(gp);
            gmb.push_back(-gm);
        }
        // Python's order: the 32 nodes of one cut side, then the other's.
        const size_t n0 = GP.size() - SDP_NCUT;
        std::vector<cd> Fa(F.begin() + 6 * n0, F.end()), gpa(GP.begin() + n0, GP.end()),
            gma(GM.begin() + n0, GM.end());
        F.resize(6 * n0);
        GP.resize(n0);
        GM.resize(n0);
        F.insert(F.end(), Fa.begin(), Fa.end());
        F.insert(F.end(), fb.begin(), fb.end());
        GP.insert(GP.end(), gpa.begin(), gpa.end());
        GP.insert(GP.end(), gpb.begin(), gpb.end());
        GM.insert(GM.end(), gma.begin(), gma.end());
        GM.insert(GM.end(), gmb.begin(), gmb.end());
    }
    const size_t K = GP.size();
    s.gpr.resize(K);
    s.gpi.resize(K);
    s.gmr.resize(K);
    s.gmi.resize(K);
    s.fr.resize(6 * K);
    s.fi.resize(6 * K);
    for (size_t k = 0; k < K; ++k) {
        s.gpr[k] = GP[k].real();
        s.gpi[k] = GP[k].imag();
        s.gmr[k] = GM[k].real();
        s.gmi[k] = GM[k].imag();
        for (int c = 0; c < 6; ++c) {
            s.fr[c * K + k] = F[6 * k + c].real();
            s.fi[c * K + k] = F[6 * k + c].imag();
        }
    }
    return K;
}
}  // namespace mw1595

namespace ni_core {

namespace {
// A raw array read as `unchecked<1>` reads, for `s_min_of`.
struct Arr {
    const double *p;
    double operator()(std::ptrdiff_t i) const { return p[i]; }
};
}  // namespace

namespace {
// The misses' fresh head + mid entries, held only while the cache keeps them
// after this call (momwire#2235, momwire#2253).
//
// `six_columns` looks every column up BEFORE its parallel regions and inserts
// the misses' new entries AFTER them, in column order, so that what the cache
// holds does not depend on the schedule. Holding every fresh entry until then
// costs 16 K_hm doubles a miss column (~49-58 KB at K_hm = 384-456), and a
// crossing fill asks one call for up to ~2e5 columns, nearly all misses, of
// which a 16 MiB cache keeps ~300.
//
// What the insert loop leaves is decided by the keys and byte counts alone:
// `ColumnCacheImpl::insert` reads nothing else. Both are known before any
// column is built -- the key is (rho, a_head, lam_top), and K_hm is
// `head_mid_nodes`, the count `column_head_mid` builds -- so the loop is
// walked once up front on them (`ColumnCacheImpl::survivors`), and a miss
// keeps its fresh entry only if it is one the loop leaves in the cache. Every
// other is dropped as soon as its column is built, and the loop inserts it as
// a PHANTOM (its key and bytes, no factors): the queue goes through the same
// states, every phantom is skipped or evicted before the loop ends, and the
// cache the next call sees is the one it saw before, entry for entry, with the
// same hit, miss and eviction counts. The cache is value-neutral besides (a
// hit and a miss read the same floats), so nothing here moves an answer.
//
// So one call holds at most the survivors (under `max_bytes` together) plus
// the entry each thread is building. The #2235 rule this replaces dropped an
// entry only when misses with a key of their OWN followed it, so a call whose
// keys were mostly shared -- (label, rho) columns from a labelled end span --
// held every fresh entry it built (20,000 columns over 10,000 rho: 958 MiB).
class FreshHold {
  public:
    using Fresh = std::vector<std::shared_ptr<const mw899::HeadMid>>;
    // `bytes[c]`: column c's planned entry bytes (0: no fresh entry);
    // `keep[c]`: whether the insert loop leaves it in the cache.
    FreshHold(Fresh &fresh, std::vector<size_t> bytes, std::vector<char> keep,
              ColumnCacheImpl *cc)
        : fresh_(fresh), bytes_(std::move(bytes)), keep_(std::move(keep)), cc_(cc) {}

    // Column c is built (its fresh entry, if a miss, in fresh[c]).
    void built(std::ptrdiff_t c) {
        if (!fresh_[c]) return;
        const size_t b = fresh_[c]->bytes();
        std::lock_guard<std::mutex> lk(mu_);
        if (b != bytes_[c]) ++mismatched_;
        held_ += b;
        peak_ = std::max(peak_, held_);
        resident_ = std::max(resident_, held_ + cc_->live());
        if (!keep_[c]) {
            fresh_[c].reset();
            held_ -= b;
            ++dropped_;
        }
    }
    size_t size(std::ptrdiff_t c) const { return bytes_[c]; }
    size_t peak() const { return peak_; }
    // The most bytes of head + mid entries alive at once on this call's
    // account: the cache's entries with factors plus the fresh ones held
    // (momwire#1389). Not counted: an entry this call hit, which its own
    // reference keeps alive after the cache lets it go.
    size_t resident() const { return resident_; }
    size_t dropped() const { return dropped_; }
    // Entries whose built size is not the planned one: 0, or the plan walked
    // a different loop than `insert` will (`six_columns` refuses the call).
    size_t mismatched() const { return mismatched_; }

  private:
    Fresh &fresh_;
    std::vector<size_t> bytes_;
    std::vector<char> keep_;
    ColumnCacheImpl *cc_;
    size_t held_ = 0, peak_ = 0, resident_ = 0, dropped_ = 0, mismatched_ = 0;
    std::mutex mu_;
};
}  // namespace

void six_columns(double k_p, std::complex<double> k_m, const double *rho,
                 const std::ptrdiff_t *offsets, std::ptrdiff_t nc, const double *z,
                 const double *zp, std::ptrdiff_t n, double lam_mult, int p, double detour,
                 int n_threads, const double *gx, const double *gw, int ng,
                 uintptr_t cancel_flag, ColumnCache *cache, std::complex<double> *out,
                 bool lanes, bool sdp, bool grid) {
    if (offsets[0] != 0 || offsets[nc] != n)
        throw std::invalid_argument("offsets must span 0 .. len(z)");
    for (std::ptrdiff_t c = 0; c < nc; ++c)
        if (offsets[c + 1] < offsets[c])
            throw std::invalid_argument("offsets must be non-decreasing");
    if (ng < 1) throw std::invalid_argument("bad Gauss rule");
    // `p` is the resolution ladder, not a size knob: 2^p panels per seeded
    // interval. Bounded so a typo asks for a refusal rather than a terabyte.
    if (p < 0 || p > 20) throw std::invalid_argument("column p out of range");
    const double *gxp = gx;
    const double *gwp = gw;

    // The Python walk's domain raises, BEFORE the parallel region (a throw
    // cannot cross an omp boundary) and before any column is built — a bad
    // member anywhere refuses the whole call, as `six_columns` does.
    for (std::ptrdiff_t c = 0; c < nc; ++c) {
        for (std::ptrdiff_t i = offsets[c]; i < offsets[c + 1]; ++i) {
            if (!(z[i] >= 0.0 && zp[i] <= 0.0))
                throw std::invalid_argument("need z >= 0 >= zp");
            if (rho[c] < 0.0 || (z[i] - zp[i]) + rho[c] <= 0.0)
                throw std::invalid_argument("need R > 0");
        }
    }

    const mw_contour::cd kpc(k_p, 0.0);
    const mw_contour::cd km(k_m);

    // Which columns are FAR ones (momwire#1595 D1b): those take the
    // steepest-descent rule, built per column like any other, and never
    // touch the column cache (theirs is a different rule, and cheap).
    std::vector<char> c_far(nc, 0);
    std::vector<double> c_theta(nc, 0.0), c_kr(nc, 0.0);
    if (sdp)
        for (std::ptrdiff_t c = 0; c < nc; ++c)
            c_far[c] = mw1595::far_column(rho[c], z, offsets[c], offsets[c + 1], k_p,
                                          c_theta[c], c_kr[c]);

    // The thread count is the CALLER's policy, held to what OpenMP would
    // have used anyway so a pin below it survives: `_near_interface` passes
    // the PHYSICAL core count, for the reason #898 measured on the numpy
    // route's gemm and this kernel repeats — libmvec exp/sincos saturates a
    // core's FPU, so the hyperthread siblings contend rather than add. On
    // this 4c/8t box the BLE N = 4 kernel reads 95 ms at 1 thread, 40 ms at
    // 4 and 46 ms at 8.
    int nt = 1;
#ifdef _OPENMP
    nt = omp_get_max_threads();
    if (n_threads > 0) nt = std::min(nt, n_threads);
    nt = std::max(nt, 1);
#endif

    // TWO parallel units, because a fill's columns differ by three orders in
    // member count and one unit cannot serve both. Measured on BLE 45 ft
    // N = 4 (the #899 census): 84 columns over four `designed_tables` calls,
    // and the largest call is one column of 3,024 members beside forty of
    // 108. Parallelising over columns alone left that one column — 40 % of
    // the call's members — on a single thread, and the kernel measured 1.0x
    // from one thread to four.
    //
    // The split is a FAIR SHARE, not a fixed size: a column carrying more
    // members than one thread's share of the whole call cannot be a unit,
    // because no schedule can divide it. Everything else stays a column,
    // which matters in the other direction — those forty 108-member columns
    // are better parallelised as columns than as forty serial rule builds.
    // At one thread the share is the whole call and nothing splits, which is
    // the right answer there too.
    //
    //   * by_column: `dynamic`, since K grows with rho (one panel per J0
    //     oscillation) and a fill's columns arrive in geometry order;
    //   * by_member: the rule built once in front of the loop, serial, then
    //     every member of it on all threads.
    const std::ptrdiff_t share = (n + nt - 1) / nt;
    std::vector<std::ptrdiff_t> by_column, by_member;
    for (std::ptrdiff_t c = 0; c < nc; ++c) {
        if (offsets[c + 1] == offsets[c]) continue;
        (offsets[c + 1] - offsets[c] > share ? by_member : by_column).push_back(c);
    }
    // The column units largest first (most members first, ties in column
    // order): `dynamic` hands them out in this order, so the big columns
    // start early and the small ones fill the gaps, rather than a big column
    // arriving last and running alone (longest processing time first). A
    // column's values are its own rule and its own members' sums, written to
    // its own rows, and the cache entries go in after the parallel region in
    // column order, so the order moves no bit. On the 600-segment stand-in
    // (a counterpoise wire 1 cm up, a rod below; Haswell, 4 threads) the
    // column region read 692 ms in geometry order and 459 ms in this one.
    // One thread runs them in any order alike, so it keeps geometry order.
    if (nt > 1)
        std::stable_sort(by_column.begin(), by_column.end(), [&](std::ptrdiff_t x, std::ptrdiff_t y) {
            return offsets[x + 1] - offsets[x] > offsets[y + 1] - offsets[y];
        });
    const std::ptrdiff_t n_col = static_cast<std::ptrdiff_t>(by_column.size());
    const std::ptrdiff_t n_mem = static_cast<std::ptrdiff_t>(by_member.size());

    // The column cache (see `mw899::ColumnCache`): every column's extents and
    // its head + mid lookup, here with the GIL held and before any thread
    // starts; the misses' new entries go in after the parallel regions.
    ColumnCacheImpl *cc = cache ? cache->impl.get() : nullptr;
    // One call at a time on a cache, from its lookups to its fill. The insert
    // loop below runs BEFORE the build, so this call's phantoms sit in the
    // cache for the whole build, and a second call on the same cache would
    // evict them, sweep them or plan against a queue they changed. Nothing in
    // the tree does that: every cache belongs to one fill (the Python
    // SheetPlan's, `_near_interface._new_column_cache`; a C++ `ni_eval::Memo`,
    // a local or one `BlockEval`'s), and each fill drives its calls one after
    // another from one thread, the parallelism being INSIDE this function.
    // But the binding releases the GIL and takes any cache, so two threads
    // can share one; this lock makes that safe (it serialises them; their
    // values are the uncached ones either way). Uncontended, it is one lock
    // a call. Taken before `sweep` below, so it is released after it.
    std::unique_lock<std::mutex> call_lock;
    if (cc) call_lock = std::unique_lock<std::mutex>(cc->call_mutex());
    std::vector<double> c_ah, c_lt;
    std::vector<std::shared_ptr<const mw899::HeadMid>> c_hit, c_new;
    if (cc) {
        cc->set_context(k_p, km, p, detour, gxp, gwp, ng);
        c_ah.assign(nc, 0.0);
        c_lt.assign(nc, 0.0);
        c_hit.resize(nc);
        c_new.resize(nc);
        for (std::ptrdiff_t c = 0; c < nc; ++c) {
            if (offsets[c + 1] == offsets[c] || c_far[c]) continue;
            mw899::column_extents(rho[c], k_p, km,
                                  mw899::s_min_of(Arr{z}, Arr{zp}, offsets[c], offsets[c + 1]),
                                  lam_mult, c_ah[c], c_lt[c]);
            c_hit[c] = cc->find(ColumnCacheImpl::key(rho[c], c_ah[c], c_lt[c]));
        }
    }
    const bool cached = cc != nullptr;
    // Each miss's entry bytes, from `head_mid_nodes` before anything is
    // built, and whether the insert loop leaves it in the cache (`FreshHold`).
    std::unique_ptr<FreshHold> hold;
    if (cc) {
        std::vector<size_t> bytes(nc, 0);
        std::vector<ColumnCacheImpl::Key> keys;
        std::vector<size_t> key_bytes;
        std::vector<std::ptrdiff_t> miss;
        mw899::Scratch s;
        for (std::ptrdiff_t c = 0; c < nc; ++c) {
            if (offsets[c + 1] == offsets[c] || c_far[c] || c_hit[c]) continue;
            bytes[c] = sizeof(mw899::HeadMid::value_type) * mw899::HeadMid::PLANES *
                       mw899::head_mid_nodes(rho[c], k_p, km, c_ah[c], c_lt[c], p, ng, s);
            miss.push_back(c);
            keys.push_back(ColumnCacheImpl::key(rho[c], c_ah[c], c_lt[c]));
            key_bytes.push_back(bytes[c]);
        }
        const std::vector<char> left = cc->survivors(keys, key_bytes);
        std::vector<char> keep(nc, 0);
        for (size_t i = 0; i < miss.size(); ++i) keep[miss[i]] = left[i];
        hold.reset(new FreshHold(c_new, std::move(bytes), std::move(keep), cc));
        // The insert loop itself, NOW, every miss in column order as a
        // phantom of its planned bytes (momwire#1389). `insert` reads keys and
        // byte counts alone, so the queue goes through the states it went
        // through when this loop ran after the build, with the same skips,
        // evictions and counters; the survivors' phantoms take their factors
        // after the build (`fill`). What moves is only WHEN an evicted entry
        // is released: before the build instead of after it, so the entries
        // this call evicts and the fresh entries that replace them are never
        // alive together. A hit keeps its own reference (`c_hit`), so an entry
        // this call reads stays alive however early it leaves the cache. Every
        // find of this call has already happened, above.
        for (size_t i = 0; i < miss.size(); ++i) cc->insert(keys[i], nullptr, key_bytes[i]);
    }
    // A call that does not finish (cancelled, or refused below) leaves no
    // phantom behind for a later call to find.
    struct PhantomSweep {
        ColumnCacheImpl *cc;
        bool armed;
        ~PhantomSweep() {
            if (armed && cc) cc->clear_phantoms();
        }
    } sweep{cc, cc != nullptr};

    {
        NI_CANCEL_SETUP(cancel_flag);
        // Polled per column, and per member of a column too big to be one
        // work item; checked between those columns, whose rules are built
        // serially.
        //
        // One Scratch per THREAD, not per column (momwire#1512): every array
        // in it is rewritten in full before it is read (`column_build`), so a
        // column sees nothing of the last one but the capacity, and the
        // per-column allocate-and-zero of a dozen K-sized vectors goes.
        #pragma omp parallel num_threads(nt)
        {
        mw899::Scratch s;
        mw899::Grid g;
        #pragma omp for schedule(dynamic)
        for (std::ptrdiff_t j = 0; j < n_col; ++j) {
            NI_CANCEL_POLL();
            const std::ptrdiff_t c = by_column[j];
            const std::ptrdiff_t lo = offsets[c], hi = offsets[c + 1];
            s.lanes = lanes && mw_sl::kActive;
            const size_t K =
                c_far[c] ? mw1595::build(rho[c], k_p, km, c_theta[c], c_kr[c], s)
                         : mw899::column_build(
                               rho[c], k_p, kpc, km, mw899::s_min_of(Arr{z}, Arr{zp}, lo, hi),
                               lam_mult, p, detour, gxp, gwp, ng, cached,
                               cached ? c_ah[c] : 0.0, cached ? c_lt[c] : 0.0,
                               cached ? c_hit[c].get() : nullptr,
                               cached ? &c_new[c] : nullptr, s);
            if (hold) hold->built(c);
            // The grid route (momwire#1860 L1, `mw899::Grid`): never on a
            // far column, whose steepest-descent rule is cheap already.
            if (grid && !c_far[c] && mw899::grid_index(z, zp, lo, hi, g) &&
                mw899::grid_ready(s, K, g)) {
                const size_t rows = g.uz.size() + g.uzp.size();
                for (size_t r = 0; r < rows; ++r) mw899::grid_fill_row(s, K, g, r);
                mw899::grid_span(s, K, g, lo, lo, hi, z, zp, out);
                continue;
            }
            for (std::ptrdiff_t i = lo; i < hi; ++i) {
                mw_contour::cd o6[6];
                mw899::column_member(s, K, z[i], zp[i], o6);
                for (int q = 0; q < 6; ++q) out[6 * i + q] = o6[q];
            }
        }
        }
        for (std::ptrdiff_t j = 0; j < n_mem; ++j) {
            NI_THROW_IF_ABORTED();
            const std::ptrdiff_t c = by_member[j];
            const std::ptrdiff_t lo = offsets[c], hi = offsets[c + 1];
            mw899::Scratch s;
            s.lanes = lanes && mw_sl::kActive;
            const size_t K =
                c_far[c] ? mw1595::build(rho[c], k_p, km, c_theta[c], c_kr[c], s)
                         : mw899::column_build(
                               rho[c], k_p, kpc, km, mw899::s_min_of(Arr{z}, Arr{zp}, lo, hi),
                               lam_mult, p, detour, gxp, gwp, ng, cached,
                               cached ? c_ah[c] : 0.0, cached ? c_lt[c] : 0.0,
                               cached ? c_hit[c].get() : nullptr,
                               cached ? &c_new[c] : nullptr, s);
            if (hold) hold->built(c);
            // `dynamic`: members of one column do NOT cost the same. The
            // rule is converged for the column's smallest s, so a member
            // with a larger s underflows part of its own tail and skips it
            // (see MW_EXP_ZERO) — the exact saving the numpy route cannot
            // take, and it makes the cheap members the deep ones.
            mw899::Grid g;
            if (grid && !c_far[c] && mw899::grid_index(z, zp, lo, hi, g) &&
                mw899::grid_ready(s, K, g)) {
                // The table's rows are independent: filled on every thread,
                // the same table as on one.
                const std::ptrdiff_t rows =
                    static_cast<std::ptrdiff_t>(g.uz.size() + g.uzp.size());
                #pragma omp parallel for schedule(static) num_threads(nt)
                for (std::ptrdiff_t r = 0; r < rows; ++r)
                    mw899::grid_fill_row(s, K, g, static_cast<size_t>(r));
                // Units of 32 members, as the member route schedules them;
                // the groups inside a unit start at multiples of the group
                // size from lo, so a member's group does not depend on the
                // thread count (and its bits would not either way).
                const std::ptrdiff_t unit = 8 * mw899::MW_GRID_GROUP;
                const std::ptrdiff_t n_units = (hi - lo + unit - 1) / unit;
                #pragma omp parallel for schedule(dynamic) num_threads(nt)
                for (std::ptrdiff_t u = 0; u < n_units; ++u) {
                    NI_CANCEL_POLL();
                    const std::ptrdiff_t a = lo + u * unit;
                    mw899::grid_span(s, K, g, lo, a, std::min(hi, a + unit), z, zp, out);
                }
                continue;
            }
            #pragma omp parallel for schedule(dynamic, 32) num_threads(nt)
            for (std::ptrdiff_t i = lo; i < hi; ++i) {
                NI_CANCEL_POLL();
                mw_contour::cd o6[6];
                mw899::column_member(s, K, z[i], zp[i], o6);
                for (int q = 0; q < 6; ++q) out[6 * i + q] = o6[q];
            }
        }
        NI_THROW_IF_ABORTED();
    }
    if (cc) {
        // The plan sized every entry before it was built; a different size
        // would make the insert loop below a different one from the plan's.
        if (hold->mismatched())
            throw std::logic_error("column cache: an entry's size is not its planned size");
        // The insert loop ran before the build; each survivor's phantom now
        // takes the factors built for it.
        for (std::ptrdiff_t c = 0; c < nc; ++c)
            if (c_new[c] &&
                !cc->fill(ColumnCacheImpl::key(rho[c], c_ah[c], c_lt[c]),
                          std::move(c_new[c]), hold->size(c)))
                throw std::logic_error("column cache: a kept entry has no phantom to fill");
        sweep.armed = false;
        cc->note_call(hold->peak(), hold->resident(), hold->dropped(), cc->clear_phantoms());
    }
}

}  // namespace ni_core

// ---------------------------------------------------------------------------
// Sheets (momwire#1173 Design E).
//
// A PLANE sheet is one source depth z' = -d: the six kernels are analytic in
// (rho, z) over the whole above half-plane z >= 0, their only nearby singular
// point (rho, z) = (0, z'), at least d away. A HEIGHT sheet (`height`) is its
// mirror, one observer height z = h over (rho, z' <= 0), at least h from its
// singular point (0, h). Either way the table is in (rho, s), s = z - z' the
// vertical separation (s >= d), and the singular point is (0, 0).
//
// `_near_interface.PlaneSheet` lays the table on a tensor grid of cells: rho
// edges and s edges from dyadic strips (each strip at least as far from the
// singular point as it is wide, split to a fraction of the wavelength alive
// there), p x p Chebyshev (first-kind) nodes per cell, each node evaluated by
// the column twin above -- a rho node shares its column setup with every s
// node of its dyadic s strip. Cell (a, b)'s block starts at node cell_off[a,
// b] and is laid out [rho node][s node][6 kernels].
//
// The stored values are f * R^pw with R = hypot(rho, s), pw = 1 for U, V, W
// and 2 for the three derivatives, so the table carries the smooth part and
// the 1/R^pw is put back here, exactly. Interpolation is barycentric (second
// form) in each direction: no Vandermonde, no conditioning question.
//
// Each row is independent and reduces over nothing shared, so the answer does
// not depend on the thread count. The multiply-adds are spelled through
// `mw_fma` (the build passes -ffp-contract=off), so they round as written.
// Only scalar hypot is called: no vector libm, so no symbol newer than the
// Linux wheels' glibc floor (test_glibc_floor.py).
// The widest table `near_interface_grid_sheet` takes (momwire#1221). Six
// kernels today; the headroom is for the point-observer keys #1220 stage 2
// adds.
#define MW_SHEET_MAX_KEYS 16

namespace mw_sheet {

// The node test, the divisions and the normalising products are each a loop
// of their own (momwire#1290) so that the divisions vectorise: a division is
// correctly rounded in any lane, so they are the floats the one fused loop
// gave, and the sum still runs a = 0, 1, ... in order. The fused loop
// returned on the FIRST node within 1e-15; so does this one.
static inline void bary(double t, double lo, double hi, const double *x,
                        const double *bw, int p, double *w) {
    const double xx = (2.0 * t - (lo + hi)) / (hi - lo);
    int on = 0;
    for (int a = 0; a < p; ++a) on |= std::fabs(xx - x[a]) < 1e-15;
    if (on) {
        int a = 0;
        while (!(std::fabs(xx - x[a]) < 1e-15)) ++a;
        for (int b = 0; b < p; ++b) w[b] = (a == b) ? 1.0 : 0.0;
        return;
    }
    for (int a = 0; a < p; ++a) w[a] = bw[a] / (xx - x[a]);
    double sum = 0.0;
    for (int a = 0; a < p; ++a) sum += w[a];
    const double inv = 1.0 / sum;
    for (int a = 0; a < p; ++a) w[a] *= inv;
}

// The cell of t among edges e[0] < ... < e[n], or -1 outside [e[0], e[n]]
// by more than a relative 1e-12 (the ends clamp into the table).
static inline std::ptrdiff_t cell_of(double t, const double *e, std::ptrdiff_t n) {
    const double tol = 1e-12 * std::max(1.0, std::fabs(e[n]));
    if (!(t >= e[0] - tol && t <= e[n] + tol)) return -1;
    std::ptrdiff_t j =
        static_cast<std::ptrdiff_t>(std::upper_bound(e, e + n + 1, t) - e) - 1;
    if (j < 0) j = 0;
    if (j > n - 1) j = n - 1;
    return j;
}

// One row's tensor-product sum over its cell's p x p block, into acc[0, nd):
//
//     acc[k] = sum_i wr[i] * (sum_j ws[j] * V[i][j][k])
//
// each sum in index order, every step one fused multiply-add, the inner sum
// started at +0.0 and restarted per i. `cell_sum` spells it for any width;
// `cell_sum_fixed<ND>` is the same arithmetic at a compile-time width of
// ND doubles, held in registers (momwire#1290): with `nd` a runtime value
// GCC keeps `inner` in memory and every j step is a store-to-load round
// trip. It also runs the inner sums of rows i and i + 1 together. They are
// independent chains, so that changes when each fused op issues, not which
// ops run or their order within any one sum, and every acc[k] still takes i
// in order. The two are therefore the same floats entry for entry; the
// width-generic reference stays reachable (`generic=True`) and is gated
// against this one as uint64 (tests/test_sheet_fixed_width_1290.py). Only
// a lanes build (the AVX2 one) has the fixed route: the baseline and arm64 builds
// take the generic loop, which is the same floats anyway. On MSVC (/fp:fast,
// an unfused mw_fma::fma) the two are not the same floats, and the gate there
// is the derived win32 tolerance (momwire#1371).
static inline void cell_sum(const double *blk, const double *wr,
                            const double *ws, int p, int nd, double *acc) {
    for (int k = 0; k < nd; ++k) acc[k] = 0.0;
    for (int i = 0; i < p; ++i) {
        double inner[2 * MW_SHEET_MAX_KEYS] = {0.0};
        const double *Vi = blk + static_cast<std::int64_t>(i) * p * nd;
        for (int j = 0; j < p; ++j) {
            const double w = ws[j];
            const double *Vj = Vi + j * nd;
            for (int k = 0; k < nd; ++k)
                inner[k] = mw_fma::fma(w, Vj[k], inner[k]);
        }
        const double wi = wr[i];
        for (int k = 0; k < nd; ++k)
            acc[k] = mw_fma::fma(wi, inner[k], acc[k]);
    }
}

#if MW_LANES_SIMD && MW_LANES_FUSED
#define MW_SHEET_FIXED 1
// ND doubles in ND / W lane-layer vectors (momwire#1372). `fmadd` is W
// independent multiply-adds, one per lane, each rounding exactly as the
// walk's `mw_fma::fma` does on that lane's operands (fused where the build
// has FMA, a*b + c on the x86-64 baseline's unfused portable backend), so a
// lane is the scalar chain.
// Spelled in vectors because GCC 11, left to vectorise the plain loops at a
// fixed width, spilled the inner sums to the stack and gathered across j,
// which was barely faster than the generic loop. A width the backend's W does
// not divide takes the generic loop, which is the same floats.
template <int ND>
static inline void cell_sum_fixed(const double *blk, const double *wr,
                                  const double *ws, int p, double *acc) {
    using namespace mw_lanes;
    if constexpr (ND % W != 0) {
        cell_sum(blk, wr, ws, p, ND, acc);
    } else {
    constexpr int NV = ND / W;
    const std::int64_t row = static_cast<std::int64_t>(p) * ND;
    vd a[NV];
    for (int v = 0; v < NV; ++v) a[v] = zero();
    int i = 0;
    for (; i + 2 <= p; i += 2) {
        vd x0[NV], x1[NV];
        for (int v = 0; v < NV; ++v) x0[v] = x1[v] = zero();
        const double *V0 = blk + i * row;
        const double *V1 = V0 + row;
        for (int j = 0; j < p; ++j) {
            const vd w = set1(ws[j]);
            for (int v = 0; v < NV; ++v) {
                x0[v] = fmadd(w, loadu(V0 + j * ND + W * v), x0[v]);
                x1[v] = fmadd(w, loadu(V1 + j * ND + W * v), x1[v]);
            }
        }
        const vd w0 = set1(wr[i]), w1 = set1(wr[i + 1]);
        for (int v = 0; v < NV; ++v) a[v] = fmadd(w0, x0[v], a[v]);
        for (int v = 0; v < NV; ++v) a[v] = fmadd(w1, x1[v], a[v]);
    }
    for (; i < p; ++i) {
        vd x0[NV];
        for (int v = 0; v < NV; ++v) x0[v] = zero();
        const double *V0 = blk + i * row;
        for (int j = 0; j < p; ++j) {
            const vd w = set1(ws[j]);
            for (int v = 0; v < NV; ++v)
                x0[v] = fmadd(w, loadu(V0 + j * ND + W * v), x0[v]);
        }
        const vd w0 = set1(wr[i]);
        for (int v = 0; v < NV; ++v) a[v] = fmadd(w0, x0[v], a[v]);
    }
    for (int v = 0; v < NV; ++v) storeu(acc + W * v, a[v]);
    }
}
#else
#define MW_SHEET_FIXED 0
#endif

}  // namespace mw_sheet


namespace ni_core {

void grid_sheet(const double *sub, std::ptrdiff_t m, const std::ptrdiff_t *idx, std::ptrdiff_t n,
                double fixed, bool height, const double *rho_edges, std::ptrdiff_t nr,
                const double *s_edges, std::ptrdiff_t ns, const std::int64_t *cell_off,
                const double *x, const double *bw, int p, const std::complex<double> *vals,
                std::complex<double> *out, int n_threads, const std::int64_t *rpow, int nk,
                bool generic) {
    (void)m;
    const bool fixed_ok = !generic;
    (void)fixed_ok;  // read only where the fixed route is built
    const int nd = 2 * nk;  // interleaved doubles per node
    const std::int64_t *rp = rpow;
    for (int k = 0; k < nk; ++k)
        if (rp[k] < 0 || rp[k] > 4)
            throw std::invalid_argument("rpow entries must be in 0..4");
    if (height ? !(fixed > 0.0) : !(fixed < 0.0))
        throw std::invalid_argument(height ? "a height sheet needs h > 0"
                                           : "a plane sheet needs zp < 0");
    if (nr < 1 || ns < 1) throw std::invalid_argument("edges must be 1-D with at least 2 entries");
    if (p < 1 || p > 32) throw std::invalid_argument("bad Chebyshev nodes (1..32)");
    const double *re = rho_edges, *se = s_edges;
    for (std::ptrdiff_t j = 0; j < nr; ++j)
        if (!(re[j + 1] > re[j])) throw std::invalid_argument("rho edges must rise");
    for (std::ptrdiff_t j = 0; j < ns; ++j)
        if (!(se[j + 1] > se[j])) throw std::invalid_argument("s edges must rise");
    const std::int64_t *co = cell_off;
    const std::int64_t per = static_cast<std::int64_t>(p) * p;
    const std::ptrdiff_t *ix = idx;
    const double *xp = x, *bwp = bw;
    // (nodes, nk) complex as interleaved doubles: node q's kernel k at
    // nd q + 2 k (re) and + 1 (im).
    const double *V = reinterpret_cast<const double *>(vals);
    const double *sb = sub;
    double *ob = reinterpret_cast<double *>(out);

    int nt = 1;
#ifdef _OPENMP
    nt = omp_get_max_threads();
    if (n_threads > 0) nt = std::min(nt, n_threads);
    nt = std::max(nt, 1);
#endif
    // A row the table cannot answer (off the sheet, on the wrong side, beyond
    // its cells) is flagged in the loop -- a throw cannot cross the omp
    // boundary -- and refused after.
    int bad = 0;
    {
        #pragma omp parallel for schedule(static) num_threads(nt) reduction(|:bad)
        for (std::ptrdiff_t r = 0; r < n; ++r) {
            double wr[32], ws[32];
            const std::ptrdiff_t row = ix[r];
            const double rho = sb[row * 3], z = sb[row * 3 + 1];
            const double zq = sb[row * 3 + 2];
            double *o = ob + row * nd;
            const bool on =
                height ? (z == fixed && zq <= 0.0) : (zq == fixed && z >= 0.0);
            const double s = z - zq;
            const std::ptrdiff_t a = on && rho >= 0.0 ? mw_sheet::cell_of(rho, re, nr) : -1;
            const std::ptrdiff_t b = a >= 0 ? mw_sheet::cell_of(s, se, ns) : -1;
            if (b < 0) {
                bad = 1;
                for (int k = 0; k < nd; ++k) o[k] = 0.0;
                continue;
            }
            mw_sheet::bary(rho, re[a], re[a + 1], xp, bwp, p, wr);
            mw_sheet::bary(s, se[b], se[b + 1], xp, bwp, p, ws);
            const double *blk = V + co[a * ns + b] * nd;
            double acc[2 * MW_SHEET_MAX_KEYS];
            // The two widths the families have today (`_SHEET_FAMILIES`:
            // six kernels, four point kernels) at a fixed width; any other
            // width, and the reference, through the generic loop.
#if MW_SHEET_FIXED
            if (fixed_ok && nk == 6)
                mw_sheet::cell_sum_fixed<12>(blk, wr, ws, p, acc);
            else if (fixed_ok && nk == 4)
                mw_sheet::cell_sum_fixed<8>(blk, wr, ws, p, acc);
            else
#endif
                mw_sheet::cell_sum(blk, wr, ws, p, nd, acc);
            // 1/R^pw per column, as a product of 1/R's: pw = 2 is i1 * i1,
            // the spelling the fixed six-column loop used.
            const double i1 = 1.0 / std::hypot(rho, s);
            for (int k = 0; k < nk; ++k) {
                double f = 1.0;
                if (rp[k] > 0) {
                    f = i1;
                    for (std::int64_t e = 1; e < rp[k]; ++e) f *= i1;
                }
                o[2 * k] = acc[2 * k] * f;
                o[2 * k + 1] = acc[2 * k + 1] * f;
            }
        }
    }
    if (bad)
        throw std::invalid_argument(
            "a row lies off the sheet (need z' == the plane's and z >= 0, or on "
            "a height sheet z == its h and z' <= 0; rho >= 0 and (rho, z - z') "
            "inside the table)");
}

}  // namespace ni_core

namespace ni_core {
bool grid_sheet_fixed() { return bool(MW_SHEET_FIXED); }
}  // namespace ni_core

namespace ni_core {

// The cone line sheets' interpolator (momwire#1595 option A): one surface
// z' = zf + beta * u tabulated along u at a fixed set of heights `zs`, each
// u cell `p` Chebyshev nodes, each node a column of every height. Row r is
// (u[r], height zs[zi[r]]); its value is the barycentric sum over its u
// cell's nodes, in node order, one fused multiply-add a step from +0.0
// (`cell_sum`'s inner loop), then 1/R^pw with R = hypot(u, z + d), the
// spelling the table was stored times. vals is [node][height][key].
void cone_line(const double *u, const std::int64_t *zi, std::ptrdiff_t n, const double *zs,
               std::ptrdiff_t n_z, double d, const double *u_edges, std::ptrdiff_t nu,
               const std::int64_t *cell_off, const double *x, const double *bw, int p,
               const std::complex<double> *vals, std::complex<double> *out, int n_threads,
               const std::int64_t *rpow, int nk) {
    if (nk < 1 || nk > MW_SHEET_MAX_KEYS) throw std::invalid_argument("bad key count");
    if (nu < 1) throw std::invalid_argument("edges must be 1-D with at least 2 entries");
    if (p < 1 || p > 32) throw std::invalid_argument("bad Chebyshev nodes (1..32)");
    if (!(d > 0.0)) throw std::invalid_argument("a cone sheet needs d > 0");
    for (std::ptrdiff_t j = 0; j < nu; ++j)
        if (!(u_edges[j + 1] > u_edges[j])) throw std::invalid_argument("u edges must rise");
    const int nd = 2 * nk;
    const double *V = reinterpret_cast<const double *>(vals);
    double *ob = reinterpret_cast<double *>(out);
    int nt = 1;
#ifdef _OPENMP
    nt = omp_get_max_threads();
    if (n_threads > 0) nt = std::min(nt, n_threads);
    nt = std::max(nt, 1);
#else
    (void)n_threads;
#endif
    int bad = 0;
    #pragma omp parallel for schedule(static) num_threads(nt) reduction(|:bad)
    for (std::ptrdiff_t r = 0; r < n; ++r) {
        double w[32];
        double *o = ob + r * nd;
        const std::int64_t j = zi[r];
        const std::ptrdiff_t c = (j >= 0 && j < n_z) ? mw_sheet::cell_of(u[r], u_edges, nu) : -1;
        if (c < 0) {
            bad = 1;
            for (int k = 0; k < nd; ++k) o[k] = 0.0;
            continue;
        }
        mw_sheet::bary(u[r], u_edges[c], u_edges[c + 1], x, bw, p, w);
        double acc[2 * MW_SHEET_MAX_KEYS];
        for (int k = 0; k < nd; ++k) acc[k] = 0.0;
        for (int a = 0; a < p; ++a) {
            const double *Va = V + ((cell_off[c] + a) * n_z + j) * nd;
            const double wa = w[a];
            for (int k = 0; k < nd; ++k) acc[k] = mw_fma::fma(wa, Va[k], acc[k]);
        }
        const double i1 = 1.0 / std::hypot(u[r], zs[j] + d);
        for (int k = 0; k < nk; ++k) {
            double f = 1.0;
            if (rpow[k] > 0) {
                f = i1;
                for (std::int64_t e = 1; e < rpow[k]; ++e) f *= i1;
            }
            o[2 * k] = acc[2 * k] * f;
            o[2 * k + 1] = acc[2 * k + 1] * f;
        }
    }
    if (bad)
        throw std::invalid_argument(
            "a row lies off the cone sheet (its height is not one of the table's, or u is "
            "outside its cells)");
}

}  // namespace ni_core

namespace ni_core {

int64_t hankel_conj_mismatches(const std::complex<double> *wp, std::ptrdiff_t n) {
    int64_t bad = 0;
    for (std::ptrdiff_t i = 0; i < n; ++i) {
        const std::complex<double> a = std::conj(xsf::cyl_hankel_1(0.0, wp[i]));
        const std::complex<double> b = xsf::cyl_hankel_2(0.0, std::conj(wp[i]));
        if (std::memcmp(&a, &b, sizeof a) != 0) ++bad;
    }
    return bad;
}

void six_batch(double k_p, std::complex<double> k_m, const double *rb, const double *zb,
               const double *pb, std::ptrdiff_t n, double rtol, double lam_mult, int depth,
               double detour, const double *gxp, const double *gwp, int ng,
               std::complex<double> *out) {
    // The Python walk's domain raises, verbatim and BEFORE the parallel
    // region (a throw cannot cross an omp boundary).
    for (std::ptrdiff_t i = 0; i < n; ++i) {
        if (!(zb[i] >= 0.0 && pb[i] <= 0.0))
            throw std::invalid_argument("need z >= 0 >= zp");
        if (rb[i] < 0.0 || (zb[i] - pb[i]) + rb[i] <= 0.0)
            throw std::invalid_argument("need R > 0");
    }
    const mw_contour::cd km(k_m);
    bool ray_failed = false;
    // `dynamic`: a corner point costs many more adaptive levels than a
    // mid-range pair, and a fill's unique triples arrive sorted by
    // geometry -- static scheduling would hand one thread the hard band.
    #pragma omp parallel for schedule(dynamic)
    for (std::ptrdiff_t i = 0; i < n; ++i) {
        mw_contour::cd o[6];
        if (!mw680::six_point_one(k_p, km, rb[i], zb[i], pb[i], rtol, lam_mult, depth, detour,
                                  gxp, gwp, ng, o)) {
            #pragma omp atomic write
            ray_failed = true;
            continue;
        }
        for (int c = 0; c < 6; ++c) out[6 * i + c] = o[c];
    }
    if (ray_failed)
        throw std::runtime_error("rotated tail did not go quiet inside the panel budget");
}

}  // namespace ni_core
