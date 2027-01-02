// The exact ring kernel ACROSS a radius step (momwire#1438): the two-radius
// kernel K2(z; a1, a2), its point moments and their rows over one coaxial
// line (`_exact_kernel.PointCrossRows`), in C++ so that the solvers and the
// standalone razor2p path (momwire#1479) evaluate them with one text.
//
// The numpy route stays the reference the tests hold this to; this is a
// second implementation of the same formulas, not a bit-for-bit replay of
// numpy's array arithmetic (that route chose its series length per CALL,
// from the largest rho in the batch, so its bits depended on the batch).
// Here every value depends on its own pair alone.
//
// Included INSIDE the point TU's namespace, after `_exact_kernel_ring_inline.h`
// (agm_KE, near_terms, far_polys, Rules, the constants),
// `_exact_kernel_table_inline.h` (Key, KeyTable, NpVec) and the point
// moments' qround / resolve_threads; MW_EK_RELEASE_GIL is the scope's GIL
// release (empty where there is no GIL). The TU has <algorithm>, <cstring>,
// <limits>, <list>, <memory>, <mutex>, <stdexcept> and <vector>, and
// `_omp_first_error.h` at file scope (a kernel's throw leaves each
// evaluation region as a caller's exception).

#include "_exact_kernel_ring2_inline.h"
#include "_exact_kernel_line_plan_inline.h"

// `_point_piece2`: the integral over zeta of (v0 + sgn zeta)^q K2(zeta).
// K2 is analytic on the real axis with branch points at +-i|a1 - a2|, so a
// piece takes one rule on [d, |delta|] and geometric chunks beyond
// (`_integrate_two_radius`); no log split.
struct CPiece {
    double v0, sgn, a1, a2, k, dl;
    int nq;
    const Rules *R;

    inline void add(double z, const cd &f, cd *out) const {
        const double v = v0 + sgn * z;
        double p = 1.0;
        for (int q = 0; q < nq; ++q) {
            out[q] += f * p;
            p *= v;
        }
    }

    void smooth(double lo, double hi, cd *out) const {
        for (size_t i = 0; i < R->xg.size(); ++i) {
            const double z = lo + (hi - lo) * R->xg[i];
            add(z, ((hi - lo) * R->wg[i]) * ring_kernel2(z, a1, a2, k), out);
        }
    }

    void graded(double lo, double e, cd *out) const {
        if (!(lo > 0.0)) throw std::logic_error("exact kernel: graded chunks from zero");
        double c0 = lo;
        while (c0 < e) {
            double c1 = std::min(c0 * GRADE, e);
            if (e - c1 < 1e-3 * (c1 - c0)) c1 = e;
            smooth(c0, c1, out);
            c0 = c1;
        }
    }

    void integrate(double d, double ell, cd *out) const {
        if (ell <= 0.0) return;
        if (d >= ell) return smooth(d, d + ell, out);
        if (d >= dl) return graded(d, d + ell, out);
        const double e = std::min(dl, d + ell);
        smooth(d, e, out);
        if (d + ell > e) graded(e, d + ell, out);
    }
};

// `point_moments2` (near) and `point_moments2_far` (the source at least its
// own length from the observer: one Gauss-Legendre rule over it), N_q,
// q < nq, into out[0..nq).
static void point_moments2(double c, double h, double a1, double a2, double k, int nq,
                           const Rules &R, cd *out) {
    for (int q = 0; q < nq; ++q) out[q] = cd(0.0, 0.0);
    const double zlo = c, zhi = c + h;
    const double dmin =
        (zlo <= 0.0 && zhi >= 0.0) ? 0.0 : std::min(std::fabs(zlo), std::fabs(zhi));
    if (dmin >= h) {
        for (size_t i = 0; i < R.xg.size(); ++i) {
            const double v = h * R.xg[i];
            const cd wv = (h * R.wg[i]) * ring_kernel2(c + v, a1, a2, k);
            double p = 1.0;
            for (int q = 0; q < nq; ++q) {
                out[q] += wv * p;
                p *= v;
            }
        }
        return;
    }
    const double vs = -c;
    CPiece P;
    P.v0 = vs;
    P.a1 = a1;
    P.a2 = a2;
    P.k = k;
    P.dl = std::fabs(a1 - a2);
    P.nq = nq;
    P.R = &R;
    if (0.0 < vs && vs < h) {
        P.sgn = -1.0;
        P.integrate(0.0, vs, out);
        P.sgn = 1.0;
        P.integrate(0.0, h - vs, out);
    } else if (vs <= 0.0) {
        P.sgn = 1.0;
        P.integrate(-vs, h, out);
    } else {
        P.sgn = -1.0;
        P.integrate(vs - h, h, out);
    }
}

// ---------------------------------------------------------------------------
// The observers' key plan (momwire#2291): `LinePlan`
// (`_exact_kernel_line_plan_inline.h`) over the observer rows razor2p's
// windows take, in order, and the line's sources. Its contract is the shared
// one; what differs here is the cap.
//
// razor2p's cap (4 n + 1024 keys) is far under a stepped line's key count
// (a 411-segment element of `stepped_yagi.nec` meets 77,649), so a plan
// declined at the cap, as bs2's is, would serve no real line. This plan is
// bounded by its own size instead (`point_cross_plan_keys`), and a window
// replays the cap: the keys [0, cap) are the cache's, at index g; a key met
// in an earlier window past the cap was never kept, so the per-window route
// evaluates it again from its first pair IN THIS WINDOW, row-major, and so
// does the plan's (`rows_plan`). Every other key of the window is new, first
// met there at its first pair overall, as in the shared contract. Only lines
// taking more than one window (about 700 segments at razor2p's chunk) meet
// such keys at all.
// ---------------------------------------------------------------------------
struct PointKeyOps {
    static uint64_t hash(const Key &k) { return key_hash(k); }
    static bool eq(const Key &x, const Key &y) { return key_eq(x, y); }
};
typedef LinePlan<Key, PointKeyOps> PointCrossPlan;

// The most keys one plan holds: LINE_PLAN_CACHE_BYTES at 64 bytes a key (its
// 32, its first pair's 8, two table slots' 8, the table's doubling slack), so
// a plan stays within the cache's budget; past it the plan is declined.
static const int64_t POINT_CROSS_PLAN_KEYS = LINE_PLAN_CACHE_BYTES / 64;

static int64_t &point_cross_plan_keys() {
    static int64_t keys = POINT_CROSS_PLAN_KEYS;
    return keys;
}

// TEST HOOKS: the counters and the switch (`line_plan_counters`,
// `set_line_plan`), and the key bound (negative: the default); each setter
// returns the previous setting.
static LinePlanCounters point_cross_plan_counters(bool reset) {
    return line_plan_counters<PointCrossPlan>(reset);
}
static bool set_point_cross_plan(bool on) { return set_line_plan<PointCrossPlan>(on); }
static int64_t set_point_cross_plan_keys(int64_t keys) {
    const int64_t was = point_cross_plan_keys();
    point_cross_plan_keys() = keys < 0 ? POINT_CROSS_PLAN_KEYS : keys;
    return was;
}

// ---------------------------------------------------------------------------
// PointCrossRows: the two-radius point moments of one coaxial LINE at
// observer points, zero on every pair whose observer and source carry the
// same radius label (the one-radius groups own those). Keyed on the
// quantised (c, h, a_obs, a_src), new keys first met first, each evaluated
// from its first pair's geometry, remembered across calls up to the cap.
// Checks are the caller's.
// ---------------------------------------------------------------------------
class PointCrossRowsCore {
  public:
    PointCrossRowsCore(const double *x0, const double *sgn, const double *h, const double *a,
                       const int64_t *lab, int64_t n, double k, int nq, int64_t max_cached,
                       double q, double qa, Rules rules, int n_threads)
        : k_(k), nq_(nq), max_cached_(max_cached), q_(q), qa_(qa), R_(rules),
          n_threads_(n_threads), evaluated_(0) {
        x0_.assign(x0, x0 + n);
        sgn_.assign(sgn, sgn + n);
        h_.assign(h, h + n);
        a_.assign(a, a + n);
        lab_.assign(lab, lab + n);
    }

    int64_t n() const { return static_cast<int64_t>(x0_.size()); }
    int nq() const { return nq_; }
    int64_t evaluated() const { return evaluated_; }
    int64_t cached() const { return n_cached_; }

    // The observer rows the windows will take, in order: X, A, L [0, m).
    // Before the first window only (later it changes nothing). The plan of
    // these observers and this line is found or built; a window whose
    // observers are the plan's next rows then takes the plan's route.
    void observe(const double *X, const double *A, const int64_t *L, int64_t m) {
        const int64_t n = this->n();
        if (plan_ || evaluated_ != 0 || n_cached_ != 0 || next_row_ != 0) return;
        const int64_t i32 = std::numeric_limits<int32_t>::max();
        if (n <= 0 || m <= 0 || n > i32 || m > i32) return;
        std::vector<unsigned char> id;
        plan_id_bytes(id, x0_.data(), n);
        plan_id_bytes(id, sgn_.data(), n);
        plan_id_bytes(id, h_.data(), n);
        plan_id_bytes(id, a_.data(), n);
        plan_id_bytes(id, lab_.data(), n);
        plan_id_bytes(id, X, m);
        plan_id_bytes(id, A, m);
        plan_id_bytes(id, L, m);
        plan_id_bytes(id, &q_, 1);
        plan_id_bytes(id, &qa_, 1);
        const int nt = resolve_threads(n_threads_);
        plan_ = line_plan_for<PointCrossPlan>(
            std::move(id), point_cross_plan_keys(), [&](PointCrossPlan &P) {
                P.build(m, n, nt, [&](int64_t o, int64_t j, Key &kk) {
                    if (L[o] == lab_[j]) return false;
                    kk = key(X[o], A[o], j);
                    return true;
                });
            });
        if (!plan_) return;
        obs_x_.assign(X, X + m);
        obs_a_.assign(A, A + m);
        obs_lab_.assign(L, L + m);
    }

    // The moments at observers X[0..m) of radii A[0..m) and labels L[0..m)
    // into O, (nq, m, n) C order, every entry written.
    void rows(const double *X, const double *A, const int64_t *L, int64_t m, cd *O) {
        if (plan_ && plans_next(X, A, L, m)) {
            count_line_window<PointCrossPlan>(true);
            rows_plan(next_row_, next_row_ + m, O);
            next_row_ += m;
            return;
        }
        if (plan_) {
            // the per-window route from here on, over the same cache: key g
            // was cached at index g
            for (int64_t g = 0; g < n_cached_; ++g)
                cache_.insert(plan_->keys[static_cast<size_t>(g)], g);
            plan_.reset();
        }
        count_line_window<PointCrossPlan>(false);
        rows_window(X, A, L, m, O);
    }

  private:
    double k_;
    int nq_;
    int64_t max_cached_;
    double q_, qa_;
    Rules R_;
    int n_threads_;
    int64_t evaluated_;
    std::vector<double> x0_, sgn_, h_, a_;
    std::vector<int64_t> lab_;
    KeyTable cache_;  // the per-window route's
    NpVec<cd> vals_;
    int64_t n_cached_ = 0;
    std::shared_ptr<const PointCrossPlan> plan_;
    std::vector<double> obs_x_, obs_a_;  // the plan's observers
    std::vector<int64_t> obs_lab_;
    int64_t next_row_ = 0;

    Key key(double x, double a_obs, int64_t j) const {
        Key kk;
        kk.c = qround(sgn_[j] * (x0_[j] - x) / q_);
        kk.hi = qround(h_[j] / q_);
        kk.hj = qround(a_obs / qa_);
        kk.s = qround(a_[j] / qa_);
        return kk;
    }

    // keys [0, cached_upto(S)) are cached once the keys [0, S) have been met
    int64_t cached_upto(int64_t S) const { return max_cached_ < 0 ? S : std::min(S, max_cached_); }

    // Whether this window is the plan's next rows, with the cache the plan's
    // route leaves behind them.
    bool plans_next(const double *X, const double *A, const int64_t *L, int64_t m) const {
        const int64_t r0 = next_row_;
        if (m < 0 || r0 + m > static_cast<int64_t>(obs_x_.size())) return false;
        if (n_cached_ != cached_upto(plan_->first[static_cast<size_t>(r0)])) return false;
        const size_t b = static_cast<size_t>(m) * sizeof(double);
        return m == 0 || (std::memcmp(X, &obs_x_[static_cast<size_t>(r0)], b) == 0 &&
                          std::memcmp(A, &obs_a_[static_cast<size_t>(r0)], b) == 0 &&
                          std::memcmp(L, &obs_lab_[static_cast<size_t>(r0)],
                                      static_cast<size_t>(m) * sizeof(int64_t)) == 0);
    }

    // The plan's route over observer rows [r0, r1). Every pair's key number
    // on every thread; the window's evaluations as the per-window route's
    // (the new keys [S0, S1) from their first pairs; past the cap, each
    // re-met key [lo, S0) from its first pair here, found by one row-major
    // pass over the numbers); the new keys kept up to the cap at index g;
    // every pair's value, row by row on every thread (each entry of O has
    // one writer).
    void rows_plan(int64_t r0, int64_t r1, cd *O) {
        const PointCrossPlan &P = *plan_;
        const int64_t n = this->n();
        const int nq = nq_;
        const int64_t m = r1 - r0;
        const int64_t npairs = m * n;
        const int nt = resolve_threads(n_threads_);
        const int64_t SAME = std::numeric_limits<int64_t>::min();
        const int64_t S0 = P.first[static_cast<size_t>(r0)], S1 = P.first[static_cast<size_t>(r1)];
        const int64_t lo = cached_upto(S0);
        NpVec<int64_t> slot;
        slot.resize(static_cast<size_t>(npairs));
        int64_t missing = 0;
        {
            MW_EK_RELEASE_GIL
#pragma omp parallel for schedule(static) num_threads(nt) reduction(+ : missing)
            for (int64_t o = 0; o < m; ++o) {
                const size_t i = static_cast<size_t>(r0 + o);
                for (int64_t j = 0; j < n; ++j) {
                    int64_t &s = slot[static_cast<size_t>(o * n + j)];
                    if (obs_lab_[i] == lab_[j]) {
                        s = SAME;
                        continue;
                    }
                    s = P.find(key(obs_x_[i], obs_a_[i], j));
                    if (s < 0 || s >= S1) {
                        missing++;
                        s = SAME;
                    }
                }
            }
        }
        if (missing) throw std::logic_error("PointCrossRows: a pair's key is not in its line's plan");
        NpVec<int64_t> stale_at;  // per key [lo, S0): its place in `stale`, or -1
        NpVec<int64_t> stale;     // each re-met key's first pair here, o * n + j
        if (S0 > lo) {
            stale_at.assign(static_cast<size_t>(S0 - lo), -1);
            for (int64_t t = 0; t < npairs; ++t) {
                const int64_t g = slot[static_cast<size_t>(t)];
                if (g == SAME || g < lo || g >= S0) continue;
                int64_t &s = stale_at[static_cast<size_t>(g - lo)];
                if (s < 0) {
                    s = static_cast<int64_t>(stale.size());
                    stale.push_back(t);
                }
            }
        }
        const int64_t U = S1 - S0, US = static_cast<int64_t>(stale.size());
        NpVec<cd> wvals;
        wvals.resize(static_cast<size_t>((U + US) * nq));
        ::mw::OmpFirstError err;
        {
            MW_EK_RELEASE_GIL
#pragma omp parallel for schedule(dynamic, 16) num_threads(nt)
            for (int64_t u = 0; u < U + US; ++u)
                err.run(u, [&] {
                    int64_t o, j;
                    if (u < U) {
                        o = P.rep[static_cast<size_t>(2 * (S0 + u))];
                        j = P.rep[static_cast<size_t>(2 * (S0 + u) + 1)];
                    } else {
                        const int64_t t = stale[static_cast<size_t>(u - U)];
                        o = r0 + t / n;
                        j = t % n;
                    }
                    point_moments2(sgn_[j] * (x0_[j] - obs_x_[o]), h_[j], obs_a_[o], a_[j], k_, nq, R_,
                                   &wvals[static_cast<size_t>(u * nq)]);
                });
        }
        err.rethrow();
        evaluated_ += U + US;
        // a re-met key means the cache was already full: only new keys join
        for (int64_t u = 0; u < U; ++u) {
            if (max_cached_ >= 0 && n_cached_ >= max_cached_) break;
            for (int t = 0; t < nq; ++t) vals_.push_back(wvals[static_cast<size_t>(u * nq + t)]);
            n_cached_++;
        }
        const cd zero(0.0, 0.0);
        MW_EK_RELEASE_GIL
#pragma omp parallel for schedule(static) num_threads(nt)
        for (int64_t o = 0; o < m; ++o)
            for (int64_t j = 0; j < n; ++j) {
                const int64_t at = o * n + j;
                const int64_t g = slot[static_cast<size_t>(at)];
                if (g == SAME) {
                    for (int qq = 0; qq < nq; ++qq) O[qq * npairs + at] = zero;
                    continue;
                }
                const cd *V = g >= S0  ? &wvals[static_cast<size_t>((g - S0) * nq)]
                              : g < lo ? &vals_[static_cast<size_t>(g * nq)]
                                       : &wvals[static_cast<size_t>(
                                             (U + stale_at[static_cast<size_t>(g - lo)]) * nq)];
                for (int qq = 0; qq < nq; ++qq) O[qq * npairs + at] = V[qq];
            }
    }

    // The per-window route.
    void rows_window(const double *X, const double *A, const int64_t *L, int64_t m, cd *O) {
        const int64_t n = this->n();
        const int nq = nq_;
        const int64_t npairs = m * n;
        for (int64_t i = 0; i < nq * npairs; ++i) O[i] = cd(0.0, 0.0);
        if (m == 0 || n == 0) return;
        const int nt = resolve_threads(n_threads_);
        const int64_t SAME = std::numeric_limits<int64_t>::min();

        // 1. keys, looked up in the persistent cache (read only)
        NpVec<int64_t> slot;
        slot.resize(static_cast<size_t>(npairs));
        {
            MW_EK_RELEASE_GIL
#pragma omp parallel for schedule(static) num_threads(nt)
            for (int64_t o = 0; o < m; ++o)
                for (int64_t j = 0; j < n; ++j)
                    slot[o * n + j] = L[o] == lab_[j] ? SAME : cache_.find(key(X[o], A[o], j));
        }
        // 2. the call's new keys, first met first
        KeyTable wmap;
        NpVec<Key> wkeys;
        NpVec<double> wgeo;  // c, h, a_obs, a_src per new key
        for (int64_t o = 0; o < m; ++o)
            for (int64_t j = 0; j < n; ++j) {
                int64_t &s = slot[o * n + j];
                if (s >= 0 || s == SAME) continue;
                const Key kk = key(X[o], A[o], j);
                int64_t u = wmap.find(kk);
                if (u < 0) {
                    u = static_cast<int64_t>(wkeys.size());
                    wmap.insert(kk, u);
                    wkeys.push_back(kk);
                    wgeo.push_back(sgn_[j] * (x0_[j] - X[o]));
                    wgeo.push_back(h_[j]);
                    wgeo.push_back(A[o]);
                    wgeo.push_back(a_[j]);
                }
                s = -(u + 1);
            }
        // 3. evaluate them, each from its own geometry alone
        const int64_t U = static_cast<int64_t>(wkeys.size());
        NpVec<cd> wvals;
        wvals.resize(static_cast<size_t>(U * nq));
        ::mw::OmpFirstError err;
        {
            MW_EK_RELEASE_GIL
#pragma omp parallel for schedule(dynamic, 16) num_threads(nt)
            for (int64_t u = 0; u < U; ++u)
                err.run(u, [&] {
                    point_moments2(wgeo[4 * u], wgeo[4 * u + 1], wgeo[4 * u + 2], wgeo[4 * u + 3], k_,
                                   nq, R_, &wvals[static_cast<size_t>(u * nq)]);
                });
        }
        err.rethrow();
        evaluated_ += U;
        // 4. remember them, up to the cap
        for (int64_t u = 0; u < U; ++u) {
            if (max_cached_ >= 0 && static_cast<int64_t>(cache_.size()) >= max_cached_) break;
            cache_.insert(wkeys[u], static_cast<int64_t>(cache_.size()));
            for (int t = 0; t < nq; ++t) vals_.push_back(wvals[u * nq + t]);
        }
        n_cached_ = static_cast<int64_t>(cache_.size());
        MW_EK_RELEASE_GIL
        // 5. every cross pair's moments from its key's value
#pragma omp parallel for schedule(static) num_threads(nt)
        for (int64_t o = 0; o < m; ++o)
            for (int64_t j = 0; j < n; ++j) {
                const int64_t s = slot[o * n + j];
                if (s == SAME) continue;
                const cd *V = s >= 0 ? &vals_[static_cast<size_t>(s * nq)]
                                     : &wvals[static_cast<size_t>((-s - 1) * nq)];
                for (int qq = 0; qq < nq; ++qq) O[qq * npairs + o * n + j] = V[qq];
            }
    }
};
