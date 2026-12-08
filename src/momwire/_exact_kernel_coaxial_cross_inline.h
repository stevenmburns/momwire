// The exact ring kernel's Galerkin pair moments ACROSS a radius step
// (momwire#1438 for the numpy route, momwire#1615 here) and the observer-row
// windows over one coaxial line (`_exact_kernel.CoaxialCrossRows`): bs2's
// cross job, shared by the extension's binding TU (`_accel_exact_kernel.cpp`)
// and the Python-free core TU (`_exact_kernel_coaxial_core.cpp`, the
// standalone bs2 route), so the two compute the same bits.
//
// The numpy `CoaxialCrossRows` stays the reference the tests hold this to;
// this is a second implementation of the same formulas (`pair_moments2`,
// `pair_moments2_far`, the two-radius piece rule `_integrate_two_radius`),
// not a bit-for-bit replay of numpy's array arithmetic, the way
// `PointCrossRowsCore` is razor2p's. Every value depends on its own pair
// alone, never on the window, the batch or the thread count.
//
// Included INSIDE each TU's namespace, after `_exact_kernel_ring_inline.h`,
// `_exact_kernel_ring2_inline.h` (ring_kernel2) and
// `_exact_kernel_coaxial_inline.h` (weight, branch_at, sort4, Rules, NpVec,
// qround, resolve_threads); MW_EK_RELEASE_GIL is the scope's GIL release.
// It includes nothing itself: the TU has <algorithm>, <cstring>, <limits>,
// <list>, <map>, <memory>, <mutex>, <stdexcept> and <vector>.

// One pair's geometry: the observer segment i of radius a1, the source j of
// radius a2 (a1 != a2).
struct Geo2 {
    double hi, hj, si, sj;
    int nd;
    double a1, a2, k;
    const Rules *R;
};

// `_Piece2`: the integral over zeta of W(y_star + sgn*zeta) K2(zeta) on one
// piece. K2 is analytic on the real axis (branch points at +-i|a1 - a2|), so
// a piece takes one rule on [d, |delta|] and geometric chunks beyond, no log
// split (`_integrate_two_radius`).
struct Piece2 {
    const Geo2 *g;
    double y_star, sgn, dl;
    int branch;

    void smooth(double lo, double hi_, cd *out) const {
        zero(out);
        const Rules &R = *g->R;
        const int nd = g->nd;
        double W[NM];
        for (size_t i = 0; i < R.xg.size(); ++i) {
            const double z = lo + (hi_ - lo) * R.xg[i];
            const double w = (hi_ - lo) * R.wg[i];
            const cd f = w * ring_kernel2(z, g->a1, g->a2, g->k);
            weight(y_star + sgn * z, g->hi, g->hj, g->si, g->sj, nd, branch, W);
            for (int p = 0; p < nd; ++p)
                for (int q = 0; q < nd; ++q) out[p * MAXND + q] += f * W[p * MAXND + q];
        }
    }

    void graded(double lo, double e, cd *out) const {
        zero(out);
        if (!(lo > 0.0)) throw std::logic_error("exact kernel: graded chunks from zero");
        cd part[NM];
        double c0 = lo;
        while (c0 < e) {
            double c1 = std::min(c0 * GRADE, e);
            if (e - c1 < 1e-3 * (c1 - c0)) c1 = e;
            smooth(c0, c1, part);
            for (int t = 0; t < NM; ++t) out[t] += part[t];
            c0 = c1;
        }
    }

    void integrate(double d, double ell, cd *out) const {
        zero(out);
        if (ell <= 0.0) return;
        if (d >= ell) return smooth(d, d + ell, out);
        if (d >= dl) return graded(d, d + ell, out);
        const double e = std::min(dl, d + ell);
        smooth(d, e, out);
        if (d + ell > e) {
            cd part[NM];
            graded(e, d + ell, part);
            for (int t = 0; t < NM; ++t) out[t] += part[t];
        }
    }
};

// `pair_moments2`: any separation.
static void pair_moments2_near(const Geo2 &g, double c, cd *out) {
    zero(out);
    const double y_star = -c;
    double cor[4] = {0.0, g.sj * g.hj, -g.si * g.hi, g.sj * g.hj - g.si * g.hi};
    sort4(cor);
    cd part[NM];
    for (int s = 0; s < 3; ++s) {
        const double y0 = cor[s], y1 = cor[s + 1];
        if (y1 - y0 <= 0.0) continue;
        double subs[2][2] = {{y0, y1}, {0.0, 0.0}};
        int ns = 1;
        if (y0 < y_star && y_star < y1) {
            subs[0][1] = y_star;
            subs[1][0] = y_star;
            subs[1][1] = y1;
            ns = 2;
        }
        for (int t = 0; t < ns; ++t) {
            const double ya = subs[t][0], yb = subs[t][1];
            Piece2 P;
            P.g = &g;
            P.y_star = y_star;
            P.dl = std::fabs(g.a1 - g.a2);
            P.branch = branch_at(0.5 * (ya + yb), g.hi, g.hj, g.si, g.sj);
            double d;
            if (y_star <= ya) {
                P.sgn = 1.0;
                d = ya - y_star;
            } else {
                P.sgn = -1.0;
                d = y_star - yb;
            }
            P.integrate(std::max(d, 0.0), yb - ya, part);
            for (int u = 0; u < NM; ++u) out[u] += part[u];
        }
    }
}

// `pair_moments2_far`: one GL rule per piece, no grading.
static void pair_moments2_far(const Geo2 &g, double c, cd *out) {
    zero(out);
    const Rules &R = *g.R;
    const int nd = g.nd;
    double cor[4] = {0.0, g.sj * g.hj, -g.si * g.hi, g.sj * g.hj - g.si * g.hi};
    sort4(cor);
    double W[NM];
    for (int s = 0; s < 3; ++s) {
        const double lo = cor[s], ln = cor[s + 1] - cor[s];
        if (ln <= 0.0) continue;
        for (size_t i = 0; i < R.xg.size(); ++i) {
            const double y = lo + ln * R.xg[i];
            const cd f = (ln * R.wg[i]) * ring_kernel2(c + y, g.a1, g.a2, g.k);
            weight(y, g.hi, g.hj, g.si, g.sj, nd, -1, W);
            for (int p = 0; p < nd; ++p)
                for (int q = 0; q < nd; ++q) out[p * MAXND + q] += f * W[p * MAXND + q];
        }
    }
}

// `CoaxialCrossRows.rows`' split: far when the pair is at least its own
// length from z = 0 (`_min_abs_z(...) >= max(hi, hj)`).
static inline bool is_far2(const Geo2 &g, double c) {
    const double y[4] = {0.0, g.sj * g.hj, -g.si * g.hi, g.sj * g.hj - g.si * g.hi};
    double ylo = y[0], yhi = y[0];
    for (int i = 1; i < 4; ++i) {
        ylo = std::min(ylo, y[i]);
        yhi = std::max(yhi, y[i]);
    }
    const double zlo = c + ylo, zhi = c + yhi;
    const double dmin =
        (zlo <= 0.0 && zhi >= 0.0) ? 0.0 : std::min(std::fabs(zlo), std::fabs(zhi));
    return dmin >= std::max(g.hi, g.hj);
}

static void pair_moments2(const Geo2 &g, double c, cd *out) {
    if (is_far2(g, c))
        pair_moments2_far(g, c, out);
    else
        pair_moments2_near(g, c, out);
}

// ---------------------------------------------------------------------------
// CoaxialCrossRows: the two-radius moments of one coaxial LINE, by observer
// row windows, zero on every pair whose two segments carry the same radius
// label (the one-radius groups own those). Keyed on the quantised
// (h_i, h_j, c, sigma_i, sigma_j, a_i, a_j) as the numpy class keys them; new
// keys first met first, each evaluated from its first pair's geometry,
// remembered across windows up to the cap. Checks are the caller's.
// ---------------------------------------------------------------------------
struct CrossKey {
    int64_t v[6];  // h_i, h_j, c, (sigma_i > 0) | (sigma_j > 0) << 1, a_i, a_j
    bool operator<(const CrossKey &o) const {
        for (int t = 0; t < 6; ++t)
            if (v[t] != o.v[t]) return v[t] < o.v[t];
        return false;
    }
    bool operator==(const CrossKey &o) const {
        for (int t = 0; t < 6; ++t)
            if (v[t] != o.v[t]) return false;
        return true;
    }
};

static inline CrossKey cross_key(double hi, double hj, double c, double si, double sj, double ai,
                                 double aj, double q, double qa) {
    CrossKey kk;
    kk.v[0] = qround(hi / q);
    kk.v[1] = qround(hj / q);
    kk.v[2] = qround(c / q);
    kk.v[3] = (si > 0 ? 1 : 0) | (sj > 0 ? 2 : 0);
    kk.v[4] = qround(ai / qa);
    kk.v[5] = qround(aj / qa);
    return kk;
}

static inline uint64_t cross_key_hash(const CrossKey &kk) {
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (int t = 0; t < 6; ++t) {
        uint64_t x = static_cast<uint64_t>(kk.v[t]) + h;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        h = x ^ (x >> 31);
    }
    return h;
}

// One pair's moments from its representative geometry G = (hi, hj, c, si,
// sj, a1, a2): the only arithmetic a value sees, whichever route found it.
static inline void cross_value(const double *G, int nd, double k, const Rules *R, cd *V) {
    Geo2 g;
    g.hi = G[0];
    g.hj = G[1];
    g.si = G[3];
    g.sj = G[4];
    g.a1 = G[5];
    g.a2 = G[6];
    g.nd = nd;
    g.k = k;
    g.R = R;
    cd M[NM];
    pair_moments2(g, G[2], M);
    for (int p = 0; p < nd; ++p)
        for (int qq = 0; qq < nd; ++qq) V[p * nd + qq] = M[p * MAXND + qq];
}

// ---------------------------------------------------------------------------
// The line's key plan (momwire#2291). Which key each cross pair carries, the
// order keys are first met in, and the geometry each key is evaluated from
// depend on (x0, sgn, h, a, lab, q, qa) alone, never on k; only the values
// do. A plan holds them once per line, so a frequency's windows find each
// pair's key by a read-only table lookup, on every thread, instead of
// rebuilding the window's key order serially.
//
// Keys are numbered row-major, first met first: the order the windows meet
// them in when the windows run r0 = 0, r1, ... over the whole line with every
// earlier key still cached, which is how `rows` has always been called. Under
// those two conditions a window's new keys are exactly the plan's keys
// [first[r0], first[r1]), each first met in the window at its first pair
// overall, so its value is evaluated from the same geometry and the cache
// index of key g is g. Anything else (a window out of order, the cap reached)
// goes back to the per-window route for good.
//
// A plan keeps at most `limit` keys (the core's max_cached): past it the cap
// would be reached, so the build stops and the plan is declined. A key costs
// its 48 bytes, its representative pair's 8 and two table slots, 64 bytes
// against the 144 its value takes at nd = 3; a 411-segment line of a stepped
// Yagi element (`stepped_yagi.nec`) meets 77,644 keys, about 5 MB. Plans are
// std::vectors, not NpVec: they outlive every call, into interpreter
// shutdown, and their bound is the cache's (CROSS_PLAN_CACHE_BYTES).
// ---------------------------------------------------------------------------
struct CrossPlan {
    // the geometry the plan is of: the cache compares these whole
    std::vector<double> x0, sgn, h, a;
    std::vector<int64_t> lab;
    double q = 0.0, qa = 0.0;
    int64_t limit = -1;
    bool declined = false;
    std::vector<CrossKey> keys;   // first met first
    std::vector<int32_t> rep;     // 2 per key: its first pair (i, j)
    std::vector<int64_t> first;   // n + 1: keys first met in rows < r
    std::vector<int32_t> table;   // open addressing over key numbers, -1 empty
    uint64_t mask = 0;

    int64_t n() const { return static_cast<int64_t>(x0.size()); }

    int64_t find(const CrossKey &kk) const {
        uint64_t i = cross_key_hash(kk) & mask;
        for (;;) {
            const int32_t g = table[i];
            if (g < 0) return -1;
            if (keys[static_cast<size_t>(g)] == kk) return g;
            i = (i + 1) & mask;
        }
    }

    size_t nbytes() const {
        return sizeof(CrossPlan) + 4 * x0.size() * sizeof(double) + lab.size() * sizeof(int64_t) +
               keys.capacity() * sizeof(CrossKey) + rep.capacity() * sizeof(int32_t) +
               first.capacity() * sizeof(int64_t) + table.capacity() * sizeof(int32_t);
    }

    bool same_geometry(const double *x0_, const double *sgn_, const double *h_, const double *a_,
                       const int64_t *lab_, int64_t n_, double q_, double qa_) const {
        const size_t b = static_cast<size_t>(n_) * sizeof(double);
        return n_ == n() && std::memcmp(&q_, &q, sizeof(double)) == 0 &&
               std::memcmp(&qa_, &qa, sizeof(double)) == 0 &&
               (n_ == 0 ||
                (std::memcmp(x0_, x0.data(), b) == 0 && std::memcmp(sgn_, sgn.data(), b) == 0 &&
                 std::memcmp(h_, h.data(), b) == 0 && std::memcmp(a_, a.data(), b) == 0 &&
                 std::memcmp(lab_, lab.data(), static_cast<size_t>(n_) * sizeof(int64_t)) == 0));
    }

    void insert_slot(int32_t g) {
        uint64_t i = cross_key_hash(keys[static_cast<size_t>(g)]) & mask;
        while (table[i] >= 0) i = (i + 1) & mask;
        table[i] = g;
    }

    void grow() {
        const size_t cap = table.empty() ? 1024 : 2 * table.size();
        table.assign(cap, -1);
        mask = cap - 1;
        for (size_t g = 0; g < keys.size(); ++g) insert_slot(static_cast<int32_t>(g));
    }

    // Row-major over the whole line, in row blocks: the blocks' keys on every
    // thread, their numbering on this one, in order.
    void build(int nt) {
        const int64_t N = n();
        first.assign(static_cast<size_t>(N + 1), 0);
        grow();
        const int64_t block = std::max<int64_t>(1, (int64_t(1) << 18) / std::max<int64_t>(1, N));
        std::vector<CrossKey> buf;
        for (int64_t b0 = 0; b0 < N; b0 += block) {
            const int64_t b1 = std::min(N, b0 + block);
            buf.resize(static_cast<size_t>((b1 - b0) * N));
#pragma omp parallel for schedule(static) num_threads(nt)
            for (int64_t i = b0; i < b1; ++i)
                for (int64_t j = 0; j < N; ++j) {
                    CrossKey &kk = buf[static_cast<size_t>((i - b0) * N + j)];
                    if (lab[i] == lab[j])
                        kk.v[3] = -1;  // a same-radius pair: no key
                    else
                        kk = cross_key(h[i], h[j], x0[j] - x0[i], sgn[i], sgn[j], a[i], a[j], q, qa);
                }
            for (int64_t i = b0; i < b1; ++i) {
                for (int64_t j = 0; j < N; ++j) {
                    const CrossKey &kk = buf[static_cast<size_t>((i - b0) * N + j)];
                    if (kk.v[3] < 0 || find(kk) >= 0) continue;
                    if ((limit >= 0 && static_cast<int64_t>(keys.size()) >= limit) ||
                        keys.size() >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
                        declined = true;
                        return;
                    }
                    keys.push_back(kk);
                    rep.push_back(static_cast<int32_t>(i));
                    rep.push_back(static_cast<int32_t>(j));
                    if (2 * keys.size() > table.size())
                        grow();
                    else
                        insert_slot(static_cast<int32_t>(keys.size() - 1));
                }
                first[static_cast<size_t>(i + 1)] = static_cast<int64_t>(keys.size());
            }
        }
    }

    // a declined plan keeps only what the cache compares
    void drop() {
        std::vector<CrossKey>().swap(keys);
        std::vector<int32_t>().swap(rep);
        std::vector<int64_t>().swap(first);
        std::vector<int32_t>().swap(table);
    }
};

// Bytes of plans the process keeps between frequencies, past the newest one
// (kept whatever its size): a sweep's every line at once, the frequencies
// taking the lines in turn, so a cache short of them all misses every time.
static const int64_t CROSS_PLAN_CACHE_BYTES = int64_t(64) << 20;

struct CrossPlanCounters {
    int64_t built = 0, found = 0, declined = 0, plan_windows = 0, legacy_windows = 0;
};

struct CrossPlanCache {
    std::mutex mu;
    std::list<std::shared_ptr<const CrossPlan>> plans;  // newest first
    int64_t cap_bytes = CROSS_PLAN_CACHE_BYTES;
    bool on = true;
    CrossPlanCounters counters;
};

static CrossPlanCache &cross_plan_cache() {
    static CrossPlanCache c;
    return c;
}

// TEST HOOKS: the counters (`reset` zeroes them after reading), and the
// switch (off: every window takes the per-window route; returns the previous
// setting). Off also empties the cache.
static CrossPlanCounters cross_plan_counters(bool reset) {
    CrossPlanCache &c = cross_plan_cache();
    std::lock_guard<std::mutex> lock(c.mu);
    const CrossPlanCounters r = c.counters;
    if (reset) c.counters = CrossPlanCounters();
    return r;
}

static bool set_cross_plan(bool on) {
    CrossPlanCache &c = cross_plan_cache();
    std::lock_guard<std::mutex> lock(c.mu);
    const bool was = c.on;
    c.on = on;
    if (!on) c.plans.clear();
    return was;
}

static void count_cross_window(bool plan) {
    CrossPlanCache &c = cross_plan_cache();
    std::lock_guard<std::mutex> lock(c.mu);
    (plan ? c.counters.plan_windows : c.counters.legacy_windows)++;
}

// The plan of this geometry, from the cache or built; null with the switch
// off or the plan declined.
static std::shared_ptr<const CrossPlan> cross_plan_for(const double *x0, const double *sgn,
                                                       const double *h, const double *a,
                                                       const int64_t *lab, int64_t n, double q,
                                                       double qa, int64_t limit, int nt) {
    CrossPlanCache &c = cross_plan_cache();
    {
        std::lock_guard<std::mutex> lock(c.mu);
        if (!c.on) return nullptr;
        for (auto it = c.plans.begin(); it != c.plans.end(); ++it) {
            const CrossPlan &p = **it;
            if (!p.same_geometry(x0, sgn, h, a, lab, n, q, qa)) continue;
            // a decline holds for any limit up to its own; a plan for any
            if (p.declined && !(limit >= 0 && (p.limit < 0 || limit <= p.limit))) continue;
            if (!p.declined && limit >= 0 && static_cast<int64_t>(p.keys.size()) > limit) continue;
            std::shared_ptr<const CrossPlan> hit = *it;
            c.plans.erase(it);
            c.plans.push_front(hit);
            c.counters.found++;
            return hit->declined ? nullptr : hit;
        }
    }
    auto p = std::make_shared<CrossPlan>();
    p->x0.assign(x0, x0 + n);
    p->sgn.assign(sgn, sgn + n);
    p->h.assign(h, h + n);
    p->a.assign(a, a + n);
    p->lab.assign(lab, lab + n);
    p->q = q;
    p->qa = qa;
    p->limit = limit;
    p->build(nt);
    if (p->declined) p->drop();
    std::lock_guard<std::mutex> lock(c.mu);
    c.counters.built++;
    if (p->declined) c.counters.declined++;
    c.plans.push_front(p);
    int64_t bytes = 0;
    for (auto it = c.plans.begin(); it != c.plans.end();) {
        bytes += static_cast<int64_t>((*it)->nbytes());
        if (it != c.plans.begin() && bytes > c.cap_bytes)
            it = c.plans.erase(it);
        else
            ++it;
    }
    return p->declined ? nullptr : std::shared_ptr<const CrossPlan>(p);
}

class CoaxialCrossRowsCore {
  public:
    CoaxialCrossRowsCore(const double *x0, const double *sgn, const double *h, const double *a,
                         const int64_t *lab, int64_t n, double k, int nd, int64_t max_cached,
                         double q, double qa, Rules rules, int n_threads)
        : k_(k), nd_(nd), max_cached_(max_cached), q_(q), qa_(qa), R_(rules),
          n_threads_(n_threads), evaluated_(0) {
        if (nd < 1 || nd > MAXND)
            throw std::runtime_error("CoaxialCrossRowsAccel: nd must be in [1, 6]");
        if (!(q > 0.0) || !(qa > 0.0))
            throw std::runtime_error("CoaxialCrossRowsAccel: q and qa must be positive");
        x0_.assign(x0, x0 + n);
        sgn_.assign(sgn, sgn + n);
        h_.assign(h, h + n);
        a_.assign(a, a + n);
        lab_.assign(lab, lab + n);
        if (n > 0 && n <= std::numeric_limits<int32_t>::max())
            plan_ = cross_plan_for(x0, sgn, h, a, lab, n, q, qa, max_cached,
                                   resolve_threads(n_threads));
    }

    int64_t n() const { return static_cast<int64_t>(x0_.size()); }
    int64_t evaluated() const { return evaluated_; }
    int64_t cached() const { return n_cached_; }

    // Observer rows [r0, r1) into O, (nd, nd, r1 - r0, n) C order, every
    // entry written (zero on the same-radius pairs).
    void rows(int64_t r0, int64_t r1, cd *O) {
        const int64_t n = this->n();
        if (r0 < 0 || r1 > n || r1 < r0)
            throw std::runtime_error("CoaxialCrossRowsAccel.rows: bad row window");
        if (plan_ && r0 == next_row_ && n_cached_ == plan_->first[static_cast<size_t>(r0)]) {
            count_cross_window(true);
            rows_plan(r0, r1, O);
            next_row_ = r1;
            return;
        }
        if (plan_) {
            // the per-window route from here on, over the same cache: key g
            // was cached at index g
            for (int64_t g = 0; g < n_cached_; ++g) cache_.emplace(plan_->keys[static_cast<size_t>(g)], g);
            plan_.reset();
        }
        count_cross_window(false);
        rows_window(r0, r1, O);
    }

  private:
    double k_;
    int nd_;
    int64_t max_cached_;
    double q_, qa_;
    Rules R_;
    int n_threads_;
    int64_t evaluated_;
    std::vector<double> x0_, sgn_, h_, a_;
    std::vector<int64_t> lab_;
    std::map<CrossKey, int64_t> cache_;  // the per-window route's
    NpVec<cd> vals_;
    int64_t n_cached_ = 0;
    std::shared_ptr<const CrossPlan> plan_;
    int64_t next_row_ = 0;

    CrossKey key(int64_t i, int64_t j, double c) const {
        return cross_key(h_[i], h_[j], c, sgn_[i], sgn_[j], a_[i], a_[j], q_, qa_);
    }

    // The plan's route: the window's new keys are the plan's
    // [first[r0], first[r1]) (see CrossPlan), evaluated and cached as the
    // per-window route would; every pair's value is then read by its key's
    // number, row by row on every thread (each row of O has one writer).
    void rows_plan(int64_t r0, int64_t r1, cd *O) {
        const CrossPlan &P = *plan_;
        const int64_t n = this->n();
        const int nd = nd_;
        const int nd2 = nd * nd;
        const int64_t m = r1 - r0;
        const int64_t plane = m * n;
        const int nt = resolve_threads(n_threads_);
        const int64_t S0 = P.first[static_cast<size_t>(r0)], S1 = P.first[static_cast<size_t>(r1)];
        const int64_t U = S1 - S0;
        NpVec<cd> wvals;
        wvals.resize(static_cast<size_t>(U * nd2));
        {
            MW_EK_RELEASE_GIL
#pragma omp parallel for schedule(dynamic, 16) num_threads(nt)
            for (int64_t u = 0; u < U; ++u) {
                const int64_t i = P.rep[static_cast<size_t>(2 * (S0 + u))];
                const int64_t j = P.rep[static_cast<size_t>(2 * (S0 + u) + 1)];
                const double G[7] = {h_[i], h_[j], x0_[j] - x0_[i], sgn_[i], sgn_[j], a_[i], a_[j]};
                cross_value(G, nd, k_, &R_, &wvals[static_cast<size_t>(u * nd2)]);
            }
        }
        evaluated_ += U;
        // the plan holds at most max_cached keys, so every new key is kept
        for (int64_t t = 0; t < U * nd2; ++t) vals_.push_back(wvals[static_cast<size_t>(t)]);
        n_cached_ += U;
        if (m == 0 || n == 0) return;
        const cd *V = vals_.data();
        const cd zero(0.0, 0.0);
        int64_t missing = 0;
        {
            MW_EK_RELEASE_GIL
#pragma omp parallel for schedule(static) num_threads(nt) reduction(+ : missing)
            for (int64_t ii = 0; ii < m; ++ii) {
                const int64_t i = r0 + ii;
                for (int64_t j = 0; j < n; ++j) {
                    const int64_t at = ii * n + j;
                    if (lab_[i] == lab_[j]) {
                        for (int pq = 0; pq < nd2; ++pq) O[pq * plane + at] = zero;
                        continue;
                    }
                    const int64_t g = P.find(key(i, j, x0_[j] - x0_[i]));
                    if (g < 0 || g >= S1) {
                        missing++;
                        continue;
                    }
                    const cd *Vg = V + g * nd2;
                    for (int pq = 0; pq < nd2; ++pq) O[pq * plane + at] = Vg[pq];
                }
            }
        }
        if (missing) throw std::logic_error("CoaxialCrossRows: a pair's key is not in its line's plan");
    }

    // The per-window route: 1. keys, looked up in the persistent cache; 2. the
    // window's new keys, row-major, first met first (serial: the map is not
    // shared); 3. evaluated; 4. cached up to the cap; 5. every pair's value.
    void rows_window(int64_t r0, int64_t r1, cd *O) {
        const int64_t n = this->n();
        const int nd = nd_;
        const int64_t m = r1 - r0;
        const int64_t plane = m * n;
        for (int64_t t = 0; t < nd * nd * plane; ++t) O[t] = cd(0.0, 0.0);
        if (m == 0 || n == 0) return;
        const int nt = resolve_threads(n_threads_);
        const int64_t SAME = std::numeric_limits<int64_t>::min();
        const int nd2 = nd * nd;
        NpVec<int64_t> slot;
        slot.resize(static_cast<size_t>(plane));
        std::map<CrossKey, int64_t> wmap;
        std::vector<double> wgeo;  // hi, hj, c, si, sj, ai, aj per new key
        std::vector<CrossKey> wkeys;
        for (int64_t ii = 0; ii < m; ++ii) {
            const int64_t i = r0 + ii;
            for (int64_t j = 0; j < n; ++j) {
                int64_t &s = slot[ii * n + j];
                if (lab_[i] == lab_[j]) {
                    s = SAME;
                    continue;
                }
                const double c = x0_[j] - x0_[i];
                const CrossKey kk = key(i, j, c);
                auto hit = cache_.find(kk);
                if (hit != cache_.end()) {
                    s = hit->second;
                    continue;
                }
                auto w = wmap.find(kk);
                int64_t u;
                if (w == wmap.end()) {
                    u = static_cast<int64_t>(wkeys.size());
                    wmap.emplace(kk, u);
                    wkeys.push_back(kk);
                    for (double v : {h_[i], h_[j], c, sgn_[i], sgn_[j], a_[i], a_[j]}) wgeo.push_back(v);
                } else {
                    u = w->second;
                }
                s = -(u + 1);
            }
        }
        const int64_t U = static_cast<int64_t>(wkeys.size());
        NpVec<cd> wvals;
        wvals.resize(static_cast<size_t>(U * nd2));
        {
            MW_EK_RELEASE_GIL
#pragma omp parallel for schedule(dynamic, 16) num_threads(nt)
            for (int64_t u = 0; u < U; ++u)
                cross_value(&wgeo[static_cast<size_t>(7 * u)], nd, k_, &R_, &wvals[static_cast<size_t>(u * nd2)]);
        }
        evaluated_ += U;
        for (int64_t u = 0; u < U; ++u) {
            if (max_cached_ >= 0 && static_cast<int64_t>(cache_.size()) >= max_cached_) break;
            cache_.emplace(wkeys[u], static_cast<int64_t>(cache_.size()));
            for (int t = 0; t < nd2; ++t) vals_.push_back(wvals[u * nd2 + t]);
        }
        n_cached_ = static_cast<int64_t>(cache_.size());
        for (int64_t ii = 0; ii < m; ++ii)
            for (int64_t j = 0; j < n; ++j) {
                const int64_t s = slot[ii * n + j];
                if (s == SAME) continue;
                const cd *V = s >= 0 ? &vals_[static_cast<size_t>(s * nd2)]
                                     : &wvals[static_cast<size_t>((-s - 1) * nd2)];
                const int64_t at = ii * n + j;
                for (int pq = 0; pq < nd2; ++pq) O[pq * plane + at] = V[pq];
            }
    }
};
