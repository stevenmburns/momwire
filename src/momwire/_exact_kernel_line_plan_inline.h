// The line key plan (momwire#2291): which key each cross-radius pair of one
// coaxial line carries, the order the keys are first met in and the pair each
// key is evaluated from. Shared by bs2's `CoaxialCrossRowsCore`
// (`_exact_kernel_coaxial_cross_inline.h`) and razor2p's `PointCrossRowsCore`
// (`_exact_kernel_cross_inline.h`), each of which keys its pairs its own way
// and owns its values.
//
// Both rows classes key a window's pairs, look each key up in a persistent
// cache, number the window's new keys first met first, evaluate each new key
// from its first pair, and remember the new keys up to a cap. The keys, their
// first-met order and their first pairs depend on the geometry alone (the
// sources, the observers, the quanta), never on k; only the values do. A plan
// holds them once per geometry, so a frequency's windows read each pair's key
// number from a read-only table on every thread instead of rebuilding the
// window's key order serially.
//
// THE CONTRACT that makes the plan's route the per-window route's bits. Keys
// are numbered row-major, first met first: the order the windows meet them in
// when they run r0 = 0, r1, ... over every row with every earlier key still
// cached, which is how both solvers call `rows`. Under those two conditions a
// window's new keys are exactly the plan's keys [first[r0], first[r1]), each
// first met in the window at its first pair overall, so its value is
// evaluated from the same geometry, and key g's cache index is g. Anything
// else (a window out of order, rows other than the plan's) goes back to the
// per-window route for good, over the cache the plan route filled (key g at
// index g).
//
// THE CAP. Past the rows class's max_cached the per-window route stops
// caching, and a later window evaluates a key met before but never kept from
// its first pair IN THAT WINDOW, which the plan's `rep` does not hold. A plan
// keeps at most `limit` keys, the caller's bound, and a build that would pass
// it stops and is declined (every window then takes the per-window route).
// bs2 passes its cap, so its plans never meet the cap; razor2p's cap is far
// under a line's keys, so it passes a size bound instead and replays the cap
// window by window (`_exact_kernel_cross_inline.h`).
//
// Plans are std::vectors, not NpVec: they outlive every call, into
// interpreter shutdown, and their bound is the cache's (LINE_PLAN_CACHE_BYTES).
//
// Included INSIDE each TU's namespace, so each TU keeps its own caches
// (`line_plan_cache` is a per-TU static, one per plan type). It includes
// nothing itself: the TU has <algorithm>, <cstring>, <limits>, <list>,
// <memory>, <mutex> and <vector>.

// The geometry's bytes, as the cache compares them: every array's length
// first, so two partitions of one byte string never compare equal.
static inline void plan_id_count(std::vector<unsigned char> &id, int64_t n) {
    const unsigned char *b = reinterpret_cast<const unsigned char *>(&n);
    id.insert(id.end(), b, b + sizeof(n));
}

template <class T>
static inline void plan_id_bytes(std::vector<unsigned char> &id, const T *p, int64_t n) {
    plan_id_count(id, n);
    if (n > 0) {
        const unsigned char *b = reinterpret_cast<const unsigned char *>(p);
        id.insert(id.end(), b, b + static_cast<size_t>(n) * sizeof(T));
    }
}

// `Ops::hash(key)` and `Ops::eq(key, key)` are the key type's.
template <class K, class Ops>
struct LinePlan {
    std::vector<unsigned char> id;  // the geometry: the cache compares it whole
    int64_t limit = -1;
    bool declined = false;
    std::vector<K> keys;         // first met first
    std::vector<int32_t> rep;    // 2 per key: its first pair (row, column)
    std::vector<int64_t> first;  // rows + 1: keys first met in rows < r
    std::vector<int32_t> table;  // open addressing over key numbers, -1 empty
    uint64_t mask = 0;

    int64_t find(const K &kk) const {
        uint64_t i = Ops::hash(kk) & mask;
        for (;;) {
            const int32_t g = table[i];
            if (g < 0) return -1;
            if (Ops::eq(keys[static_cast<size_t>(g)], kk)) return g;
            i = (i + 1) & mask;
        }
    }

    size_t nbytes() const {
        return sizeof(LinePlan) + id.capacity() + keys.capacity() * sizeof(K) +
               rep.capacity() * sizeof(int32_t) + first.capacity() * sizeof(int64_t) +
               table.capacity() * sizeof(int32_t);
    }

    void insert_slot(int32_t g) {
        uint64_t i = Ops::hash(keys[static_cast<size_t>(g)]) & mask;
        while (table[i] >= 0) i = (i + 1) & mask;
        table[i] = g;
    }

    void grow() {
        const size_t cap = table.empty() ? 1024 : 2 * table.size();
        table.assign(cap, -1);
        mask = cap - 1;
        for (size_t g = 0; g < keys.size(); ++g) insert_slot(static_cast<int32_t>(g));
    }

    // Row-major over rows x cols, in row blocks: the blocks' keys on every
    // thread, their numbering on this one, in order. `key_of(i, j, kk)` sets
    // the pair's key and returns true, or returns false for a pair that
    // carries none (a same-radius pair).
    template <class KeyOf>
    void build(int64_t rows, int64_t cols, int nt, const KeyOf &key_of) {
        first.assign(static_cast<size_t>(rows + 1), 0);
        grow();
        const int64_t block = std::max<int64_t>(1, (int64_t(1) << 18) / std::max<int64_t>(1, cols));
        std::vector<K> buf;
        std::vector<unsigned char> has;
        for (int64_t b0 = 0; b0 < rows; b0 += block) {
            const int64_t b1 = std::min(rows, b0 + block);
            buf.resize(static_cast<size_t>((b1 - b0) * cols));
            has.resize(static_cast<size_t>((b1 - b0) * cols));
#pragma omp parallel for schedule(static) num_threads(nt)
            for (int64_t i = b0; i < b1; ++i)
                for (int64_t j = 0; j < cols; ++j) {
                    const size_t at = static_cast<size_t>((i - b0) * cols + j);
                    has[at] = key_of(i, j, buf[at]) ? 1 : 0;
                }
            for (int64_t i = b0; i < b1; ++i) {
                for (int64_t j = 0; j < cols; ++j) {
                    const size_t at = static_cast<size_t>((i - b0) * cols + j);
                    if (!has[at] || find(buf[at]) >= 0) continue;
                    if ((limit >= 0 && static_cast<int64_t>(keys.size()) >= limit) ||
                        keys.size() >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
                        declined = true;
                        return;
                    }
                    keys.push_back(buf[at]);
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
        std::vector<K>().swap(keys);
        std::vector<int32_t>().swap(rep);
        std::vector<int64_t>().swap(first);
        std::vector<int32_t>().swap(table);
    }
};

// Bytes of plans the process keeps between frequencies, past the newest one
// (kept whatever its size): a sweep's every line at once, the frequencies
// taking the lines in turn, so a cache short of them all misses every time.
static const int64_t LINE_PLAN_CACHE_BYTES = int64_t(64) << 20;

struct LinePlanCounters {
    int64_t built = 0, found = 0, declined = 0, plan_windows = 0, legacy_windows = 0;
};

template <class P>
struct LinePlanCache {
    std::mutex mu;
    std::list<std::shared_ptr<const P>> plans;  // newest first
    int64_t cap_bytes = LINE_PLAN_CACHE_BYTES;
    bool on = true;
    LinePlanCounters counters;
};

template <class P>
static LinePlanCache<P> &line_plan_cache() {
    static LinePlanCache<P> c;
    return c;
}

// TEST HOOKS: the counters (`reset` zeroes them after reading), and the
// switch (off: every window takes the per-window route; returns the previous
// setting). Off also empties the cache.
template <class P>
static LinePlanCounters line_plan_counters(bool reset) {
    LinePlanCache<P> &c = line_plan_cache<P>();
    std::lock_guard<std::mutex> lock(c.mu);
    const LinePlanCounters r = c.counters;
    if (reset) c.counters = LinePlanCounters();
    return r;
}

template <class P>
static bool set_line_plan(bool on) {
    LinePlanCache<P> &c = line_plan_cache<P>();
    std::lock_guard<std::mutex> lock(c.mu);
    const bool was = c.on;
    c.on = on;
    if (!on) c.plans.clear();
    return was;
}

template <class P>
static void count_line_window(bool plan) {
    LinePlanCache<P> &c = line_plan_cache<P>();
    std::lock_guard<std::mutex> lock(c.mu);
    (plan ? c.counters.plan_windows : c.counters.legacy_windows)++;
}

// The plan of the geometry `id`, from the cache or built by
// `build(plan)` (which fills keys, rep and first, or sets `declined`); null
// with the switch off or the plan declined.
template <class P, class Build>
static std::shared_ptr<const P> line_plan_for(std::vector<unsigned char> &&id, int64_t limit,
                                              const Build &build) {
    LinePlanCache<P> &c = line_plan_cache<P>();
    {
        std::lock_guard<std::mutex> lock(c.mu);
        if (!c.on) return nullptr;
        for (auto it = c.plans.begin(); it != c.plans.end(); ++it) {
            const P &p = **it;
            if (p.id != id) continue;
            // a decline holds for any limit up to its own; a plan for any
            // limit it stays within
            if (p.declined && !(limit >= 0 && (p.limit < 0 || limit <= p.limit))) continue;
            if (!p.declined && limit >= 0 && static_cast<int64_t>(p.keys.size()) > limit) continue;
            std::shared_ptr<const P> hit = *it;
            c.plans.erase(it);
            c.plans.push_front(hit);
            c.counters.found++;
            return hit->declined ? nullptr : hit;
        }
    }
    auto p = std::make_shared<P>();
    p->id = std::move(id);
    p->limit = limit;
    build(*p);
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
    return p->declined ? nullptr : std::shared_ptr<const P>(p);
}
