#include "_accel_common.h"
#include "_int_groups_core.h"  // MW_PREFETCH

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

// momwire#2237: the cross family's keyed triples (`_crossing_fill.
// _TripleKeys`, the opt-in `cross_triple_reuse`) in one pass.
//
// The Python spelling of a keyed call asks, of its distinct exact triples:
// each one's scale (the largest magnitude), its key (the triple rounded on
// that scale's quantum, `_key_round`), a lookup of the key in the fill's
// class map, the misses' first-appearance grouping and insertion, the packed
// representatives unpacked, the merged count, and then a second dedup of the
// representatives for the memo. At 32 invented sloped radials that is 0.67 s
// of an 8.3 s fill, over 4 M rows in ~4,600 calls. This is the same answer
// in one loop: `assign` returns every row's representative and the
// first-appearance groups of the representatives, which `_unique_tri` of
// them would have returned.
//
// It is the Python route's answer to the bit (`tests/test_cross_triple_
// reuse_2237.py` holds the two equal), which fixes three things:
//
//   * the key is `_key_round`'s numpy spelling, not the common reuse core's
//     `quantum` / `qword`: frexp of the scale, ldexp(1, bits - (e - 1)),
//     y = x * inv, copysign(floor(|y| + 0.5), y) / inv, then + 0.0. Every
//     step is one IEEE operation with the GCC/clang builds' -ffp-contract=off,
//     and the scaling by a power of two is exact;
//   * a representative found in the map is returned as the Python map
//     stores it and reads it back: packed into complex as (rho + 1j*z, z')
//     and unpacked (`_pack_reps` / `_unpack_reps`), which is not the
//     identity on signed zeros (a z of -0.0 reads back +0.0) or on an
//     infinite z (0 * inf). `unpacked` spells numpy's complex arithmetic
//     out. A representative made in THIS call is returned raw, as Python's
//     miss path does;
//   * equality is numpy's `!=`: keys and groups fold -0.0 onto 0.0 and a
//     NaN is never equal, so a key holding a NaN is a class of its own that
//     is never entered in the table, and a representative holding a NaN is a
//     group of its own.
//
// Its own TU, which is the repo's rule for float arithmetic whose order is
// the numpy route's; MSVC's /fp:fast is switched off here as in
// `_accel_cmul.cpp`.
#if defined(_MSC_VER)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#endif

namespace triple_keys {

// Asked points hashed, and their slots prefetched, ahead of a walk.
static constexpr int kBlock = 32;

static inline uint64_t bits_of(double x) {
    uint64_t b;
    std::memcpy(&b, &x, 8);
    return b;
}

// A float64's equality key: its bits, -0.0 folded onto +0.0.
static inline uint64_t float_key(uint64_t b) { return (b << 1) == 0 ? 0 : b; }

static inline bool is_nan(uint64_t b) {
    return (b & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL &&
           (b & 0x000fffffffffffffULL) != 0;
}

static inline uint64_t mix(uint64_t h) {
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

static inline uint64_t hash3(const uint64_t *k) {
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (int c = 0; c < 3; ++c) h = mix(h ^ k[c]);
    return h;
}

// `np.max(np.abs(row))`: NaN if any element is NaN.
static inline double scale_of(const double *r) {
    double s = std::fabs(r[0]);
    for (int c = 1; c < 3; ++c) {
        const double a = std::fabs(r[c]);
        if (std::isnan(a) || std::isnan(s)) {
            s = std::numeric_limits<double>::quiet_NaN();
        } else if (a > s) {
            s = a;
        }
    }
    return s;
}

// `_key_round(row, scale, bits) + 0.0`, column by column.
static inline void key_round(const double *r, int key_bits, double *k) {
    int e = 0;
    (void)std::frexp(scale_of(r), &e);
    const double inv = std::ldexp(1.0, key_bits - (e - 1));
    for (int c = 0; c < 3; ++c) {
        const double y = r[c] * inv;
        const double q = std::copysign(std::floor(std::fabs(y) + 0.5), y) / inv;
        k[c] = q + 0.0;
    }
}

// A representative as `_unpack_reps(_pack_reps(rep))` reads it: the first
// complex value is `rep0 + 1j * rep1` -- numpy casts each real operand to
// complex and multiplies (0 + 1i)(rep1 + 0i) as (0*rep1 - 1*0, 0*0 + 1*rep1),
// whichever loop it dispatches, since a product by 0 or 1 is exact -- and the
// second is rep2 stored as a real.
static inline void unpacked(const double *rep, double *out) {
    const double re = 0.0 * rep[1] - 1.0 * 0.0;
    const double im = 0.0 * 0.0 + 1.0 * rep[1];
    out[0] = rep[0] + re;
    out[1] = 0.0 + im;
    out[2] = rep[2];
}

class TripleKeyMap {
  public:
    explicit TripleKeyMap(int key_bits) : bits_(key_bits) {
        table_.assign(16, 0);
        mask_ = 15;
    }

    // rows (m, 3), distinct exact triples. Answers (out, first, rinv, n_new,
    // merged): out[i] row i's representative; `first` ascending and `rinv`
    // the first-appearance groups of `out` (`_unique_tri(out)`'s first and
    // inverse); n_new the classes this call made; merged the rows whose
    // representative differs from them under `!=`.
    py::tuple assign(py::array_t<double, py::array::c_style | py::array::forcecast> rows) {
        if (rows.ndim() != 2 || rows.shape(1) != 3)
            throw std::runtime_error("TripleKeyMap.assign: rows must be (m, 3)");
        const py::ssize_t m = rows.shape(0);
        check_room(m);
        py::array_t<double> out_a({m, static_cast<py::ssize_t>(3)});
        py::array_t<int64_t> rinv_a(m);
        std::vector<int64_t> first;
        Call call(n_);
        {
            const double *r = rows.data();
            double *out = out_a.mutable_data();
            int64_t *rinv = rinv_a.mutable_data();
            py::gil_scoped_release nogil;
            for (py::ssize_t i = 0; i < m; ++i) {
                const bool fresh_group = classify(r + 3 * i, out + 3 * i, call, &rinv[i]);
                if (fresh_group) first.push_back(static_cast<int64_t>(i));
            }
            end_call();
        }
        py::array_t<int64_t> first_a(static_cast<py::ssize_t>(first.size()));
        if (!first.empty())
            std::memcpy(first_a.mutable_data(), first.data(), first.size() * sizeof(int64_t));
        return py::make_tuple(out_a, first_a, rinv_a, static_cast<py::ssize_t>(n_ - call.n_start),
                              call.merged);
    }

    // `assign` fused with the exact dedup before it: three equal-length 1-D
    // columns (rho_eff, z, z') of ASKED points, repeats included. The
    // distinct rows are `_unique_rows`' -- exact equality under `!=`, first
    // appearance -- and each is classified in that order, as `assign` of
    // them would. Answers (urep, idx, n_distinct, n_new, merged): urep the
    // representatives' distinct rows (`assign`'s out[first]) and idx each
    // asked point's row of it (`rinv[inverse]`), without the (n, 3) stack or
    // the distinct rows ever existing as arrays.
    py::tuple assign_asked(py::array_t<double, py::array::c_style | py::array::forcecast> rho,
                           py::array_t<double, py::array::c_style | py::array::forcecast> z,
                           py::array_t<double, py::array::c_style | py::array::forcecast> zp) {
        if (rho.ndim() != 1 || z.ndim() != 1 || zp.ndim() != 1 || z.shape(0) != rho.shape(0) ||
            zp.shape(0) != rho.shape(0))
            throw std::runtime_error("TripleKeyMap.assign_asked: three equal 1-D columns");
        const py::ssize_t n = rho.shape(0);
        check_room(n);
        py::array_t<int64_t> idx_a(n);
        std::vector<double> urep;
        py::ssize_t n_distinct = 0;
        Call call(n_);
        {
            const double *c0 = rho.data();
            const double *c1 = z.data();
            const double *c2 = zp.data();
            int64_t *idx = idx_a.mutable_data();
            py::gil_scoped_release nogil;
            size_t cap = 16;
            while (cap < 2 * static_cast<size_t>(n)) cap <<= 1;
            // A large call's table is not held through the small ones after it.
            if (exact_table_.capacity() > 4 * cap && exact_table_.capacity() > (1u << 20))
                std::vector<uint64_t>().swap(exact_table_);
            exact_table_.assign(cap, 0);
            const size_t emask = cap - 1;
            exact_keys_.clear();
            exact_group_.clear();
            // Blocks of kBlock asked points: hashed with their home slots
            // prefetched, walked in order against the exact table, then the
            // block's new distinct rows keyed with their class slots
            // prefetched and classified in order. A prefetch reads nothing
            // it could change, so the order of every decision is the
            // row-by-row order.
            uint64_t eh[kBlock];
            uint64_t ek[kBlock][3];
            bool enan[kBlock];
            int64_t dpos[kBlock];
            int64_t pend[kBlock];
            uint64_t ckb[kBlock][3];
            bool cnan[kBlock];
            uint64_t ch[kBlock];
            for (py::ssize_t i0 = 0; i0 < n; i0 += kBlock) {
                const py::ssize_t i1 = std::min(n, i0 + kBlock);
                for (py::ssize_t i = i0; i < i1; ++i) {
                    const int j = static_cast<int>(i - i0);
                    const uint64_t b[3] = {bits_of(c0[i]), bits_of(c1[i]), bits_of(c2[i])};
                    enan[j] = is_nan(b[0]) || is_nan(b[1]) || is_nan(b[2]);
                    for (int c = 0; c < 3; ++c) ek[j][c] = float_key(b[c]);
                    eh[j] = hash3(ek[j]);
                    MW_PREFETCH(exact_table_.data() + (static_cast<size_t>(eh[j]) & emask));
                }
                int n_pend = 0;
                for (py::ssize_t i = i0; i < i1; ++i) {
                    const int j = static_cast<int>(i - i0);
                    const uint64_t *k = ek[j];
                    int64_t d = -1;
                    size_t s = 0;
                    const uint64_t tag = eh[j] & 0xffffffff00000000ULL;
                    if (!enan[j]) {
                        s = static_cast<size_t>(eh[j]) & emask;
                        for (;;) {
                            const uint64_t slot = exact_table_[s];
                            if (slot == 0) break;
                            const uint64_t e = (slot & 0xffffffffULL) - 1;
                            const uint64_t *sk = &exact_keys_[3 * static_cast<size_t>(e)];
                            if ((slot & 0xffffffff00000000ULL) == tag && sk[0] == k[0] &&
                                sk[1] == k[1] && sk[2] == k[2]) {
                                d = static_cast<int64_t>(e);
                                break;
                            }
                            s = (s + 1) & emask;
                        }
                    }
                    if (d < 0) {
                        // A new distinct row, in first appearance.
                        d = static_cast<int64_t>(n_distinct++);
                        exact_keys_.insert(exact_keys_.end(), k, k + 3);
                        exact_group_.push_back(-1);
                        if (!enan[j]) exact_table_[s] = tag | (static_cast<uint64_t>(d) + 1);
                        pend[n_pend++] = i;
                    }
                    dpos[j] = d;
                }
                for (int p = 0; p < n_pend; ++p) {
                    const py::ssize_t i = pend[p];
                    const double row[3] = {c0[i], c1[i], c2[i]};
                    class_key(row, ckb[p], &cnan[p], &ch[p]);
                    if (!cnan[p]) MW_PREFETCH(table_.data() + (static_cast<size_t>(ch[p]) & mask_));
                }
                for (int p = 0; p < n_pend; ++p) {
                    const py::ssize_t i = pend[p];
                    const double row[3] = {c0[i], c1[i], c2[i]};
                    double o[3];
                    int64_t g = 0;
                    if (classify_keyed(row, ckb[p], cnan[p], ch[p], o, call, &g))
                        urep.insert(urep.end(), o, o + 3);
                    exact_group_[static_cast<size_t>(dpos[i - i0])] = g;
                }
                for (py::ssize_t i = i0; i < i1; ++i)
                    idx[i] = exact_group_[static_cast<size_t>(dpos[i - i0])];
            }
            end_call();
        }
        const py::ssize_t n_groups = static_cast<py::ssize_t>(urep.size() / 3);
        py::array_t<double> urep_a({n_groups, static_cast<py::ssize_t>(3)});
        if (n_groups) std::memcpy(urep_a.mutable_data(), urep.data(), urep.size() * 8);
        return py::make_tuple(urep_a, idx_a, n_distinct,
                              static_cast<py::ssize_t>(n_ - call.n_start), call.merged);
    }

    py::ssize_t size() const { return n_; }

    // Bytes held: the keys, the representatives, the table, the group map.
    py::ssize_t nbytes() const {
        return static_cast<py::ssize_t>(
            keys_.capacity() * 8 + reps_.capacity() * 8 + table_.capacity() * 8 +
            group_.capacity() * 8 + exact_table_.capacity() * 8 +
            exact_keys_.capacity() * 8 + exact_group_.capacity() * 8);
    }

  private:
    struct Call {
        explicit Call(py::ssize_t n) : n_start(n) {}
        py::ssize_t n_start;
        int64_t merged = 0;
        int64_t n_groups = 0;
    };

    void check_room(py::ssize_t m) const {
        if (n_ + m >= static_cast<py::ssize_t>(std::numeric_limits<int32_t>::max()))
            throw std::runtime_error("TripleKeyMap: too many classes");
    }

    // One distinct row: its class (found, or made), its representative into
    // `o` (raw if the class is this call's, else as the numpy map reads it
    // back), the merged count, and its group among this call's
    // representatives into `*g`. True when that group is new.
    // A row's class key (`key_round`, folded), whether it holds a NaN, and
    // its hash.
    void class_key(const double *row, uint64_t *kb, bool *nan_key, uint64_t *h) const {
        double key[3];
        key_round(row, bits_, key);
        bool nan = false;
        for (int c = 0; c < 3; ++c) {
            const uint64_t b = bits_of(key[c]);
            nan |= is_nan(b);
            kb[c] = float_key(b);
        }
        *nan_key = nan;
        *h = hash3(kb);
    }

    bool classify(const double *row, double *o, Call &call, int64_t *g) {
        uint64_t kb[3];
        bool nan_key = false;
        uint64_t h = 0;
        class_key(row, kb, &nan_key, &h);
        return classify_keyed(row, kb, nan_key, h, o, call, g);
    }

    bool classify_keyed(const double *row, const uint64_t *kb, bool nan_key, uint64_t h,
                        double *o, Call &call, int64_t *g) {
        int64_t id = nan_key ? -1 : find(kb, h);
        if (id < 0) id = add(kb, row, nan_key);
        if (id >= call.n_start) {
            std::memcpy(o, &reps_[3 * static_cast<size_t>(id)], 24);
        } else {
            unpacked(&reps_[3 * static_cast<size_t>(id)], o);
        }
        if (o[0] != row[0] || o[1] != row[1] || o[2] != row[2]) ++call.merged;
        // The groups of the representatives: by class, except that one
        // holding a NaN is a group of its own, as `_unique_tri` makes it.
        if (std::isnan(o[0]) || std::isnan(o[1]) || std::isnan(o[2])) {
            *g = call.n_groups++;
            return true;
        }
        if (static_cast<size_t>(id) >= group_.size()) group_.resize(reps_.size() / 3, -1);
        int64_t &gid = group_[static_cast<size_t>(id)];
        if (gid >= 0) {
            *g = gid;
            return false;
        }
        gid = call.n_groups++;
        touched_.push_back(id);
        *g = gid;
        return true;
    }

    void end_call() {
        for (const int64_t id : touched_) group_[static_cast<size_t>(id)] = -1;
        touched_.clear();
    }

    int64_t find(const uint64_t *k, uint64_t h) const {
        const uint64_t tag = h & 0xffffffff00000000ULL;
        size_t s = static_cast<size_t>(h) & mask_;
        for (;;) {
            const uint64_t slot = table_[s];
            if (slot == 0) return -1;
            const uint64_t id = (slot & 0xffffffffULL) - 1;
            if ((slot & 0xffffffff00000000ULL) == tag && same(k, id))
                return static_cast<int64_t>(id);
            s = (s + 1) & mask_;
        }
    }

    bool same(const uint64_t *k, uint64_t id) const {
        const uint64_t *s = &keys_[3 * static_cast<size_t>(id)];
        return s[0] == k[0] && s[1] == k[1] && s[2] == k[2];
    }

    // A new class: its key and representative stored, and the key entered
    // in the table unless it holds a NaN (never found, as in `TripleTable`).
    int64_t add(const uint64_t *k, const double *row, bool nan_key) {
        const int64_t id = static_cast<int64_t>(n_);
        keys_.insert(keys_.end(), k, k + 3);
        reps_.insert(reps_.end(), row, row + 3);
        ++n_;
        if (2 * static_cast<size_t>(n_) > table_.size()) {
            rehash();  // places every key, this one included
        } else if (!nan_key) {
            place(id);
        }
        return id;
    }

    void place(int64_t i) {
        const uint64_t *k = &keys_[3 * static_cast<size_t>(i)];
        if (is_nan(k[0]) || is_nan(k[1]) || is_nan(k[2])) return;
        const uint64_t h = hash3(k);
        const uint64_t tag = h & 0xffffffff00000000ULL;
        size_t s = static_cast<size_t>(h) & mask_;
        for (;;) {
            if (table_[s] == 0) {
                table_[s] = tag | (static_cast<uint64_t>(i) + 1);
                return;
            }
            s = (s + 1) & mask_;
        }
    }

    void rehash() {
        size_t cap = table_.size();
        while (cap < 2 * static_cast<size_t>(n_)) cap <<= 1;
        table_.assign(cap, 0);
        mask_ = cap - 1;
        for (py::ssize_t i = 0; i < n_; ++i) place(i);
    }

    int bits_;
    py::ssize_t n_ = 0;
    size_t mask_ = 0;
    std::vector<uint64_t> keys_;  // 3 a class, folded
    std::vector<double> reps_;    // 3 a class, as first asked
    std::vector<uint64_t> table_;
    std::vector<int64_t> group_;  // class -> this call's group, -1 between calls
    std::vector<int64_t> touched_;
    // assign_asked's per-call exact dedup.
    std::vector<uint64_t> exact_table_;
    std::vector<uint64_t> exact_keys_;
    std::vector<int64_t> exact_group_;
};

}  // namespace triple_keys

void register_triple_keys(py::module_ &m) {
    py::class_<triple_keys::TripleKeyMap>(m, "TripleKeyMap")
        .def(py::init<int>(), py::arg("key_bits"))
        .def("assign", &triple_keys::TripleKeyMap::assign, py::arg("rows"))
        .def("assign_asked", &triple_keys::TripleKeyMap::assign_asked, py::arg("rho"),
             py::arg("z"), py::arg("zp"))
        .def("nbytes", &triple_keys::TripleKeyMap::nbytes)
        .def("__len__", &triple_keys::TripleKeyMap::size);
}
