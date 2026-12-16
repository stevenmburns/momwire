// The process-wide store of geometry-keyed plans, shared by bs2's split plans
// (`_bspline_crossing_core.cpp`), razor2p's row plans
// (`_razor_crossing_core.cpp`), the exact kernel's line plans
// (`_exact_kernel_line_plan_inline.h`) and the pair-reuse plans
// (`_pair_reuse_core.cpp`).
//
// What is shared is the store: immutable plans held by `shared_ptr`, most
// recently used first, each with the bytes it was stored at, and one
// eviction rule. What stays with each owner: the key (each holds exactly what
// its plan reads), the budget and its test hook, the counters, and the lock's
// scope, since three owners guard more than the store with it (the line
// plans' switch and counters, the reuse plans' per-basis counters and cap).
// So the store does not lock: every call below is made with `mu` held, as
// each owner held its own mutex before.
//
// Plans are immutable once stored and shared out by pointer: a reader keeps
// one alive across an eviction, and concurrent fills never see one change,
// so the bytes recorded at `push_front` stay the plan's bytes.
#pragma once

#include <cstddef>
#include <list>
#include <memory>
#include <mutex>
#include <utility>

namespace mw {

// An owner whose key lives inside its plan stores no tag.
struct NoPlanTag {};

template <class Plan, class Tag = NoPlanTag>
class PlanCache {
  public:
    struct Entry {
        Tag tag;
        std::shared_ptr<const Plan> plan;
        size_t bytes = 0;
    };

    std::mutex mu;  // held by the caller around every call below

    // The first entry `match(entry)` accepts, moved to the front; null if none.
    template <class Match>
    std::shared_ptr<const Plan> find(const Match &match) {
        for (auto it = e_.begin(); it != e_.end(); ++it)
            if (match(*it)) {
                e_.splice(e_.begin(), e_, it);
                return e_.front().plan;
            }
        return nullptr;
    }

    // Whether any entry matches; the order is untouched (a concurrent fill
    // that stored the same geometry first).
    template <class Match>
    bool contains(const Match &match) const {
        for (const Entry &x : e_)
            if (match(x)) return true;
        return false;
    }

    void push_front(Tag tag, std::shared_ptr<const Plan> plan, size_t bytes) {
        e_.push_front(Entry{std::move(tag), std::move(plan), bytes});
    }

    // Walking newest first, drops every entry past the newest `keep` once the
    // running bytes (the dropped ones' included) pass `cap`, or once `max_count`
    // entries precede it. Bytes are never negative, so the running total only
    // grows and what goes is the oldest tail: the newest entries kept within
    // `cap` and `max_count`, and the newest `keep` whatever their size. Returns
    // the entries dropped.
    size_t trim(size_t cap, size_t keep, size_t max_count = static_cast<size_t>(-1)) {
        size_t total = 0, i = 0, dropped = 0;
        for (auto it = e_.begin(); it != e_.end(); i++) {
            total += it->bytes;
            if (i >= keep && (total > cap || i >= max_count)) {
                it = e_.erase(it);
                dropped++;
            } else {
                ++it;
            }
        }
        return dropped;
    }

    // Drops the first entry `match` accepts; whether one was dropped.
    template <class Match>
    bool erase_first(const Match &match) {
        for (auto it = e_.begin(); it != e_.end(); ++it)
            if (match(*it)) {
                e_.erase(it);
                return true;
            }
        return false;
    }

    // Drops every entry `match` accepts.
    template <class Match>
    void erase_if(const Match &match) {
        for (auto it = e_.begin(); it != e_.end();)
            if (match(*it))
                it = e_.erase(it);
            else
                ++it;
    }

    void clear() { e_.clear(); }
    size_t size() const { return e_.size(); }
    size_t bytes() const {
        size_t b = 0;
        for (const Entry &x : e_) b += x.bytes;
        return b;
    }

  private:
    std::list<Entry> e_;  // most recently used first
};

}  // namespace mw
