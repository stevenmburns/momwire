// A `mw::nd::Host` that hands a released large array's memory to the next
// large array (momwire#2256, item 4: first-touch page faults).
//
// Why. The bs2 fill's moment tensors are host allocations of the kernels'
// own outputs: on the 1,440-segment Yagi of #2256 the chunked fill asks for
// a 268 MB and a 30 MB (3, 3, rows, N) block every frequency, the tensor
// route its whole J. The default host takes each from the OS afresh
// (`aligned_alloc` above glibc's mmap threshold, on transparent huge pages),
// and the first write of every page faults into the kernel, which zeroes it
// (and on a box whose free memory is fragmented, compacts first to find a
// huge page). Measured on Rocketlake, sse2 exe, 4 threads,
// `single-1in-f15`: 2.7 s of system CPU inside the kernel calls against
// 13.5 s of user CPU there, nearly all of the process's 2.8 s. Handing
// frequency f + 1 the pages frequency f already faulted in removes it.
//
// What it holds. At most ONE free block, the largest released above
// KEEP_BYTES, and only until a request it cannot serve: a request that does
// not fit drops the held block BEFORE it allocates, so a free block never
// sits beside a fresh one. So the held block is one an earlier phase held
// live, and it sits beside a later phase (the factor, the readouts, the
// next frequency's smaller arrays) instead of being unmapped. That is a
// peak argument, not a proof: a later phase that held more than the fill,
// beside it, would see the peak rise. The peak RSS is gated (momwire#2256
// item 4's study note: at most +1.6 % on its timing decks).
//
// What it hands out. A reused block is ZEROED before it is returned
// (unless the caller has opened a `WrittenWhole` scope, below). A
// fresh allocation above glibc's mmap ceiling is a new mapping and reads as
// zeros, and a consumer may have come to rely on that without saying so
// (the trap of momwire#2260: a byte gate cannot see an element nobody
// writes); a reused block would read the previous array's values instead.
// Zeroing makes the reused block read exactly what a fresh mapping reads,
// so no consumer's bytes can move, whether or not it writes every element,
// and no allocation site's coverage has to be argued. A memset moves zero
// bits in any order, across the threads: the stores the kernel did when it
// zeroed the fresh pages, without the faults (or a compaction).
//
// Where. Only where no host is installed (the standalone executable's
// world, `installed_host() == nullptr`), and only as long as the owner
// keeps it installed (`HostScope`). Under a binding's host every array is a
// numpy array that Python must see and drop with the GIL held; that route
// keeps its own allocations.
#pragma once

#include "_mw_nd.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#if defined(_OPENMP)
#include <omp.h>
#endif

namespace mw {
namespace nd {

// A scope on this thread whose large host arrays are each written whole
// before any element is read, so a reused block handed out inside it need
// not be zeroed. A caller opens one only around code whose coverage it has
// argued path by path, where the code is (the bs2 chunked fill's off-edge
// kernels, `compute_Z_chunked`). On the 1,440-segment Yagi the zeroing it
// saves is a 268 MB memset a frequency, 2.2-2.8 % of the fill (paired,
// 4 threads, 15 frequencies). It changes nothing under any other host.
class WrittenWhole {
  public:
    WrittenWhole() { depth()++; }
    ~WrittenWhole() { depth()--; }
    WrittenWhole(const WrittenWhole &) = delete;
    WrittenWhole &operator=(const WrittenWhole &) = delete;
    static bool active() { return depth() > 0; }

  private:
    static int &depth() {
        static thread_local int d = 0;
        return d;
    }
};

class RecyclingHost final : public Host {
  public:
    // Only a block above KEEP_BYTES is kept once released. glibc serves a
    // free'd block up to its largest dynamic mmap threshold (32 MiB on
    // 64-bit, DEFAULT_MMAP_THRESHOLD_MAX) from its heap the next time, its
    // pages resident already; only above it is every allocation a fresh
    // mapping, faulted in anew. Keeping a block glibc recycles anyway only
    // keeps its memory from the heap's other users: on the 373-segment decks
    // of #2256 (a whole J of 20 MB) keeping blocks from 4 MiB raised the
    // peak RSS 9 % and saved no system time (0.05 s of 2.3 s CPU before it).
    // (The numbers are glibc's; elsewhere they only decide what is held.)
    static constexpr std::size_t KEEP_BYTES = std::size_t(32) << 20;
    // A request above TAKE_BYTES (the default host's huge-page threshold)
    // takes the kept block when it fits, however much smaller it is. The
    // chunked fill's last chunk of a frequency (30 MB beside the 268 MB
    // chunk on the 1,440-segment Yagi) must take it: glibc would put it on
    // its heap and keep it resident there, beside the kept block, for a 9 %
    // higher peak.
    static constexpr std::size_t TAKE_BYTES = std::size_t(4) << 20;

    RecyclingHost() : st_(std::make_shared<State>()) {}

    Buffer allocate(dtype type, std::size_t itemsize, int ndim, const ssize_t *shape) override {
        std::size_t bytes = itemsize;
        for (int k = 0; k < ndim; k++) bytes *= static_cast<std::size_t>(shape[k]);
        if (bytes <= TAKE_BYTES) return Host::allocate(type, itemsize, ndim, shape);
        Held h;
        {
            std::lock_guard<std::mutex> lk(st_->mu);
            h = std::move(st_->held);
            st_->held = Held();
        }
        if (h.owner && h.capacity >= bytes) {
            if (!WrittenWhole::active()) zero(h.ptr, bytes);
            return wrap(layout(itemsize, ndim, shape, h.ptr), std::move(h));
        }
        h = Held();  // drop the one that does not fit before allocating
        Buffer b = Host::allocate(type, itemsize, ndim, shape);
        if (bytes <= KEEP_BYTES) return b;  // glibc's to recycle
        Held fresh;
        fresh.ptr = b.ptr;
        fresh.capacity = bytes;
        fresh.owner = std::move(b.owner);
        return wrap(b, std::move(fresh));
    }

  private:
    struct Held {
        void *ptr = nullptr;
        std::size_t capacity = 0;
        std::shared_ptr<void> owner;  // the default host's allocation
    };
    struct State {
        std::mutex mu;
        Held held;
        // A released block: kept if it is larger than the one held (the
        // smaller one freed), so the held block is the largest released.
        void give_back(Held h) {
            Held drop;
            {
                std::lock_guard<std::mutex> lk(mu);
                if (!held.owner || h.capacity > held.capacity) {
                    drop = std::move(held);
                    held = std::move(h);
                } else {
                    drop = std::move(h);
                }
            }
        }  // `drop` frees outside the lock
    };

    // `Host::allocate`'s C-order shape and byte strides over `p`.
    static Buffer layout(std::size_t itemsize, int ndim, const ssize_t *shape, void *p) {
        Buffer b;
        b.ndim = ndim;
        ssize_t acc = static_cast<ssize_t>(itemsize);
        for (int k = ndim - 1; k >= 0; k--) {
            b.shape[k] = shape[k];
            b.strides[k] = acc;
            acc *= shape[k];
        }
        b.ptr = p;
        b.writeable = true;
        return b;
    }

    // The array's owner returns its memory here instead of freeing it.
    Buffer wrap(Buffer b, Held h) const {
        std::shared_ptr<State> st = st_;
        void *p = h.ptr;
        auto keep = std::make_shared<Held>(std::move(h));
        b.owner = std::shared_ptr<void>(p, [st, keep](void *) { st->give_back(std::move(*keep)); });
        return b;
    }

    // Zeros across the threads, a 2 MiB (huge-page) slice each: zero bits
    // land the same in any order.
    static void zero(void *p, std::size_t bytes) {
        char *c = static_cast<char *>(p);
        constexpr std::size_t SLICE = std::size_t(1) << 21;
        const std::ptrdiff_t n = static_cast<std::ptrdiff_t>((bytes + SLICE - 1) / SLICE);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
        for (std::ptrdiff_t s = 0; s < n; s++) {
            const std::size_t o = static_cast<std::size_t>(s) * SLICE;
            std::memset(c + o, 0, std::min(SLICE, bytes - o));
        }
    }

    std::shared_ptr<State> st_;
};

}  // namespace nd
}  // namespace mw
