// An exception must not leave an OpenMP parallel region: the runtime calls
// std::terminate, and the process dies with SIGABRT where a serial loop
// would have raised (momwire#2565: a kernel's `throw` in a fill's parallel
// loop killed the interpreter, a server or a sweep, with nothing catchable).
//
// `OmpFirstError` carries it out instead. Each iteration runs its body
// through `run(at, body)`; a throw is caught on its own thread and the one
// at the LOWEST iteration index is kept, so the exception that reaches the
// caller is the serial loop's first whatever the thread count or schedule.
// Later iterations still run and write values nobody reads. `rethrow()`
// after the region re-raises it on the calling thread, where pybind11 turns
// it into a Python exception and an executable's top-level handler reports
// it. Call `rethrow()` where the caller's GIL is held again (after a
// `MW_EK_RELEASE_GIL` scope closes).
//
// Include at FILE scope, before any namespace: the inline kernel headers
// that use it are included inside their TU's namespace and name it
// `::mw::OmpFirstError`.

#ifndef MW_OMP_FIRST_ERROR_H
#define MW_OMP_FIRST_ERROR_H

#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <utility>

namespace mw {

class OmpFirstError {
  public:
    template <class F>
    void run(int64_t at, F &&body) noexcept {
        try {
            std::forward<F>(body)();
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (at < at_) {
                at_ = at;
                err_ = std::current_exception();
            }
        }
    }

    void rethrow() const {
        if (err_) std::rethrow_exception(err_);
    }

  private:
    std::mutex mutex_;
    std::exception_ptr err_ = nullptr;
    int64_t at_ = std::numeric_limits<int64_t>::max();
};

}  // namespace mw

#endif  // MW_OMP_FIRST_ERROR_H
