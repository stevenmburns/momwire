#include "_accel_common.h"
#include "_plan_cache.h"  // the line plans' store (`_exact_kernel_line_plan_inline.h`)

#include <algorithm>
#include <cstring>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

// momwire#2494 (`bend_exact_kernel`, opt-in, reach 1): the exact ring
// kernel's point moments over a LIST of (observer, source segment) pairs,
// each with its own observer ring radius a1 and source radius a2
// (`_bend_exact_kernel.exact_moments`). The numpy reference is
// `_exact_kernel.point_moments2` / `point_moments` per pair; this is the
// same formulas through the same inline text the point TU compiles
// (`point_moments2` of `_exact_kernel_cross_inline.h`, `point_moments` of
// `_exact_kernel_point_inline.h`), so each value is a function of its own
// pair alone, bit-stable whatever the thread count.
//
// A pair whose a1 equals a2 (the observer's ring on the source's own
// radius, a bend's rho -> 0 limit) takes the one-radius moments with their
// exact log split: the two-radius rule has none, and its chunks start at
// |a1 - a2|.
//
// Its own TU so that no existing kernel's codegen can move with it
// (momwire#1187); the shared headers are included verbatim, as the point
// TU includes them.

namespace bend_exact_kernel_2494 {

#include "_exact_kernel_ring_inline.h"

#include "_exact_kernel_table_inline.h"

#define MW_EK_RELEASE_GIL py::gil_scoped_release release;
#include "_exact_kernel_point_inline.h"

#include "_exact_kernel_cross_inline.h"

using arr_d = py::array_t<double, py::array::c_style | py::array::forcecast>;

static void pair_moments_py(arr_d c, arr_d h, arr_d a1, arr_d a2, double k, int nq, arr_d xg,
                            arr_d wg, arr_d xs, arr_d ws, arr_d wls,
                            py::array_t<std::complex<double>, py::array::c_style> out,
                            int n_threads) {
    if (nq < 1 || nq > MAXND) throw std::runtime_error("bend moments: nq must be in [1, 6]");
    const int64_t P = c.size();
    if (h.size() != P || a1.size() != P || a2.size() != P)
        throw std::runtime_error("bend moments: c, h, a1, a2 must have one length");
    if (out.ndim() != 2 || out.shape(0) != nq || out.shape(1) != P)
        throw std::runtime_error("bend moments: out must be (nq, P) complex128");
    if (xg.size() != wg.size() || xs.size() != ws.size() || xs.size() != wls.size() ||
        xg.size() == 0 || xs.size() == 0)
        throw std::runtime_error("bend moments: inconsistent quadrature rules");
    Rules R;
    R.xg.assign(xg.data(), xg.data() + xg.size());
    R.wg.assign(wg.data(), wg.data() + wg.size());
    R.xs.assign(xs.data(), xs.data() + xs.size());
    R.ws.assign(ws.data(), ws.data() + ws.size());
    R.wls.assign(wls.data(), wls.data() + wls.size());
    const double *C = c.data(), *H = h.data(), *A1 = a1.data(), *A2 = a2.data();
    cd *O = out.mutable_data();
    const int nt = resolve_threads(n_threads);
    py::gil_scoped_release release;
#pragma omp parallel for schedule(dynamic, 16) num_threads(nt)
    for (int64_t i = 0; i < P; ++i) {
        cd M[MAXND];
        if (A1[i] == A2[i])
            point_moments(C[i], H[i], nq, A2[i], k, R, M);
        else
            point_moments2(C[i], H[i], A1[i], A2[i], k, nq, R, M);
        for (int q = 0; q < nq; ++q) O[q * P + i] = M[q];
    }
}

}  // namespace bend_exact_kernel_2494

void register_bend_exact_kernel(py::module_ &m) {
    using namespace bend_exact_kernel_2494;
    m.def("bend_exact_kernel_moments", &pair_moments_py,
          "Write the exact-kernel point moments of each (c, h, a1, a2) pair into out "
          "(nq, P), complex128: two radii where a1 != a2, one radius where equal. "
          "momwire#2494.",
          py::arg("c"), py::arg("h"), py::arg("a1"), py::arg("a2"), py::arg("k"), py::arg("nq"),
          py::arg("x_gl"), py::arg("w_gl"), py::arg("x_split"), py::arg("w_split"),
          py::arg("wlog_split"), py::arg("out"), py::arg("n_threads") = 0);
    m.attr("bend_exact_kernel_2494") = true;
}
