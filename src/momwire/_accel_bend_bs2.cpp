#include "_accel_common.h"

#include "_bend_bs2_core.h"

#include <cstdint>
#include <stdexcept>
#include <vector>

// momwire#2497 (`bend_exact_kernel` on bs2): the numpy route's C++ passes,
// bound over `_bend_bs2_core.cpp`, which the executables' bs2 route runs too
// (one text, two callers):
//
// * `bend_bs2_select`: every (observer node, source segment) pair with a
//   nonzero region weight (`_bend_exact_kernel.region_weight`) whose two
//   segments share neither an owner label nor a line, in (node, source)
//   order, with the node's axial coordinate from the source's start, its
//   distance from the source axis and the weight.
// * `bend_bs2_inside`: per node, 1 less its depth inside another straight
//   run's side, the smallest over the runs near it.
// * `bend_bs2_assemble`: the plan's off-edge Galerkin assembly.
//
// Candidates come from sparse grids of centres, each centre with its own
// search radius (momwire#2508: a source's `reach`, the inside pass's spans).
//
// Geometry only in the first two; each result is a function of the inputs
// alone whatever the thread count (the core's fixed node blocks).

namespace bend_bs2_2497 {

using arr_d = py::array_t<double, py::array::c_style | py::array::forcecast>;
using arr_i = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;

static py::tuple select_py(arr_d pts, arr_i node_seg, arr_d seg_l, arr_d seg_t, arr_d seg_h,
                           arr_d seg_a, arr_i labels, arr_i line, arr_d reach, double r_rho,
                           double r_gap, double r_taper, double r_gap_max, int n_threads) {
    const int64_t P = node_seg.size(), N = seg_h.size();
    if (pts.size() != 3 * P || seg_l.size() != 3 * N || seg_t.size() != 3 * N ||
        seg_a.size() != N || labels.size() != N || line.size() != N || reach.size() != N)
        throw std::runtime_error("bend_bs2_select: inconsistent shapes");
    mw::bend_bs2::Selected s;
    {
        py::gil_scoped_release release;
        s = mw::bend_bs2::select_pairs(pts.data(), node_seg.data(), P, seg_l.data(), seg_t.data(),
                                       seg_h.data(), seg_a.data(), labels.data(), line.data(), N, reach.data(),
                                       r_rho, r_gap, r_taper, r_gap_max, n_threads);
    }
    const py::ssize_t M = (py::ssize_t)s.po.size();
    arr_i a_po(M), a_pj(M);
    arr_d a_z(M), a_r(M), a_w(M);
    std::copy(s.po.begin(), s.po.end(), a_po.mutable_data());
    std::copy(s.pj.begin(), s.pj.end(), a_pj.mutable_data());
    std::copy(s.z.begin(), s.z.end(), a_z.mutable_data());
    std::copy(s.rho.begin(), s.rho.end(), a_r.mutable_data());
    std::copy(s.w.begin(), s.w.end(), a_w.mutable_data());
    return py::make_tuple(a_po, a_pj, a_z, a_r, a_w);
}

static arr_d inside_py(arr_d pts, arr_i node_seg, arr_d seg_l, arr_d seg_t, arr_d seg_h,
                       arr_d seg_a, arr_i labels, arr_i line, arr_i run_first, arr_d run_lo,
                       arr_d run_hi, arr_d span_c, arr_d span_r, arr_i span_run, arr_d b_run,
                       arr_i line_ptr, arr_i by_line, double reach, int n_threads) {
    const int64_t P = node_seg.size(), N = seg_h.size(), R = run_first.size(),
                  S = span_r.size();
    if (pts.size() != 3 * P || seg_l.size() != 3 * N || seg_t.size() != 3 * N ||
        seg_a.size() != N || labels.size() != N || line.size() != N || run_lo.size() != R ||
        run_hi.size() != R || span_c.size() != 3 * S || span_run.size() != S ||
        b_run.size() != R || line_ptr.size() != R + 1 || by_line.size() != N)
        throw std::runtime_error("bend_bs2_inside: inconsistent shapes");
    const int64_t *SR = span_run.data();
    for (int64_t s = 0; s < S; ++s)
        if (SR[s] < 0 || SR[s] >= R) throw std::runtime_error("bend_bs2_inside: span run");
    arr_d out(P);
    double *W = out.mutable_data();
    {
        py::gil_scoped_release release;
        mw::bend_bs2::inside_weight(pts.data(), node_seg.data(), P, seg_l.data(), seg_t.data(),
                                    seg_h.data(), seg_a.data(), labels.data(), line.data(), N,
                                    run_first.data(), run_lo.data(), run_hi.data(), span_c.data(),
                                    span_r.data(), SR, S, b_run.data(), line_ptr.data(),
                                    by_line.data(), reach, n_threads, W);
    }
    return out;
}

using cd = std::complex<double>;
using arr_c = py::array_t<cd, py::array::c_style | py::array::forcecast>;
using arr_i8 = py::array_t<int8_t, py::array::c_style | py::array::forcecast>;

// Z += the off-edge Galerkin assembly of the plan's pairs
// (`_bend_exact_kernel_bs2.apply`, whose numpy reference this is), both
// orientations of each (momwire#2503); Z of any strides.
static void assemble_py(arr_i sp_inv, arr_i8 flip, arr_d Wu, arr_c dN, arr_i si, arr_i sj,
                        arr_d td, arr_i basis, arr_d Pw, arr_d dPw, cd cA, cd cP,
                        arr_i row_of, py::array_t<cd> Z) {
    const int64_t P = sp_inv.size(), S = si.size();
    if (Wu.ndim() != 2 || Wu.shape(0) != P) throw std::runtime_error("bend_bs2_assemble: Wu");
    if (flip.size() != P) throw std::runtime_error("bend_bs2_assemble: flip");
    const int64_t nd = Wu.shape(1);
    if (dN.ndim() != 2 || dN.shape(0) != nd || dN.shape(1) != P)
        throw std::runtime_error("bend_bs2_assemble: dN");
    if (sj.size() != S || td.size() != S) throw std::runtime_error("bend_bs2_assemble: pairs");
    if (basis.ndim() != 2 || Pw.ndim() != 3 || dPw.ndim() != 3 || Pw.shape(2) != nd)
        throw std::runtime_error("bend_bs2_assemble: wings");
    if (Z.ndim() != 2) throw std::runtime_error("bend_bs2_assemble: Z must be 2-D");
    const int64_t E = basis.shape(1);
    cd *z = Z.mutable_data();
    const int64_t sr = Z.strides(0) / (int64_t)sizeof(cd), sc = Z.strides(1) / (int64_t)sizeof(cd);
    py::gil_scoped_release release;
    mw::bend_bs2::assemble(sp_inv.data(), flip.data(), Wu.data(), P, nd, dN.data(), si.data(), sj.data(),
                           td.data(), S, basis.data(), Pw.data(), dPw.data(), E, cA, cP, row_of.data(),
                           row_of.size(), z, Z.shape(0), Z.shape(1), sr, sc);
}

}  // namespace bend_bs2_2497

void register_bend_bs2(py::module_ &m) {
    using namespace bend_bs2_2497;
    m.def("bend_bs2_select", &select_py,
          "The (node, source) pairs with a nonzero region weight, unowned: "
          "(po, pj, z, rho, w) in (node, source) order. momwire#2497.",
          py::arg("pts"), py::arg("node_seg"), py::arg("seg_l"), py::arg("seg_t"),
          py::arg("seg_h"), py::arg("seg_a"), py::arg("labels"), py::arg("line"),
          py::arg("reach"), py::arg("region_rho"), py::arg("region_gap"), py::arg("region_taper"),
          py::arg("region_gap_max"), py::arg("n_threads") = 0);
    m.def("bend_bs2_inside", &inside_py,
          "Per node: 1 less its depth inside another straight run's side. momwire#2497.",
          py::arg("pts"), py::arg("node_seg"), py::arg("seg_l"), py::arg("seg_t"),
          py::arg("seg_h"), py::arg("seg_a"), py::arg("labels"), py::arg("line"),
          py::arg("run_first"), py::arg("run_lo"), py::arg("run_hi"), py::arg("span_c"),
          py::arg("span_r"), py::arg("span_run"), py::arg("b_run"), py::arg("line_ptr"),
          py::arg("by_line"), py::arg("reach"), py::arg("n_threads") = 0);
    m.def("bend_bs2_assemble", &assemble_py,
          "Z += the off-edge Galerkin assembly of the bend plan's pairs, both "
          "orientations of each (row_of empty: identity). momwire#2497, #2503.",
          py::arg("sp_inv"), py::arg("flip"), py::arg("Wu"), py::arg("dN"), py::arg("si"), py::arg("sj"),
          py::arg("td"), py::arg("basis"), py::arg("Pw"), py::arg("dPw"), py::arg("cA"),
          py::arg("cP"), py::arg("row_of"), py::arg("Z"));
    m.attr("bend_bs2_2497") = true;
    // The reciprocal assembly's signature (`flip`), which the Python side checks.
    m.attr("bend_bs2_2503") = true;
    m.def(
        "bend_bs2_plan_counts",
        []() {
            long long built = 0, found = 0;
            mw::bend_bs2::plan_counts(built, found);
            return py::make_tuple(built, found);
        },
        "(built, found): the C++ route's bend plans (`plan_for`'s store), process totals. momwire#2494.");
    // Per-source reaches (`reach`, the inside pass's spans), momwire#2508.
    m.attr("bend_bs2_2508") = true;
}
