#include "_accel_common.h"
#include "_accel_somm_proj_py.h"
#include "_somm_pairs_core.h"
#include "_somm_pairs_owned_core.h"
#include "_remainder_graded_core.h"

// momwire#1201: the Sommerfeld remainder at LISTED (observer, source) pairs.
//
// `remainder_field_proj_batch` fills a full (M, S) table because the fixed-order
// rules share one source node set across every observer. The graded rule of
// `_remainder_graded` does not: each observer node carries its own source
// nodes, split and graded toward that node's image. This is the same
// `somm_proj::proj_one` evaluated at (obs[owner[n]], src[n]) for each n.
//
// Its own translation unit on purpose. `proj_one` is `static inline` and the
// two existing callers live in _accel_somm.cpp; a third caller there could move
// the compiler's unit-wide inlining budget and with it the codegen of kernels
// every Sommerfeld solve runs (the momwire#1194 hazard). Here it cannot.
namespace somm_pairs {

static py::array_t<std::complex<double>> remainder_field_proj_owned(
    py::array_t<double, py::array::c_style | py::array::forcecast> obs,
    py::array_t<double, py::array::c_style | py::array::forcecast> t_obs,
    py::array_t<double, py::array::c_style | py::array::forcecast> src,
    py::array_t<double, py::array::c_style | py::array::forcecast> t_src,
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> owner,
    double ground_z, double k, double r1_max, double r_break, double th_split,
    double r_near,
    py::array_t<double, py::array::c_style | py::array::forcecast> reg_r0,
    py::array_t<double, py::array::c_style | py::array::forcecast> reg_dr,
    py::array_t<double, py::array::c_style | py::array::forcecast> reg_th0,
    py::array_t<double, py::array::c_style | py::array::forcecast> reg_dth,
    std::vector<py::array_t<std::complex<double>,
                            py::array::c_style | py::array::forcecast>> reg_vals,
    py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast>
        far,
    uintptr_t cancel_flag = 0) {
    using somm_proj::cd;
    auto ob = obs.unchecked<2>();
    auto tob = t_obs.unchecked<2>();
    auto sb = src.unchecked<2>();
    auto tsb = t_src.unchecked<2>();
    auto own = owner.unchecked<1>();
    if (ob.shape(1) != 3 || tob.shape(1) != 3 || sb.shape(1) != 3 ||
        tsb.shape(1) != 3)
        throw std::runtime_error("obs/src/tangent arrays must have shape (*, 3)");
    if (ob.shape(0) != tob.shape(0) || sb.shape(0) != tsb.shape(0) ||
        own.shape(0) != sb.shape(0))
        throw std::runtime_error(
            "points, tangents and owner must have matching lengths");
    const py::ssize_t M = ob.shape(0);
    const py::ssize_t S = sb.shape(0);
    for (py::ssize_t n = 0; n < S; ++n)
        if (own(n) < 0 || own(n) >= M)
            throw std::runtime_error("owner index out of range");

    somm_proj::GridView G = somm_proj::build_grid_view(
        r1_max, r_break, th_split, r_near, reg_r0.unchecked<1>(),
        reg_dr.unchecked<1>(), reg_th0.unchecked<1>(), reg_dth.unchecked<1>(),
        reg_vals);
    somm_proj::set_far(G, far);

    py::array_t<std::complex<double>> out(S);
    std::complex<double> *outp = out.mutable_data();
    const double *obp = obs.data(), *tobp = t_obs.data(), *sbp = src.data(), *tsbp = t_src.data();
    const int64_t *ownp = owner.data();
    py::gil_scoped_release release;
    // the kernel is the core's (momwire#1718 S5b), so the C++ route's
    // graded correction calls the same text
    somm_core::remainder_field_proj_owned(G, ground_z, k, obp, tobp, sbp, tsbp, ownp, S, outp, cancel_flag);
    return out;
}

// The graded rule's inner integral, fused (momwire#1201). Observer node m
// owns the source panels [ptr[m], ptr[m+1]) of the segment a0[m] + t*dvec[m],
// t in [0, 1], of physical length len[m]; each panel [p0, p1] gets the
// Gauss rule (xg, wg) on [-1, 1]. Returns
//   v[m, P] = sum over m's nodes of  w * len * F(obs[m], src(t)) * (len*t)^P
// for P < d1 — the source-side moments `_remainder_graded._inner_moments`
// takes in numpy, without materialising a single node array. One OpenMP
// iteration per observer node, its panels summed in order, so the result
// does not depend on the thread count.
static py::array_t<std::complex<double>> remainder_graded_inner(
    py::array_t<double, py::array::c_style | py::array::forcecast> obs,
    py::array_t<double, py::array::c_style | py::array::forcecast> t_obs,
    py::array_t<double, py::array::c_style | py::array::forcecast> a0,
    py::array_t<double, py::array::c_style | py::array::forcecast> dvec,
    py::array_t<double, py::array::c_style | py::array::forcecast> t_src,
    py::array_t<double, py::array::c_style | py::array::forcecast> len,
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> ptr,
    py::array_t<double, py::array::c_style | py::array::forcecast> p0,
    py::array_t<double, py::array::c_style | py::array::forcecast> p1,
    py::array_t<double, py::array::c_style | py::array::forcecast> xg,
    py::array_t<double, py::array::c_style | py::array::forcecast> wg,
    int d1, double ground_z, double k, double r1_max, double r_break,
    double th_split, double r_near,
    py::array_t<double, py::array::c_style | py::array::forcecast> reg_r0,
    py::array_t<double, py::array::c_style | py::array::forcecast> reg_dr,
    py::array_t<double, py::array::c_style | py::array::forcecast> reg_th0,
    py::array_t<double, py::array::c_style | py::array::forcecast> reg_dth,
    std::vector<py::array_t<std::complex<double>,
                            py::array::c_style | py::array::forcecast>> reg_vals,
    py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast>
        far,
    uintptr_t cancel_flag = 0) {
    using somm_proj::cd;
    auto ob = obs.unchecked<2>();
    auto tob = t_obs.unchecked<2>();
    auto A = a0.unchecked<2>();
    auto D = dvec.unchecked<2>();
    auto ts = t_src.unchecked<2>();
    auto Ln = len.unchecked<1>();
    auto pt = ptr.unchecked<1>();
    auto P0 = p0.unchecked<1>();
    auto P1 = p1.unchecked<1>();
    auto X = xg.unchecked<1>();
    auto Wg = wg.unchecked<1>();
    const py::ssize_t M = ob.shape(0);
    const py::ssize_t NP = P0.shape(0);
    const py::ssize_t NG = X.shape(0);
    if (ob.shape(1) != 3 || tob.shape(1) != 3 || A.shape(1) != 3 ||
        D.shape(1) != 3 || ts.shape(1) != 3)
        throw std::runtime_error("point/tangent arrays must have shape (M, 3)");
    if (tob.shape(0) != M || A.shape(0) != M || D.shape(0) != M ||
        ts.shape(0) != M || Ln.shape(0) != M || pt.shape(0) != M + 1)
        throw std::runtime_error("per-observer arrays must have length M (ptr M+1)");
    if (P1.shape(0) != NP || Wg.shape(0) != NG || d1 < 1)
        throw std::runtime_error("panel / rule arrays inconsistent");
    if (pt(0) != 0 || pt(M) != NP)
        throw std::runtime_error("ptr must run from 0 to the panel count");
    for (py::ssize_t m = 0; m < M; ++m)
        if (pt(m + 1) < pt(m))
            throw std::runtime_error("ptr must be non-decreasing");

    somm_proj::GridView G = somm_proj::build_grid_view(
        r1_max, r_break, th_split, r_near, reg_r0.unchecked<1>(),
        reg_dr.unchecked<1>(), reg_th0.unchecked<1>(), reg_dth.unchecked<1>(),
        reg_vals);
    somm_proj::set_far(G, far);

    py::array_t<std::complex<double>> out({M, (py::ssize_t)d1});
    cd *outp = out.mutable_data();
    const double *obp = obs.data(), *tobp = t_obs.data(), *ap = a0.data(), *dp = dvec.data(),
                 *tsp = t_src.data(), *lp = len.data(), *p0p = p0.data(), *p1p = p1.data(),
                 *xp = xg.data(), *wp = wg.data();
    const int64_t *ptp = ptr.data();
    py::gil_scoped_release release;
    somm_core::remainder_graded_inner(G, ground_z, k, obp, tobp, ap, dp, tsp, lp, ptp, M, p0p, p1p, xp, wp, NG,
                                      d1, outp, cancel_flag);
    return out;
}

// momwire#2298: razor2p's point observers on the remainder's per-pair rule
// (`mw::graded`, the core bs2's Galerkin pairs read). The Python route calls
// the same three functions the executable's front calls, so both list the
// same pairs, read the same nodes and integrate them alike.
using darr = py::array_t<double, py::array::c_style | py::array::forcecast>;
using iarr = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;
using cdarr = py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast>;

static void check3(const darr &a, const char *what) {
    if (a.ndim() != 2 || a.shape(1) != 3) throw std::runtime_error(std::string(what) + " must be (*, 3)");
}

static std::vector<int64_t> ivec(const iarr &a) { return std::vector<int64_t>(a.data(), a.data() + a.size()); }

static py::tuple remainder_point_pairs(darr obs, iarr obs_seg, darr sl, darr sr, double ground_z, int64_t base) {
    check3(obs, "obs");
    if (obs_seg.size() != obs.shape(0)) throw std::runtime_error("obs_seg must have one entry per observer");
    check3(sl, "sl");
    check3(sr, "sr");
    if (sl.shape(0) != sr.shape(0)) throw std::runtime_error("sl and sr must match");
    std::vector<int64_t> I, J, Q;
    {
        py::gil_scoped_release release;
        mw::graded::point_pairs(obs.data(), obs.shape(0), obs_seg.data(), sl.data(), sr.data(), sl.shape(0), ground_z,
                                base, I, J, Q);
    }
    const auto arr = [](const std::vector<int64_t> &v) {
        iarr a(static_cast<py::ssize_t>(v.size()));
        std::copy(v.begin(), v.end(), a.mutable_data());
        return a;
    };
    return py::make_tuple(arr(I), arr(J), arr(Q));
}

static void check_pairs(const darr &obs, const darr &sl, const darr &sr, const iarr &I, const iarr &J,
                        const iarr &Q) {
    check3(obs, "obs");
    check3(sl, "sl");
    check3(sr, "sr");
    if (I.size() != J.size() || I.size() != Q.size()) throw std::runtime_error("I, J, Q must match");
    for (py::ssize_t t = 0; t < I.size(); t++)
        if (I.data()[t] < 0 || I.data()[t] >= obs.shape(0) || J.data()[t] < 0 || J.data()[t] >= sl.shape(0))
            throw std::runtime_error("pair index out of range");
}

static cdarr remainder_point_moments(darr obs, darr t_obs, darr sl, darr sr, darr t_src, iarr I, iarr J, iarr Q,
                                     int d1, double ground_z, double k, double r1_max, double r_break,
                                     double th_split, double r_near, darr reg_r0, darr reg_dr, darr reg_th0,
                                     darr reg_dth, std::vector<cdarr> reg_vals, cdarr far,
                                     uintptr_t cancel_flag = 0) {
    check_pairs(obs, sl, sr, I, J, Q);
    check3(t_obs, "t_obs");
    check3(t_src, "t_src");
    somm_proj::GridView G = somm_proj::build_grid_view(r1_max, r_break, th_split, r_near, reg_r0.unchecked<1>(),
                                                       reg_dr.unchecked<1>(), reg_th0.unchecked<1>(),
                                                       reg_dth.unchecked<1>(), reg_vals);
    somm_proj::set_far(G, far);
    const std::vector<int64_t> Iv = ivec(I), Jv = ivec(J), Qv = ivec(Q);
    cdarr out({static_cast<py::ssize_t>(Iv.size()), static_cast<py::ssize_t>(d1)});
    std::fill(out.mutable_data(), out.mutable_data() + out.size(), std::complex<double>(0.0, 0.0));
    std::complex<double> *op = out.mutable_data();
    const size_t n_reg = reg_vals.size();
    py::gil_scoped_release release;
    mw::graded::point_moments(G, n_reg, ground_z, k, obs.data(), t_obs.data(), sl.data(), sr.data(), t_src.data(), Iv,
                              Jv, Qv, d1, op, nullptr, cancel_flag);
    return out;
}

static std::vector<py::array_t<uint8_t>> remainder_point_nodes(darr obs, darr sl, darr sr, iarr I, iarr J, iarr Q,
                                                               double ground_z, double r1_max, double r_break,
                                                               double th_split, double r_near, darr reg_r0,
                                                               darr reg_dr, darr reg_th0, darr reg_dth,
                                                               std::vector<cdarr> reg_vals) {
    check_pairs(obs, sl, sr, I, J, Q);
    const somm_proj::GridView G = somm_proj::build_grid_view(r1_max, r_break, th_split, r_near,
                                                             reg_r0.unchecked<1>(), reg_dr.unchecked<1>(),
                                                             reg_th0.unchecked<1>(), reg_dth.unchecked<1>(), reg_vals);
    const size_t n_reg = reg_vals.size();
    somm_proj::NodeMarks marks;
    marks.n_reg = n_reg;
    std::vector<py::array_t<uint8_t>> masks;
    for (size_t r = 0; r < n_reg; r++) {
        py::array_t<uint8_t> a({G.nR[r], G.nTh[r]});
        std::fill(a.mutable_data(), a.mutable_data() + G.nR[r] * G.nTh[r], uint8_t(0));
        marks.m[r] = a.mutable_data();
        marks.nR[r] = static_cast<std::ptrdiff_t>(G.nR[r]);
        marks.nTh[r] = static_cast<std::ptrdiff_t>(G.nTh[r]);
        masks.push_back(a);
    }
    const std::vector<int64_t> Iv = ivec(I), Jv = ivec(J), Qv = ivec(Q);
    {
        py::gil_scoped_release release;
        // the tangents do not enter a read's address
        mw::graded::point_moments(G, n_reg, ground_z, 0.0, obs.data(), obs.data(), sl.data(), sr.data(), sl.data(),
                                  Iv, Jv, Qv, 1, nullptr, &marks, 0);
    }
    return masks;
}

}  // namespace somm_pairs

void register_somm_pairs(py::module_ &m) {
    m.def("remainder_point_pairs", &somm_pairs::remainder_point_pairs,
          "momwire#2298: the remainder's raised (observer point, source segment) "
          "pairs (I, J, Q), sorted by I then J: `mw::graded::point_pairs`.",
          py::arg("obs"), py::arg("obs_seg"), py::arg("sl"), py::arg("sr"), py::arg("ground_z"),
          py::arg("base"));
    m.def("remainder_point_moments", &somm_pairs::remainder_point_moments,
          "momwire#2298: the listed pairs' source moments (n, d1): graded panels "
          "at Q >= MIN_Q, the keyed Gauss rule otherwise (`mw::graded::point_moments`). "
          "Grid as in remainder_field_proj_batch.",
          py::arg("obs"), py::arg("t_obs"), py::arg("sl"), py::arg("sr"), py::arg("t_src"), py::arg("I"),
          py::arg("J"), py::arg("Q"), py::arg("d1"), py::arg("ground_z"), py::arg("k"), py::arg("r1_max"),
          py::arg("r_break"), py::arg("th_split"), py::arg("r_near"), py::arg("reg_r0"), py::arg("reg_dr"),
          py::arg("reg_th0"), py::arg("reg_dth"), py::arg("reg_vals"), py::arg("far"),
          py::arg("cancel_flag") = 0);
    m.def("remainder_point_nodes", &somm_pairs::remainder_point_nodes,
          "momwire#2298: the lazy grids' census of remainder_point_moments: a "
          "(n_r, n_th) uint8 mask per region. The grid without `far`.",
          py::arg("obs"), py::arg("sl"), py::arg("sr"), py::arg("I"), py::arg("J"), py::arg("Q"),
          py::arg("ground_z"), py::arg("r1_max"), py::arg("r_break"), py::arg("th_split"), py::arg("r_near"),
          py::arg("reg_r0"), py::arg("reg_dr"), py::arg("reg_th0"), py::arg("reg_dth"), py::arg("reg_vals"));
    m.def("remainder_field_proj_owned", &somm_pairs::remainder_field_proj_owned,
          "Sommerfeld smooth-remainder t_m.F(r_m, r_n).t_n at listed pairs: "
          "entry n pairs src[n] with obs[owner[n]] (momwire#1201's graded "
          "rule). Same per-pair arithmetic as remainder_field_proj_batch; "
          "OpenMP over sources. Returns (S,) complex.",
          py::arg("obs"), py::arg("t_obs"), py::arg("src"), py::arg("t_src"),
          py::arg("owner"), py::arg("ground_z"), py::arg("k"),
          py::arg("r1_max"), py::arg("r_break"), py::arg("th_split"),
          py::arg("r_near"), py::arg("reg_r0"), py::arg("reg_dr"),
          py::arg("reg_th0"), py::arg("reg_dth"), py::arg("reg_vals"),
          py::arg("far"), py::arg("cancel_flag") = 0);
    m.def("remainder_graded_inner", &somm_pairs::remainder_graded_inner,
          "momwire#1201's graded source-side moments: per observer node m, "
          "sum over its source panels [ptr[m], ptr[m+1]) of the Gauss rule "
          "(xg, wg) of w*len*F(obs[m], a0[m]+t*dvec[m])*(len*t)^P, P < d1. "
          "OpenMP over observer nodes; returns (M, d1) complex. Grid as in "
          "remainder_field_proj_batch.",
          py::arg("obs"), py::arg("t_obs"), py::arg("a0"), py::arg("dvec"),
          py::arg("t_src"), py::arg("len"), py::arg("ptr"), py::arg("p0"),
          py::arg("p1"), py::arg("xg"), py::arg("wg"), py::arg("d1"),
          py::arg("ground_z"), py::arg("k"), py::arg("r1_max"),
          py::arg("r_break"), py::arg("th_split"), py::arg("r_near"),
          py::arg("reg_r0"), py::arg("reg_dr"), py::arg("reg_th0"),
          py::arg("reg_dth"), py::arg("reg_vals"), py::arg("far"),
          py::arg("cancel_flag") = 0);
}
