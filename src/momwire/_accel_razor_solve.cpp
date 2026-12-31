#include "_accel_common.h"
#include "_mw_binding.h"
#include "_nec5_razor_seam_core.h"
#include "_nec5_bspline_seam_core.h"
#include "_bspline_front_core.h"
#include "_bspline_fill_core.h"
#include "_exact_kernel_coaxial_core.h"
#include "_exact_kernel_point_core.h"
#include "_bspline_crossing_core.h"
#include "_razor_buried_core.h"
#include "_razor_crossing_core.h"
#include "_somm_below_grid_core.h"
#include "_somm_below_fill_core.h"
#include "_razor_front_core.h"
#include "_razor_solve_core.h"
#include "_near_interface_eval.h"

#include <chrono>
#include <mutex>
#include <optional>

// The binding half of `_razor_solve_core.cpp`: `RazorSolveContext`, a Python
// handle on one `mw::razor::SolveContext` (its buffer pool and counters).
//
// LAPACK comes from SciPy itself. `scipy.linalg.cython_lapack` exports every
// routine as a PyCapsule holding the C function pointer of the Fortran
// symbol in SciPy's bundled OpenBLAS -- the library `scipy.linalg.lu_factor`
// and `lu_solve` reach through their f2py wrappers. The pointers are read
// here, once, and handed to the core as plain function pointers: the core
// stays Python-free and the factorisation is the same routine on the same
// library as the Python route's.

using mw::binding::flat;
using mw::binding::in;
using cd = std::complex<double>;
using cdarr = py::array_t<cd, py::array::c_style | py::array::forcecast>;
using darr = py::array_t<double, py::array::c_style | py::array::forcecast>;
using iarr = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;
using barr = py::array_t<bool, py::array::c_style | py::array::forcecast>;

namespace {

void *capsule_pointer(const py::dict &capi, const char *name) {
    py::object cap = capi[name];
    PyObject *p = cap.ptr();
    if (!PyCapsule_CheckExact(p))
        throw std::runtime_error(std::string("cython_lapack.") + name + " is not a capsule");
    void *fn = PyCapsule_GetPointer(p, PyCapsule_GetName(p));
    if (fn == nullptr) throw py::error_already_set();
    return fn;
}

// momwire#1517 step 1: SciPy's symmetric pair, for bs2's KCL
// Schur solve (`scipy.linalg.solve`'s structure detection).
const mw::bspline::SymLapack &scipy_sym_lapack() {
    static mw::bspline::SymLapack lp;
    if (lp.sytrf == nullptr) {
        py::dict capi = py::module_::import("scipy.linalg.cython_lapack").attr("__pyx_capi__");
        lp.sytrf = reinterpret_cast<mw::bspline::zsytrf_fn>(capsule_pointer(capi, "zsytrf"));
        lp.sytrs = reinterpret_cast<mw::bspline::zsytrs_fn>(capsule_pointer(capi, "zsytrs"));
    }
    return lp;
}

const mw::razor::Lapack &scipy_lapack() {
    static mw::razor::Lapack lp;
    if (lp.getrf == nullptr) {
        py::dict capi = py::module_::import("scipy.linalg.cython_lapack").attr("__pyx_capi__");
        lp.getrf = reinterpret_cast<mw::razor::zgetrf_fn>(capsule_pointer(capi, "zgetrf"));
        lp.getrs = reinterpret_cast<mw::razor::zgetrs_fn>(capsule_pointer(capi, "zgetrs"));
    }
    return lp;
}

struct Held {
    // Keeps every converted array alive for the call's duration.
    std::vector<py::object> keep;
    template <class A>
    A hold(A a) {
        keep.push_back(a);
        return a;
    }
};

mw::razor::SourceSet source_set(Held &h, const py::tuple &t) {
    // (seg_p0, seg_t, group_j, a_ek, td_a, td_b)
    if (t.size() != 6) throw std::invalid_argument("razor_solve: a source set has 6 arrays");
    mw::razor::SourceSet s;
    s.seg_p0 = in<double, 2>(h.hold(t[0].cast<darr>()));
    s.seg_t = in<double, 2>(h.hold(t[1].cast<darr>()));
    s.group_j = flat(h.hold(t[2].cast<iarr>()));
    s.a_ek = flat(h.hold(t[3].cast<darr>()));
    s.td_a = in<double, 2>(h.hold(t[4].cast<darr>()));
    s.td_b = in<double, 2>(h.hold(t[5].cast<darr>()));
    return s;
}

py::tuple port_solution(mw::razor::SolveContext &ctx, darr cent, iarr group_i, darr b_obs,
                        darr seg_h, darr a, darr xg, darr wg, iarr s_a, iarr s_b,
                        darr h_a, darr h_b, darr q_a, darr q_b, barr fall_a,
                        barr fall_b, darr tans, darr wts, iarr grounded, double k,
                        double c_a_imag, double c_phi_imag, py::tuple real,
                        py::object image, ptrdiff_t window_rows, cdarr rhs,
                        uintptr_t cancel_flag, bool want_z) {
    Held h;
    mw::razor::SolveInputs inp;
    inp.cent = in<double, 2>(cent);
    inp.group_i = flat(group_i);
    inp.b_obs = flat(b_obs);
    inp.seg_h = in<double, 1>(seg_h);
    inp.a = in<double, 1>(a);
    inp.xg = in<double, 1>(xg);
    inp.wg = in<double, 1>(wg);
    inp.s_a = in<int64_t, 1>(s_a);
    inp.s_b = in<int64_t, 1>(s_b);
    inp.h_a = in<double, 1>(h_a);
    inp.h_b = in<double, 1>(h_b);
    inp.q_a = in<double, 1>(q_a);
    inp.q_b = in<double, 1>(q_b);
    inp.fall_a = in<bool, 1>(fall_a);
    inp.fall_b = in<bool, 1>(fall_b);
    inp.tans = in<double, 2>(tans);
    inp.wts = in<double, 1>(wts);
    inp.grounded = flat(grounded);
    inp.n_path = 2;
    inp.k = k;
    inp.c_a_imag = c_a_imag;
    inp.c_phi_imag = c_phi_imag;
    inp.real = source_set(h, real);
    inp.has_image = !image.is_none();
    if (inp.has_image) inp.image = source_set(h, image.cast<py::tuple>());
    inp.window_rows = window_rows;
    inp.cancel_flag = cancel_flag;

    const ptrdiff_t n = s_a.shape(0);
    if (rhs.ndim() != 2 || rhs.shape(0) != n)
        throw std::invalid_argument("razor_solve: rhs must be (n_basis, n_rhs)");
    const ptrdiff_t m = rhs.shape(1);
    const mw::razor::Lapack &lp = scipy_lapack();
    // X starts as the right-hand side, column-major, and getrs overwrites it
    // (`lu_solve`'s F-ordered copy of b).
    py::array_t<cd, py::array::f_style> X({n, m});
    {
        auto src = rhs.unchecked<2>();
        cd *x = X.mutable_data();
        for (ptrdiff_t j = 0; j < m; j++)
            for (ptrdiff_t i = 0; i < n; i++) x[j * n + i] = src(i, j);
    }
    py::object Z = py::none();
    int info = 0;
    {
        py::gil_scoped_release release;
        ctx.fill(inp);
    }
    if (want_z) {
        py::array_t<cd, py::array::f_style> Zc({n, n});
        std::copy(ctx.z(), ctx.z() + n * n, Zc.mutable_data());
        Z = Zc;
    }
    {
        cd *x = X.mutable_data();
        py::gil_scoped_release release;
        info = ctx.lu_solve(lp, x, static_cast<int>(m));
    }
    return py::make_tuple(X, info, Z);
}

py::dict counters(const mw::razor::SolveContext &ctx) {
    const auto &c = ctx.counters;
    py::dict d;
    d["solves"] = c.solves;
    d["windows"] = c.windows;
    d["image_windows"] = c.image_windows;
    d["compose_windows"] = c.compose_windows;
    d["seg_moments_calls"] = c.seg_moments_calls;
    d["assemble_t1_calls"] = c.assemble_t1_calls;
    d["t2_rows_calls"] = c.t2_rows_calls;
    d["lu_calls"] = c.lu_calls;
    d["pool_grows"] = c.pool_grows;
    d["fill_seconds"] = c.fill_seconds;
    d["lu_seconds"] = c.lu_seconds;
    d["reuse_fills"] = c.reuse_fills;
    d["reuse_declined"] = c.reuse_declined;
    d["reuse_windows"] = c.reuse_windows;
    d["reuse_q_windows"] = c.reuse_q_windows;
    d["reuse_q_declined"] = c.reuse_q_declined;
    d["reuse_row_windows"] = c.reuse_row_windows;
    d["reuse_verify_worst"] = c.reuse_verify_worst;
    d["reuse_seconds"] = c.reuse_seconds;
    return d;
}

// ---------------------------------------------------------------------------
// Fill-pair reuse (momwire#1971, `_razor_pair_reuse_core.h`) for the Python
// route: the plan over the arrays `_FusedMoments` tokens hold, the class
// values per k, and the windows' gathers -- the same core the solve core
// runs.

struct ReusePlanHandle {
    std::shared_ptr<const mw::razor::reuse::Plan> plan;
    bool built = false;  // this call's census built the plan (momwire#2016)
    darr cent, b_obs, seg_h, a, p0[2], t[2], a_ek[2];
    iarr group_i, group_j[2];
    bool has_image = false, remainder = false, cost_rule = false;
    double ground_z = 0.0;

    mw::razor::reuse::Geometry geometry() const {
        mw::razor::reuse::Geometry g;
        g.cent = in<double, 2>(cent);
        g.group_i = in<int64_t, 1>(group_i);
        g.b_obs = in<double, 1>(b_obs);
        g.seg_h = in<double, 1>(seg_h);
        g.a = in<double, 1>(a);
        for (int b = 0; b < (has_image ? 2 : 1); b++) {
            g.p0[b] = in<double, 2>(p0[b]);
            g.t[b] = in<double, 2>(t[b]);
            g.group_j[b] = in<int64_t, 1>(group_j[b]);
            g.a_ek[b] = in<double, 1>(a_ek[b]);
        }
        g.has_image = has_image;
        g.remainder = remainder;
        g.ground_z = ground_z;
        g.cost_rule = cost_rule;
        return g;
    }
};

using ReuseValues = mw::razor::reuse::Values;

ReusePlanHandle reuse_plan(darr cent, iarr group_i, darr b_obs, darr seg_h, darr a, py::tuple real,
                           py::object image, bool remainder, double ground_z, bool cost_rule) {
    ReusePlanHandle h;
    h.cost_rule = cost_rule;
    h.cent = cent;
    h.group_i = group_i;
    h.b_obs = b_obs;
    h.seg_h = seg_h;
    h.a = a;
    auto take = [&](int b, py::tuple src) {
        if (src.size() != 4) throw std::invalid_argument("a source set is (seg_p0, seg_t, group_j, a_ek)");
        h.p0[b] = src[0].cast<darr>();
        h.t[b] = src[1].cast<darr>();
        h.group_j[b] = src[2].cast<iarr>();
        h.a_ek[b] = src[3].cast<darr>();
    };
    take(0, real);
    h.has_image = !image.is_none();
    if (h.has_image) take(1, image.cast<py::tuple>());
    h.remainder = remainder;
    h.ground_z = ground_z;
    const mw::razor::reuse::Geometry g = h.geometry();
    {
        py::gil_scoped_release release;
        h.plan = mw::razor::reuse::plan_for(g, &h.built);
    }
    return h;
}

// A plan as the fill report holds it (momwire#2016): weakly, so that a report
// never keeps a plan alive past the process's cache.
struct ReusePlanRef {
    std::weak_ptr<const mw::razor::reuse::Plan> plan;
};

// The wire map of a plan still held, or None when the cache has dropped it.
py::object reuse_wire_map(const ReusePlanRef &r, py::array_t<int32_t, py::array::c_style | py::array::forcecast> wire_of_seg,
                          int64_t n_wires) {
    const std::shared_ptr<const mw::razor::reuse::Plan> p = r.plan.lock();
    if (!p) return py::none();
    const int64_t n_seg = mw::razor::reuse::n_segs(*p);
    if (wire_of_seg.size() != n_seg) throw std::invalid_argument("razor pair_reuse: one wire per segment");
    if (n_wires < 1) throw std::invalid_argument("razor pair_reuse: n_wires must be positive");
    const int32_t *w = wire_of_seg.data();
    for (int64_t s = 0; s < n_seg; s++)
        if (w[s] < 0 || w[s] >= n_wires) throw std::invalid_argument("razor pair_reuse: wire out of range");
    py::array_t<int64_t> out({static_cast<py::ssize_t>(3), static_cast<py::ssize_t>(n_wires),
                              static_cast<py::ssize_t>(n_wires), static_cast<py::ssize_t>(3)});
    int64_t *o = out.mutable_data();
    {
        py::gil_scoped_release release;
        // momwire#2144: a reader asking per solver of one sweep reads one plan
        static mw::pair_reuse::WireMemo memo;
        const int64_t n_out = static_cast<int64_t>(out.size());
        if (!memo.find(p, w, n_seg, w, n_seg, n_wires, o, n_out)) {
            mw::razor::reuse::wire_map(*p, w, n_wires, o);
            memo.keep(p, w, n_seg, w, n_seg, n_wires, o, n_out);
        }
    }
    return out;
}

py::dict plan_stats(const mw::razor::reuse::Plan &p) {
    namespace rr = mw::razor::reuse;
    const mw::pair_reuse::FamilyPlan &d = p.fam[rr::DIRECT];
    const mw::pair_reuse::FamilyPlan *q = rr::has_remainder(p) ? &p.fam[rr::REMAINDER] : nullptr;
    py::dict out;
    out["n_seg"] = rr::n_segs(p);
    out["pairs"] = d.pairs;
    out["near_pairs"] = d.near;
    out["classes"] = d.classes;
    out["rep_evals"] = d.rep_evals;
    out["groups"] = d.groups.size();
    out["q_pairs"] = q ? q->pairs : int64_t(0);
    out["q_classes"] = q ? q->classes : int64_t(0);
    out["q_rep_evals"] = q ? q->rep_evals : int64_t(0);
    out["q_groups"] = q ? q->groups.size() : size_t(0);
    out["census_seconds"] = p.census_seconds;
    out["nbytes"] = p.nbytes();
    out["budget_bytes"] = p.budget_bytes;
    out["census_peak_bytes"] = p.census_peak_bytes;
    out["declined"] = p.declined.empty() ? py::object(py::none()) : py::object(py::str(p.declined));
    out["has_image"] = rr::has_image(p);
    out["remainder"] = q != nullptr;
    out["dcls_block"] = py::make_tuple(d.cls_block[0], d.cls_block[1]);
    out["dnear_block"] = py::make_tuple(d.near_block[0], d.near_block[1]);
    out["devals_block"] = py::make_tuple(d.evals_block[0], d.evals_block[1]);
    return out;
}

py::dict reuse_stats(const ReusePlanHandle &h) { return plan_stats(*h.plan); }

std::shared_ptr<ReuseValues> reuse_values(const ReusePlanHandle &h, double k, darr xg, darr wg,
                                          uintptr_t cancel_flag) {
    auto v = std::make_shared<ReuseValues>();
    const mw::razor::reuse::Geometry g = h.geometry();
    {
        py::gil_scoped_release release;
        mw::razor::reuse::eval_direct(*h.plan, g, in<double, 1>(xg), in<double, 1>(wg), k, cancel_flag,
                                      *v);
    }
    return v;
}

py::list reuse_q_groups(const ReusePlanHandle &h) {
    py::list out;
    if (!mw::razor::reuse::has_remainder(*h.plan)) return out;
    for (const auto &G : h.plan->fam[mw::razor::reuse::REMAINDER].groups) {
        std::vector<int64_t> o(G.obs.begin(), G.obs.end()), s(G.src.begin(), G.src.end());
        out.append(py::make_tuple(py::array_t<int64_t>(static_cast<py::ssize_t>(o.size()), o.data()),
                                  py::array_t<int64_t>(static_cast<py::ssize_t>(s.size()), s.data())));
    }
    return out;
}

void reuse_store_q(const ReusePlanHandle &h, ReuseValues &v, size_t group, cdarr mom) {
    if (!mw::razor::reuse::has_remainder(*h.plan) ||
        group >= h.plan->fam[mw::razor::reuse::REMAINDER].groups.size())
        throw std::invalid_argument("razor pair_reuse: no such group");
    const auto &G = h.plan->fam[mw::razor::reuse::REMAINDER].groups[group];
    if (mom.ndim() != 3 || static_cast<size_t>(mom.shape(0)) != G.obs.size() ||
        static_cast<size_t>(mom.shape(1)) != G.src.size() || mom.shape(2) != 2)
        throw std::invalid_argument("razor pair_reuse: a group's moments are (n_obs, n_src, 2)");
    mw::razor::reuse::store_remainder(*h.plan, group, mom.data(), v);
}

py::tuple reuse_gather(const ReusePlanHandle &h, const ReuseValues &v, int block, iarr need) {
    const ptrdiff_t n = need.size(), ns = static_cast<ptrdiff_t>(mw::razor::reuse::n_segs(*h.plan));
    cdarr m0({n, ns}), m1({n, ns});
    cd *p0 = m0.mutable_data(), *p1 = m1.mutable_data();
    const int64_t *nd = need.data();
    {
        py::gil_scoped_release release;
        mw::razor::reuse::gather_direct(*h.plan, block, nd, n, in<double, 1>(h.seg_h), v, p0, p1);
    }
    return py::make_tuple(m0, m1);
}

// momwire#2144: rows [lo, hi) of one block's finished entries into `out`, a
// row window of Z or the window's own array, written in place through its
// strides (taken as it is: an array_t would answer a column-major window
// with a C-contiguous copy). `weighted` is the composing ground's image: its
// tables replace `tans`, `td_a`, `td_b`.
void reuse_assemble_rows(const ReusePlanHandle &h, const ReuseValues &v, int block,
                         ptrdiff_t lo, ptrdiff_t hi, py::array out, iarr s_a, iarr s_b,
                         darr h_a, darr h_b, darr q_a, darr q_b, barr fall_a, barr fall_b,
                         darr wts, iarr grounded, double c_a_imag, double c_phi_imag,
                         py::object tans, py::object td_a, py::object td_b,
                         py::object obs_tans, py::object src_t, py::object sig_a,
                         py::object sig_b, py::object c2) {
    if (!py::isinstance<py::array_t<cd>>(out) || out.ndim() != 2 || !out.writeable())
        throw std::invalid_argument("razor pair_reuse: out must be a writeable 2-D complex128 array");
    const ptrdiff_t shp[2] = {out.shape(0), out.shape(1)};
    const ptrdiff_t st[2] = {out.strides(0), out.strides(1)};
    const mw::view<cd, 2> o(static_cast<cd *>(out.mutable_data()), shp, st);
    mw::razor::reuse::RowTables t;
    t.s_a = in<int64_t, 1>(s_a);
    t.s_b = in<int64_t, 1>(s_b);
    t.h_a = in<double, 1>(h_a);
    t.h_b = in<double, 1>(h_b);
    t.q_a = in<double, 1>(q_a);
    t.q_b = in<double, 1>(q_b);
    t.fall_a = in<bool, 1>(fall_a);
    t.fall_b = in<bool, 1>(fall_b);
    t.wts = in<double, 1>(wts);
    t.grounded = in<int64_t, 1>(grounded);
    t.c_a_imag = c_a_imag;
    t.c_phi_imag = c_phi_imag;
    // Held here so the views below outlive the call's conversions.
    darr ta, tda, tdb, ot, stt, sga, sgb;
    t.weighted = !obs_tans.is_none();
    if (t.weighted) {
        ot = obs_tans.cast<darr>();
        stt = src_t.cast<darr>();
        sga = sig_a.cast<darr>();
        sgb = sig_b.cast<darr>();
        t.obs_tans = in<double, 2>(ot);
        t.src_t = in<double, 2>(stt);
        t.sig_a = in<double, 1>(sga);
        t.sig_b = in<double, 1>(sgb);
        t.c2 = c2.cast<cd>();
    } else {
        ta = tans.cast<darr>();
        tda = td_a.cast<darr>();
        tdb = td_b.cast<darr>();
        t.tans = in<double, 2>(ta);
        t.td_a = in<double, 2>(tda);
        t.td_b = in<double, 2>(tdb);
    }
    py::gil_scoped_release release;
    mw::razor::reuse::assemble_rows(*h.plan, v, block, lo, hi, t, in<double, 1>(h.seg_h), o);
}

cdarr reuse_gather_q(const ReusePlanHandle &h, const ReuseValues &v, iarr seg, darr sign) {
    const ptrdiff_t m = seg.size(), ns = static_cast<ptrdiff_t>(mw::razor::reuse::n_segs(*h.plan));
    if (sign.size() != m) throw std::invalid_argument("razor pair_reuse: one sign per row");
    cdarr out({m, ns, static_cast<ptrdiff_t>(2)});
    cd *o = out.mutable_data();
    const int64_t *sg = seg.data();
    const double *sn = sign.data();
    {
        py::gil_scoped_release release;
        mw::razor::reuse::gather_remainder(*h.plan, sg, sn, m, in<double, 1>(h.seg_h), v, o);
    }
    return out;
}

// ---------------------------------------------------------------------------
// The front half (`_razor_front_core.h`): RazorSolver's own constructor
// arguments in, geometry -> prepared tables -> port columns -> fill -> LU in
// C++, the solved coefficients out.

// The arguments did not convert the way the constructor reads them: the
// Python front half answers (and refuses in its own words).
struct Malformed {};

bool is_sequence(const py::handle &h) {
    return py::isinstance<py::list>(h) || py::isinstance<py::tuple>(h) ||
           (py::isinstance<py::array>(h) && py::reinterpret_borrow<py::array>(h).ndim() >= 1);
}

// An integer as the constructor's `int(v)` / range checks read it: Python
// and numpy integers only (a float index is the Python front half's).
int64_t as_index(const py::handle &h) {
    if (py::isinstance<py::bool_>(h)) throw Malformed{};
    py::object idx = py::reinterpret_borrow<py::object>(h);
    if (PyIndex_Check(idx.ptr()) == 0) throw Malformed{};
    return py::int_(idx).cast<int64_t>();
}

// `int(v)` of a segment count, which truncates a float like the
// constructor's `[int(v) for v in npe]`.
int64_t as_count(const py::handle &h) {
    PyObject *o = PyNumber_Long(h.ptr());
    if (o == nullptr) {
        PyErr_Clear();
        throw Malformed{};
    }
    py::int_ v = py::reinterpret_steal<py::int_>(o);
    return v.cast<int64_t>();
}

double as_float(const py::handle &h) {
    PyObject *o = PyNumber_Float(h.ptr());
    if (o == nullptr) {
        PyErr_Clear();
        throw Malformed{};
    }
    return py::reinterpret_steal<py::float_>(o).cast<double>();
}

std::complex<double> as_complex(const py::handle &h) {
    py::object c = py::module_::import("builtins").attr("complex");
    try {
        return c(h).cast<std::complex<double>>();
    } catch (py::error_already_set &) {
        throw Malformed{};
    }
}

mw::razor::End as_end(const py::handle &h) {
    if (!py::isinstance<py::str>(h)) throw Malformed{};
    const std::string e = h.cast<std::string>();
    if (e == "start") return mw::razor::End::start;
    if (e == "end") return mw::razor::End::end;
    throw Malformed{};
}

// RazorSolver's keyword arguments (the subset the front half reads) ->
// FrontInputs, as `__init__` reads each one.
mw::razor::FrontInputs front_inputs(const py::dict &kw) {
    using namespace mw::razor;
    FrontInputs in;
    auto get = [&](const char *k) -> py::object {
        return kw.contains(k) ? py::reinterpret_borrow<py::object>(kw[k]) : py::none();
    };
    py::object wires = get("wires");
    if (!wires.is_none()) {
        for (py::handle w : wires) {
            py::array_t<double, py::array::c_style | py::array::forcecast> a;
            try {
                a = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(w);
            } catch (py::error_already_set &) {
                throw Malformed{};
            }
            if (!a || a.ndim() != 2 || a.shape(1) != 3) throw Malformed{};
            const double *d = a.data();
            in.points.insert(in.points.end(), d, d + a.size());
            in.wire_points.push_back(a.shape(0));
        }
    }
    py::object npe = get("n_per_edge_per_wire");
    if (!npe.is_none()) {
        in.counts_given = true;
        for (py::handle e : npe) {
            EdgeCounts ec;
            if (e.is_none()) {
                ec.kind = EdgeCounts::none;
            } else if (is_sequence(e)) {
                ec.kind = EdgeCounts::list;
                for (py::handle v : e) ec.v.push_back(as_count(v));
            } else {
                ec.kind = EdgeCounts::scalar;
                ec.v.push_back(as_count(e));
            }
            in.counts.push_back(ec);
        }
    }
    if (kw.contains("nsegs")) in.nsegs = as_count(kw["nsegs"]);
    {
        py::object r = kw.contains("wire_radius") ? get("wire_radius") : py::float_(0.0005);
        py::array_t<double, py::array::c_style | py::array::forcecast> a;
        try {
            a = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(r);
        } catch (py::error_already_set &) {
            throw Malformed{};
        }
        if (!a) throw Malformed{};
        for (ptrdiff_t k = 0; k < a.ndim(); k++) in.radius_shape.push_back(a.shape(k));
        in.radius.assign(a.data(), a.data() + a.size());
    }
    py::object feeds = get("feeds");
    if (feeds.is_none()) {
        in.feeds_given = false;
        in.feed_wire_index = kw.contains("feed_wire_index") ? as_index(kw["feed_wire_index"]) : 0;
        py::object arc = get("feed_arclength");
        in.feed_midpoint = arc.is_none();
        if (!arc.is_none()) in.feed_arclength = as_float(arc);
    } else {
        for (py::handle f : feeds) {
            if (!is_sequence(f) || py::len(f) != 3) throw Malformed{};
            py::sequence t = py::reinterpret_borrow<py::sequence>(f);
            FeedSpec fs;
            fs.wire = as_index(t[0]);
            py::object arc = t[1];
            fs.midpoint = arc.is_none();
            if (!arc.is_none()) fs.arc = as_float(arc);
            fs.volts = as_complex(t[2]);
            in.feeds.push_back(fs);
        }
    }
    py::object gaps = get("node_gaps");
    if (!gaps.is_none()) {
        for (py::handle g : gaps) {
            if (!is_sequence(g) || py::len(g) != 3) throw Malformed{};
            py::sequence t = py::reinterpret_borrow<py::sequence>(g);
            NodeGapSpec ns;
            ns.wire = as_index(t[0]);
            ns.end = as_end(t[1]);
            ns.volts = as_complex(t[2]);
            in.node_gaps.push_back(ns);
        }
    }
    py::object gz = get("ground_z");
    in.has_ground = !gz.is_none();
    if (in.has_ground) in.ground_z = as_float(gz);
    py::object geps = get("ground_eps");
    if (!geps.is_none()) {
        // `(eps_r, sigma)` only: a complex eps~ is not the seam's spelling.
        if (!is_sequence(geps) || py::len(geps) != 2) throw Malformed{};
        py::sequence t = py::reinterpret_borrow<py::sequence>(geps);
        in.ground_eps_given = true;
        in.ground_eps_r = as_float(t[0]);
        in.ground_sigma = as_float(t[1]);
    }
    py::object gmodel = get("ground_model");
    if (!gmodel.is_none()) {
        if (!py::isinstance<py::str>(gmodel)) throw Malformed{};
        const std::string m = gmodel.cast<std::string>();
        if (m != "refl-coef" && m != "sommerfeld") throw Malformed{};
        in.ground_sommerfeld = m == "sommerfeld";
    }
    in.wavelength = kw.contains("wavelength") ? as_float(kw["wavelength"]) : 22.0;
    in.extended_kernel = kw.contains("extended_kernel") && py::bool_(get("extended_kernel"));
    // The wire loading (`_solver_for`'s): an LD 5 conductivity per piece (NaN
    // where none) and LD 2 / 3 `DistributedRLC`s (or None).
    py::object cond = get("wire_conductivity");
    if (!cond.is_none()) {
        in.loading.has_conductivity = true;
        for (py::handle v : cond) in.loading.conductivity.push_back(v.cast<double>());
    }
    py::object rlc = get("distributed_rlc");
    if (!rlc.is_none()) {
        in.loading.has_rlc = true;
        for (py::handle v : rlc) {
            mw::razor::WireRLC e;
            if (!v.is_none()) {
                const std::string kind = v.attr("kind").cast<std::string>();
                e.kind = kind == "series" ? mw::razor::WireRLC::series : mw::razor::WireRLC::parallel;
                e.r = v.attr("r").cast<double>();
                e.l = v.attr("l").cast<double>();
                e.c = v.attr("c").cast<double>();
                e.skin = v.attr("skin").cast<double>();
            }
            in.loading.rlc.push_back(e);
        }
    }
    py::object ek = get("exact_kernel");
    if (py::isinstance<py::str>(ek)) {
        if (ek.cast<std::string>() != "auto") throw Malformed{};
        in.exact_kernel = ExactKernel::automatic;
    } else {
        in.exact_kernel = (!ek.is_none() && py::bool_(ek)) ? ExactKernel::on : ExactKernel::off;
    }
    if (kw.contains("pair_reuse")) in.pair_reuse = kw["pair_reuse"].cast<int>();
    // momwire#1454: the exact kernel's k-series, as the solver resolved it
    // (`RazorSolver._exact_kernel_series_on`).
    if (kw.contains("exact_kernel_series")) in.exact_kernel_series = kw["exact_kernel_series"].cast<bool>();
    py::object skip = get("exact_kernel_auto_skip");
    if (!skip.is_none())
        for (py::handle w : skip) in.exact_auto_skip.push_back(as_count(py::reinterpret_borrow<py::object>(w)));
    py::object nqp = get("n_qp_path");
    in.n_qp_path_given = !nqp.is_none();
    if (in.n_qp_path_given) in.n_qp_path = as_count(nqp);
    if (kw.contains("n_qp_source")) in.n_qp_source = as_count(kw["n_qp_source"]);
    if (kw.contains("n_qp_sommerfeld")) in.n_qp_sommerfeld = as_count(kw["n_qp_sommerfeld"]);
    return in;
}

template <class T>
py::array_t<T> np1(const std::vector<T> &v) {
    py::array_t<T> a(static_cast<ptrdiff_t>(v.size()));
    std::copy(v.begin(), v.end(), a.mutable_data());
    return a;
}

template <class T>
py::array_t<T> np2(const std::vector<T> &v, ptrdiff_t rows, ptrdiff_t cols) {
    py::array_t<T> a({rows, cols});
    std::copy(v.begin(), v.end(), a.mutable_data());
    return a;
}

py::array_t<bool> npb(const mw::razor::BoolArray &b, ptrdiff_t rows, ptrdiff_t cols) {
    py::array_t<bool> a = cols > 0 ? py::array_t<bool>({rows, cols}) : py::array_t<bool>(rows);
    std::copy(b.data(), b.data() + b.n, a.mutable_data());
    return a;
}

py::tuple end_label(const std::pair<int64_t, mw::razor::End> &e) {
    return py::make_tuple(e.first, e.second == mw::razor::End::start ? "start" : "end");
}

// `_build_geometry`'s dict, key for key and type for type.
py::dict geometry_dict(const mw::razor::Front &f) {
    py::dict g;
    py::list per_wire, seg_off, basis_off;
    for (int64_t w = 0; w < f.n_wires; w++) {
        const int64_t a = f.seg_offsets[w] + w, b = f.seg_offsets[w + 1] + w + 1;
        py::array_t<double> arc(b - a);
        std::copy(f.arc_at_knot.begin() + a, f.arc_at_knot.begin() + b, arc.mutable_data());
        py::dict pw;
        pw["arc_at_knot"] = arc;
        pw["n_total"] = f.seg_offsets[w + 1] - f.seg_offsets[w];
        per_wire.append(pw);
    }
    for (int64_t v : f.seg_offsets) seg_off.append(v);
    for (int64_t v : f.basis_offsets) basis_off.append(v);
    py::list junctions;
    for (const auto &jn : f.junctions) {
        py::list ends, bases;
        for (const auto &e : jn.ends) ends.append(end_label(e));
        for (int64_t b : jn.bases) bases.append(b);
        py::dict d;
        d["ends"] = ends;
        d["bases"] = bases;
        d["grounded"] = jn.grounded;
        junctions.append(d);
    }
    g["per_wire"] = per_wire;
    g["seg_offsets"] = seg_off;
    g["basis_offsets"] = basis_off;
    g["n_segs_total"] = f.n_seg;
    g["n_basis_interior"] = f.n_interior;
    g["n_basis_total"] = f.n_basis;
    g["seg_p0"] = np2(f.seg_p0, f.n_seg, 3);
    g["seg_t"] = np2(f.seg_t, f.n_seg, 3);
    g["seg_h"] = np1(f.seg_h);
    g["wing_seg"] = np2(f.wing_seg, f.n_basis, 2);
    g["wing_rise"] = npb(f.wing_rise, f.n_basis, 2);
    g["wing_sigma"] = np2(f.wing_sigma, f.n_basis, 2);
    g["junctions"] = junctions;
    g["grounded_bases"] = np1(f.grounded_bases);
    return g;
}

// Every table the fill reads, and the constructor's normalised state, for
// the byte-for-byte gates against the Python front half.
py::dict front_dict(const mw::razor::Front &f) {
    const ptrdiff_t n = f.n_basis, ns = f.n_seg;
    py::dict d;
    d["s_a"] = np1(f.s_a);
    d["s_b"] = np1(f.s_b);
    d["h_a"] = np1(f.h_a);
    d["h_b"] = np1(f.h_b);
    d["q_a"] = np1(f.q_a);
    d["q_b"] = np1(f.q_b);
    d["cent"] = np2(f.cent, ns, 3);
    d["tans"] = np2(f.tans, 2 * n, 3);
    d["wts"] = np1(f.wts);
    d["td_a"] = np2(f.td_a, 3, n);
    d["td_b"] = np2(f.td_b, 3, n);
    d["fall_a"] = npb(f.fall_a, n, 0);
    d["fall_b"] = npb(f.fall_b, n, 0);
    d["a"] = np1(f.a_col);
    d["group"] = np1(f.group);
    d["a_ek"] = np1(f.a_ek);
    d["b_obs"] = np1(f.b_obs);
    d["xg"] = np1(f.xg);
    d["wg"] = np1(f.wg);
    if (f.has_image) {
        d["img_seg_p0"] = np2(f.img_seg_p0, ns, 3);
        d["img_seg_t"] = np2(f.img_seg_t, ns, 3);
        d["img_td_a"] = np2(f.img_td_a, 3, n);
        d["img_td_b"] = np2(f.img_td_b, 3, n);
    }
    if (f.compose) {
        // The composing ground's per-solve half (momwire#1479 S3).
        d["eps_t"] = py::cast(f.eps_t);
        d["c2"] = py::cast(f.c2);
        d["obs_pts"] = np2(f.obs_pts, 2 * n, 3);
        d["sig_a"] = np1(f.sig_a);
        d["sig_b"] = np1(f.sig_b);
        d["r1_max"] = f.r1_max;
        d["n_qp_rem"] = f.n_qp_rem;
        if (!f.raised_I_.empty()) {
            // momwire#2298: the raised pairs and their moments
            d["raised_I"] = np1(f.raised_I_);
            d["raised_J"] = np1(f.raised_src);
            d["raised_Q"] = np1(f.raised_q);
            d["raised_mom"] = np2(f.raised_mom, static_cast<ptrdiff_t>(f.raised_I_.size()), 2);
        }
    }
    d["window_rows"] = f.window_rows;
    d["k"] = f.k;
    d["c"] = f.c;
    d["c_a_imag"] = f.c_a_imag;
    d["c_phi_imag"] = f.c_phi_imag;
    d["radius_per_wire"] = np1(f.radius_per_wire);
    d["uniform_radius"] = f.uniform_radius ? py::object(py::float_(f.radius_value)) : py::none();
    py::list npe;
    for (const auto &w : f.npe) {
        py::list e;
        for (int64_t c : w) e.append(c);
        npe.append(e);
    }
    d["n_per_edge_per_wire"] = npe;
    py::list feeds, gaps;
    for (const auto &fs : f.feeds)
        feeds.append(py::make_tuple(fs.wire, fs.midpoint ? py::object(py::none())
                                                         : py::object(py::float_(fs.arc)),
                                    fs.volts));
    for (const auto &g : f.node_gaps)
        gaps.append(py::make_tuple(g.wire, g.end == mw::razor::End::start ? "start" : "end",
                                   g.volts));
    d["feeds"] = feeds;
    d["node_gaps"] = gaps;
    d["feed_basis"] = np1(f.feed_basis);
    return d;
}

py::list ties_list(const mw::razor::Front &f) {
    py::list out;
    for (const auto &t : f.ties)
        out.append(py::make_tuple(t.feed, t.wire, t.target, t.lo, t.hi, t.picked));
    return out;
}

// Build the front half from RazorSolver's keyword arguments. Returns
// (decline, front): decline a str naming what is not covered (front None),
// or None with the Front built. FrontError raises as the Python side does.
std::pair<std::string, std::unique_ptr<mw::razor::Front>> build_front(const py::dict &kw,
                                                                     int64_t chunk_elems) {
    mw::razor::FrontInputs in;
    try {
        in = front_inputs(kw);
    } catch (Malformed &) {
        return {"malformed-args", nullptr};
    }
    in.chunk_elems = chunk_elems;
    std::unique_ptr<mw::razor::Front> f(new mw::razor::Front());
    std::string why;
    {
        py::gil_scoped_release release;
        why = f->build(in);
    }
    if (!why.empty()) return {why, nullptr};
    return {"", std::move(f)};
}

// momwire#1512 step 3's gate (`scripts/core_split/buried_z_compare.py`): a
// buried solve's matrix at each stage the C++ fill reaches, from the
// arguments the seam handed RazorSolver.
py::dict razor_buried_stages(py::dict kw, int64_t chunk_elems, std::string below_tables) {
    py::dict out;
    struct Restore {
        ~Restore() { somm_below::set_source(nullptr); }
    } restore;
    // "fill": the table filled in C++ (B5); else a bridge directory.
    if (below_tables == "fill")
        somm_below::set_source(somm_below::fill_source());
    else if (!below_tables.empty())
        somm_below::set_source(somm_below::bridge_source(below_tables));
    mw::razor::FrontInputs in;
    try {
        in = front_inputs(kw);
    } catch (Malformed &) {
        out["route"] = "malformed-args";
        return out;
    }
    in.chunk_elems = chunk_elems;
    mw::razor::Front f;
    std::string why;
    mw::razor::BuriedStages st;
    std::vector<cd> z;
    {
        py::gil_scoped_release release;
        why = f.build(in);
        if ((why.empty() || why == mw::razor::BURIED_FILL_PENDING) &&
            f.buried != mw::razor::Buried::none)
            why = mw::razor::fill_buried(f, z, &st, 0);
    }
    out["route"] = why.empty() ? std::string("filled") : "stopped:" + why;
    const ptrdiff_t n = f.n_basis;
    for (size_t i = 0; i < st.reached.size(); i++) {
        py::array_t<cd, py::array::f_style> a({n, n});
        std::copy(st.z[i].begin(), st.z[i].end(), a.mutable_data());
        out[py::str(st.reached[i])] = a;
    }
    return out;
}

// RazorSolver's opt-in `crossing_cheb` (razor.py `_crossing_cheb_terms`): the
// cross blocks and node charges of the solver's front at wavenumber `k`, from
// the C++ fill's table route alone (`crossing_terms_cheb`), added into Z (n x
// n, complex, Fortran order) in place, so Python's matrix takes the same
// operations, in the same order, as the executable's. The front is built
// from the constructor's arguments (`_cxx_kwargs`) and must be the Python
// fill's: the same segments (`seg_p0`) and wings (`wing_seg`); a sweep's k is
// formed on it. Returns "" when the table's terms were added, else why not --
// "small" for a fill under the size scope (`ni_eval::crossing_cheb_in_scope`),
// "declined" for a deck that declines its table -- with Z untouched, and
// Python fills its own cross terms under its own levers. The one lever the
// table route reads is the column twin's momwire#1860 L1 (`factored_columns`,
// the fill's own, handed in); no other feature reaches it.
// `z_rows` (momwire#2323): a RESTRICTED fill -- per basis row its row of Z,
// -1 for a row the fill does not keep -- into Z of (m, n_basis), any
// strides; every kept row the square fill's, bit for bit
// (`crossing_blocks_cheb`'s `KeptRows`).
std::string razor_crossing_cheb(py::dict kw, double k, py::array Z, py::array_t<double> seg_p0,
                                py::array_t<int64_t> wing_seg, bool factored_columns, int64_t chunk_elems,
                                uintptr_t cancel_flag, py::object z_rows, bool replay) {
    mw::razor::FrontInputs in;
    try {
        in = front_inputs(kw);
    } catch (Malformed &) {
        return "malformed-args";
    }
    in.chunk_elems = chunk_elems;
    mw::razor::Front f;
    std::string why;
    bool refused = false;
    {
        py::gil_scoped_release release;
        // A front the C++ builder refuses (a bundle, say, which the Python
        // fill fills and the solve then refuses or finds singular) is this
        // route's decline, not the fill's error: on by default since
        // 2026-12-09, the table must leave such a fill to its own route.
        try {
            why = f.build(in);
        } catch (const mw::razor::FrontError &) {
            refused = true;
        }
    }
    if (refused) return "front-refused";
    if (!why.empty() && why != mw::razor::BURIED_FILL_PENDING) return why;
    if (f.buried != mw::razor::Buried::crossing && f.buried != mw::razor::Buried::detached) return "not-crossing";
    const ptrdiff_t n = f.n_basis;
    std::vector<char> keep;
    std::vector<int64_t> zrow;
    mw::razor::KeptRows kr;
    if (!z_rows.is_none()) {
        const py::array_t<int64_t> zr = py::cast<py::array_t<int64_t>>(z_rows);
        if (!py::isinstance<py::array_t<cd>>(Z) || Z.ndim() != 2 || Z.shape(1) != n || !Z.writeable() ||
            zr.ndim() != 1 || zr.shape(0) != n)
            return "matrix";
        const int64_t m = Z.shape(0);
        const int64_t s0 = Z.strides(0), s1 = Z.strides(1), sz = static_cast<int64_t>(sizeof(cd));
        if (s0 <= 0 || s1 <= 0 || s0 % sz || s1 % sz) return "matrix";
        zrow.assign(zr.data(), zr.data() + n);
        keep.assign(static_cast<size_t>(n), 0);
        for (ptrdiff_t r = 0; r < n; r++) {
            if (zrow[static_cast<size_t>(r)] < -1 || zrow[static_cast<size_t>(r)] >= m) return "matrix";
            keep[static_cast<size_t>(r)] = zrow[static_cast<size_t>(r)] >= 0;
        }
        kr.keep = &keep;
        kr.zrow = zrow.data();
        kr.ds0 = s0 / sz;
        kr.ds1 = s1 / sz;
        kr.replay = replay;
    } else if (!py::isinstance<py::array_t<cd>>(Z) || Z.ndim() != 2 || Z.shape(0) != n || Z.shape(1) != n ||
               !(Z.flags() & py::array::f_style) || !Z.writeable()) {
        return "matrix";
    }
    const auto p0 = seg_p0.unchecked<2>();
    const auto ws = wing_seg.unchecked<2>();
    if (p0.shape(0) != f.n_seg || p0.shape(1) != 3 || ws.shape(0) != n || ws.shape(1) != 2) return "other-geometry";
    for (ptrdiff_t g = 0; g < f.n_seg; g++)
        for (ptrdiff_t q = 0; q < 3; q++)
            if (p0(g, q) != f.seg_p0[static_cast<size_t>(3 * g + q)]) return "other-geometry";
    for (ptrdiff_t m = 0; m < n; m++)
        for (ptrdiff_t q = 0; q < 2; q++)
            if (ws(m, q) != f.wing_seg[static_cast<size_t>(2 * m + q)]) return "other-geometry";
    cd *z = static_cast<cd *>(Z.mutable_data());
    bool served = false, aborted = false, small = false;
    {
        py::gil_scoped_release release;
        ni_eval::Features lever = ni_eval::active_features();
        lever.factored_columns = factored_columns;
        const ni_eval::ActiveFeatures scope(lever);
        try {
            served = mw::razor::crossing_terms_cheb(f, k, z, cancel_flag, &small, zrow.empty() ? nullptr : &kr);
        } catch (const ni_core::Aborted &) {
            aborted = true;  // the column twin's abort, or the table loops'
        }
    }
    // this module's `AcceleratorAborted`, which `_accel` maps to SolveAborted
    if (aborted) throw AbortedError{};
    if (small) return "small";
    return served ? "" : "declined";
}

// BSplineSolver's opt-in `crossing_cheb` (`_below_interface`'s crossing
// branch, `BuriedFills.crossing_cheb`): bs2's whole crossing serve -- the
// cross blocks and the self completions -- by the C++ serve's table route
// (`crossing_serve_cheb`), folded into Z in place, so Python's matrix takes
// the same operations, in the same order, as the executables'. The serve's
// inputs are the `CrossingContext`'s own arrays (the segments, the basis
// polynomials, the medium, the radii), which are what the C++ fill reads of
// its Geometry and Basis. Z is (n_basis, n_basis) complex, either order.
// Returns "" when served, else why not -- "small" for a serve under the size
// scope (`ni_eval::crossing_cheb_in_scope`), "declined" for a deck that
// declines its table -- with Z untouched, and Python serves its own way. `blas`:
// numpy's ILP64 cblas (dgemm, dgemv, ddot, zgemm, zgemv, zdotu_sub,
// zdotc_sub), as `_aca.numpy_cblas` finds them: the self completions'
// products and the far blocks' ACA call them where numpy does. `cross_keyed` is `CrossingContext.cross_keyed` (`pair_reuse`'s
// keyed cross family); `factored_columns` the fill's momwire#1860 L1. No
// other lever reaches the table route.
// `z_rows` (momwire#2320): a RESTRICTED fill -- per basis row its row of Z,
// -1 for a row the fill does not keep -- into Z of (m, n_basis), any
// strides; every kept row the square serve's, bit for bit. "keyed" for a
// restricted fill under `cross_keyed`, which the table route does not take:
// a class map's representatives depend on what is asked.
std::string bspline_crossing_cheb(py::array Z, darr seg_l, darr seg_r, darr h_per_seg, darr tangents,
                                  iarr seg_offsets, iarr supp_seg, darr polys, int degree, py::tuple medium,
                                  double ground_z, double omega, double mu, double eps, iarr a_idx, iarr b_idx,
                                  double a_wire, double a_above, double a_below, std::vector<double> wire_radius,
                                  std::vector<uintptr_t> blas, bool cross_keyed, bool factored_columns,
                                  uintptr_t cancel_flag, py::object z_rows, bool detached, py::object near_factor) {
    if (degree < 1 || supp_seg.ndim() != 2 || supp_seg.shape(1) != degree + 1 || polys.ndim() != 3 ||
        polys.shape(0) != supp_seg.shape(0) || polys.shape(1) != degree + 1 || polys.shape(2) != degree + 1)
        return "basis";
    const int64_t n = supp_seg.shape(0);
    std::vector<char> keep;
    std::vector<int64_t> zrow;
    int64_t ds0, ds1;
    if (!z_rows.is_none()) {
        if (cross_keyed) return "keyed";
        const iarr zr = py::cast<iarr>(z_rows);
        if (!py::isinstance<py::array_t<cd>>(Z) || Z.ndim() != 2 || Z.shape(1) != n || !Z.writeable() ||
            zr.ndim() != 1 || zr.shape(0) != n)
            return "matrix";
        const int64_t m = Z.shape(0);
        const int64_t s0 = Z.strides(0), s1 = Z.strides(1), sz = static_cast<int64_t>(sizeof(cd));
        if (s0 <= 0 || s1 <= 0 || s0 % sz || s1 % sz) return "matrix";
        ds0 = s0 / sz;
        ds1 = s1 / sz;
        zrow.assign(zr.data(), zr.data() + n);
        keep.assign(static_cast<size_t>(n), 0);
        for (int64_t r = 0; r < n; r++) {
            if (zrow[static_cast<size_t>(r)] < -1 || zrow[static_cast<size_t>(r)] >= m) return "matrix";
            keep[static_cast<size_t>(r)] = zrow[static_cast<size_t>(r)] >= 0;
        }
    } else if (!py::isinstance<py::array_t<cd>>(Z) || Z.ndim() != 2 || Z.shape(0) != n || Z.shape(1) != n ||
               !Z.writeable()) {
        return "matrix";
    } else if (Z.flags() & py::array::c_style) {
        ds0 = n;
        ds1 = 1;
    } else if (Z.flags() & py::array::f_style) {
        ds0 = 1;
        ds1 = n;
    } else {
        return "matrix";
    }
    if (seg_offsets.ndim() != 1 || seg_offsets.shape(0) < 2) return "geometry";
    const int64_t n_seg = seg_offsets.at(seg_offsets.shape(0) - 1);
    if (seg_l.size() != 3 * n_seg || seg_r.size() != 3 * n_seg || tangents.size() != 3 * n_seg ||
        h_per_seg.size() != n_seg)
        return "geometry";
    if (medium.size() != 6) return "medium";
    mw::bspline::Geometry g;
    g.per_wire.resize(static_cast<size_t>(seg_offsets.shape(0) - 1));
    g.seg_offsets.assign(seg_offsets.data(), seg_offsets.data() + seg_offsets.size());
    g.n_segs_total = n_seg;
    g.seg_l.assign(seg_l.data(), seg_l.data() + seg_l.size());
    g.seg_r.assign(seg_r.data(), seg_r.data() + seg_r.size());
    g.h_per_seg.assign(h_per_seg.data(), h_per_seg.data() + h_per_seg.size());
    g.tangents.assign(tangents.data(), tangents.data() + tangents.size());
    if (!near_factor.is_none()) {
        const iarr nf = py::cast<iarr>(near_factor);
        if (nf.ndim() != 1 || nf.shape(0) != n_seg) return "geometry";
        g.near_factor.assign(nf.data(), nf.data() + n_seg);
        for (int64_t f : g.near_factor)
            if (f < 1 || f > 16) return "geometry";
    }
    mw::bspline::Basis b;
    b.degree = degree;
    b.n_basis = n;
    b.supp_seg.assign(supp_seg.data(), supp_seg.data() + supp_seg.size());
    b.polys.assign(polys.data(), polys.data() + polys.size());
    for (int64_t s : b.supp_seg)
        if (s < 0 || s >= n_seg) return "basis";
    // `Medium(eps_t, eps_m, k_p, k_m, c2, a_m)`
    mw::bspline::BuriedMedium bm;
    bm.eps_t = medium[0].cast<cd>();
    bm.eps_m = medium[1].cast<cd>();
    bm.k_p = medium[2].cast<double>();
    bm.k_m = medium[3].cast<cd>();
    bm.c2 = medium[4].cast<cd>();
    bm.a_m = medium[5].cast<cd>();
    const std::vector<int64_t> ai(a_idx.data(), a_idx.data() + a_idx.size()), bi(b_idx.data(), b_idx.data() + b_idx.size());
    for (const auto *v : {&ai, &bi})
        for (int64_t s : *v)
            if (s < 0 || s >= n_seg) return "geometry";
    if (blas.size() != 7)
        throw py::value_error("blas: numpy's cblas dgemm, dgemv, ddot, zgemm, zgemv, zdotu_sub, zdotc_sub");
    mw::nec5::NumpyLinalg np;
    np.dgemm = reinterpret_cast<mw::nec5::cblas_dgemm_fn>(blas[0]);
    np.dgemv = reinterpret_cast<mw::nec5::cblas_dgemv_fn>(blas[1]);
    np.ddot = reinterpret_cast<mw::nec5::cblas_ddot_fn>(blas[2]);
    np.zgemm = reinterpret_cast<mw::nec5::cblas_zgemm_fn>(blas[3]);
    np.zgemv = reinterpret_cast<mw::nec5::cblas_zgemv_fn>(blas[4]);
    np.zdotu_sub = reinterpret_cast<mw::nec5::cblas_zdotu_sub_fn>(blas[5]);
    np.zdotc_sub = reinterpret_cast<mw::nec5::cblas_zdotu_sub_fn>(blas[6]);
    cd *z = static_cast<cd *>(Z.mutable_data());
    bool served = false, aborted = false, small = false;
    std::string not_ported;
    {
        py::gil_scoped_release release;
        ni_eval::Features lever = ni_eval::active_features();
        lever.factored_columns = factored_columns;
        lever.pair_reuse = cross_keyed;
        lever.crossing_cheb = true;
        const ni_eval::ActiveFeatures scope(lever);
        try {
            served = mw::bspline::crossing_serve_cheb(z, ds0, ds1, g, b, a_wire, bm, ground_z, omega, mu, eps, ai, bi,
                                                      np, nullptr, a_above, a_below,
                                                      wire_radius.empty() ? nullptr : &wire_radius, cancel_flag,
                                                      &small, zrow.empty() ? nullptr : &keep,
                                                      zrow.empty() ? nullptr : zrow.data(), detached);
        } catch (const ni_core::Aborted &) {
            aborted = true;  // the table's twin calls saw the cancel flag
        } catch (const mw::bspline::FrontNotPorted &e) {
            // raised before any fold (a refused end): Z untouched, Python
            // serves (and refuses) its own way
            not_ported = e.what();
        }
    }
    if (aborted) throw AbortedError{};
    if (!not_ported.empty()) return "not-ported";
    if (small) return "small";
    return served ? "" : "declined";
}

// Whether bs2's crossing serve over these above / below segments is inside
// `crossing_cheb`'s size scope: the serve's own measure (`cheb_size`) and
// bound (`ni_eval::crossing_cheb_scope_holds`), asked before any fill and
// counted nowhere. The sector routes read it at construction (momwire#2316).
bool bspline_crossing_cheb_in_scope(darr seg_l, darr seg_r, darr h_per_seg, iarr a_idx, iarr b_idx, double ground_z,
                                    double a_wire) {
    const int64_t n_seg = h_per_seg.size();
    if (seg_l.size() != 3 * n_seg || seg_r.size() != 3 * n_seg) throw py::value_error("geometry: (n, 3) endpoints");
    mw::bspline::Geometry g;
    g.n_segs_total = n_seg;
    g.seg_l.assign(seg_l.data(), seg_l.data() + seg_l.size());
    g.seg_r.assign(seg_r.data(), seg_r.data() + seg_r.size());
    g.h_per_seg.assign(h_per_seg.data(), h_per_seg.data() + h_per_seg.size());
    const std::vector<int64_t> ai(a_idx.data(), a_idx.data() + a_idx.size()),
        bi(b_idx.data(), b_idx.data() + b_idx.size());
    for (const auto *v : {&ai, &bi})
        for (int64_t s : *v)
            if (s < 0 || s >= n_seg) throw py::value_error("geometry: a segment index out of range");
    return ni_eval::crossing_cheb_scope_holds(mw::bspline::cheb_size(g, ai, bi, ground_z, a_wire));
}

// Whether razor's crossing serve over these segments is inside
// `crossing_cheb`'s size scope (`mw::razor::crossing_cheb_scope_of`), asked
// before any fill and counted nowhere: the sector routes' cost rule reads it
// at construction (momwire#2323).
bool razor_crossing_cheb_in_scope(darr z_lo, darr z_hi, darr seg_h, darr radius, iarr below, double ground_z) {
    const int64_t n = seg_h.size();
    if (z_lo.size() != n || z_hi.size() != n || radius.size() != n || below.size() != n)
        throw py::value_error("geometry: one value per segment");
    std::vector<char> b(static_cast<size_t>(n));
    for (int64_t g = 0; g < n; g++) b[static_cast<size_t>(g)] = below.data()[g] != 0;
    return mw::razor::crossing_cheb_scope_of(z_lo.data(), z_hi.data(), seg_h.data(), radius.data(), b.data(), n,
                                             ground_z);
}

py::dict razor_row_plan_counts(bool reset) {
    const mw::razor::RowPlanCounts c = mw::razor::row_plan_counts(reset);
    py::dict d;
    d["sites_built"] = c.sites_built;
    d["sites_kept"] = c.sites_kept;
    d["fallbacks"] = c.fallbacks;
    d["mismatches"] = c.mismatches;
    d["plans_kept"] = c.plans_kept;
    d["rows_asked"] = c.rows_asked;
    d["rows_read"] = c.rows_read;
    d["cached_plans"] = c.cached_plans;
    d["cached_bytes"] = c.cached_bytes;
    return d;
}

py::dict crossing_cheb_counts(bool reset) {
    const ni_eval::CrossingChebCounts c = ni_eval::crossing_cheb_counts(reset);
    py::dict d;
    d["fills"] = c.fills;
    d["declined"] = c.declined;
    d["boxes"] = c.boxes;
    d["nodes"] = c.nodes;
    d["table_rows"] = c.table_rows;
    d["exact_rows"] = c.exact_rows;
    d["small"] = c.small;
    d["depth_hits"] = c.depth_hits;
    d["depth_misses"] = c.depth_misses;
    d["check_points"] = c.check_points;
    d["check_over_1e8"] = c.check_over_1e8;
    d["check_worst"] = c.check_worst;
    return d;
}

// The process's below/below table for the front route's buried fill
// (momwire#2344): `fill_source`'s in-process memo of exact and blended
// grids, the executable's table with no store, installed while any front
// route call needs it. Counted, so two Python threads on this route never
// take it away from each other; a caller that already installed one (a
// test bridge) keeps its own.
class FrontBelowSource {
  public:
    FrontBelowSource() {
        std::lock_guard<std::mutex> lock(mu());
        if (users()++ == 0) {
            if (somm_below::source() == nullptr) {
                somm_below::set_source(memo());
                mine() = true;
            }
        }
    }
    ~FrontBelowSource() {
        std::lock_guard<std::mutex> lock(mu());
        if (--users() == 0 && mine()) {
            somm_below::set_source(nullptr);
            mine() = false;
        }
    }
    FrontBelowSource(const FrontBelowSource &) = delete;
    FrontBelowSource &operator=(const FrontBelowSource &) = delete;

  private:
    static std::mutex &mu() {
        static std::mutex m;
        return m;
    }
    static int &users() {
        static int u = 0;
        return u;
    }
    static bool &mine() {
        static bool b = false;
        return b;
    }
    static const std::shared_ptr<somm_below::Source> &memo() {
        static const std::shared_ptr<somm_below::Source> s = somm_below::fill_source();
        return s;
    }
};

py::dict front_port_solution(mw::razor::SolveContext &ctx, py::dict kw, int64_t chunk_elems,
                             uintptr_t cancel_flag, bool want_z, bool want_front) {
    py::dict out;
    // Before the build: `Front::build` declines a buried deck while no
    // below table has a source (BURIED_FILL_PENDING).
    FrontBelowSource below;
    auto built = build_front(kw, chunk_elems);
    if (!built.first.empty()) {
        out["decline"] = built.first;
        return out;
    }
    const mw::razor::Front &f = *built.second;
    const ptrdiff_t n = f.n_basis, m = f.n_ports;
    const mw::razor::Lapack &lp = scipy_lapack();  // with the GIL: it may import
    py::array_t<cd, py::array::f_style> X({n, m});
    int info = 0;
    const bool buried = f.buried != mw::razor::Buried::none;
    {
        cd *x = X.mutable_data();
        py::gil_scoped_release release;
        for (ptrdiff_t j = 0; j < m; j++)
            for (ptrdiff_t i = 0; i < n; i++) x[j * n + i] = cd(f.cols[i * m + j], 0.0);
        if (buried) {
            // `solve_ports`' buried branch (the executable's): the buried
            // fill, its loading included, moved into the context for the LU.
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<cd> z;
            const std::string why = mw::razor::fill_buried(f, z, nullptr, cancel_flag);
            if (!why.empty()) throw std::runtime_error("the buried fill stopped at " + why);
            ctx.take_z(std::move(z), n);
            ctx.counters.fill_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        } else {
            mw::razor::fill_front(f, ctx, cancel_flag);
        }
    }
    if (want_z) {
        py::array_t<cd, py::array::f_style> Zc({n, n});
        std::copy(ctx.z(), ctx.z() + n * n, Zc.mutable_data());
        out["Z"] = Zc;
    }
    {
        cd *x = X.mutable_data();
        py::gil_scoped_release release;
        info = ctx.lu_solve(lp, x, static_cast<int>(m));
    }
    out["decline"] = py::none();
    out["buried"] = buried ? py::object(py::str(f.buried == mw::razor::Buried::crossing   ? "crossing"
                                                : f.buried == mw::razor::Buried::detached ? "detached"
                                                                                           : "below_plane"))
                           : py::none();
    out["X"] = X;
    out["info"] = info;
    out["cols"] = np2(f.cols, n, m);
    out["geom"] = geometry_dict(f);
    out["ties"] = ties_list(f);
    if (want_front) out["front"] = front_dict(f);
    return out;
}

py::dict razor_front_build(py::dict kw, int64_t chunk_elems) {
    py::dict out;
    auto built = build_front(kw, chunk_elems);
    if (!built.first.empty()) {
        out["decline"] = built.first;
        return out;
    }
    const mw::razor::Front &f = *built.second;
    out["decline"] = py::none();
    out["cols"] = np2(f.cols, f.n_basis, f.n_ports);
    out["geom"] = geometry_dict(f);
    out["ties"] = ties_list(f);
    out["front"] = front_dict(f);
    return out;
}

// ---------------------------------------------------------------------------
// The NEC-5 seam's structure half (`_nec5_razor_seam_core.h`), test-facing:
// deck text in; per structure and run, what the C++ seam did; per
// preparation, the keyword arguments it hands RazorSolver (spelled exactly as
// `deck._solver.construct_solver` spells them, Python types included), the
// mesh and the structure counts, and on request the solved coefficients.

py::dict seam_kwargs(const mw::nec5::Prepared &p) {
    const mw::razor::FrontInputs &in = mw::nec5::razor_part(p).inputs;
    py::dict kw;
    py::list wires, npe;
    size_t at = 0;
    for (size_t w = 0; w < in.wire_points.size(); w++) {
        const size_t n = static_cast<size_t>(in.wire_points[w]);
        py::array_t<double> a({static_cast<ptrdiff_t>(n), static_cast<ptrdiff_t>(3)});
        std::copy(in.points.begin() + at, in.points.begin() + at + 3 * n, a.mutable_data());
        at += 3 * n;
        wires.append(a);
        py::list c;
        for (int64_t v : in.counts[w].v) c.append(v);
        npe.append(c);
    }
    kw["wires"] = wires;
    kw["n_per_edge_per_wire"] = npe;
    py::list feeds;
    for (const auto &f : in.feeds) feeds.append(py::make_tuple(f.wire, f.arc, f.volts));
    kw["feeds"] = feeds;
    kw["wavelength"] = in.wavelength;
    if (in.radius_shape.empty()) {
        kw["wire_radius"] = in.radius[0];
    } else {
        py::list r;
        for (double v : in.radius) r.append(v);
        kw["wire_radius"] = r;
    }
    kw["cancel"] = py::none();
    if (!in.node_gaps.empty()) {
        py::list gaps;
        for (const auto &g : in.node_gaps)
            gaps.append(py::make_tuple(g.wire, g.end == mw::razor::End::start ? "start" : "end",
                                       g.volts));
        kw["node_gaps"] = gaps;
    }
    if (in.extended_kernel) kw["extended_kernel"] = true;
    if (in.has_ground) kw["ground_z"] = in.ground_z;
    if (in.ground_eps_given) {
        kw["ground_eps"] = py::make_tuple(in.ground_eps_r, in.ground_sigma);
        kw["ground_model"] = in.ground_sommerfeld ? "sommerfeld" : "refl-coef";
    }
    // `_solver_for`'s loading: an LD 5 conductivity array and an LD 2 / 3
    // list of `DistributedRLC` (or None), one entry per piece.
    if (in.loading.has_conductivity) {
        py::array_t<double> a(static_cast<ptrdiff_t>(in.loading.conductivity.size()));
        std::copy(in.loading.conductivity.begin(), in.loading.conductivity.end(), a.mutable_data());
        kw["wire_conductivity"] = a;
    }
    if (in.loading.has_rlc) {
        py::object rlc_type = py::module_::import("momwire._wire_loading").attr("DistributedRLC");
        py::list rlc;
        for (const auto &e : in.loading.rlc) {
            if (e.kind == mw::razor::WireRLC::none)
                rlc.append(py::none());
            else
                rlc.append(rlc_type(e.kind == mw::razor::WireRLC::series ? "series" : "parallel",
                                    e.r, e.l, e.c, e.skin));
        }
        kw["distributed_rlc"] = rlc;
    }
    kw["nec5_quadrature"] = true;
    kw["exact_kernel"] = "auto";
    if (!in.exact_auto_skip.empty()) {
        py::list skip;
        for (int64_t w : in.exact_auto_skip) skip.append(w);
        kw["exact_kernel_auto_skip"] = py::tuple(skip);
    }
    return kw;
}

py::object node_tuple(const mw::nec5::Node &n) {
    return py::make_tuple(py::int_(py::str(n.tag.str())), py::int_(py::str(n.node.str())));
}

py::dict seam_mesh(const mw::nec5::Prepared &p) {
    const mw::nec5::SeamMesh &m = p.mesh;
    py::dict d;
    py::list pieces, junctions, sites, feeds, gaps;
    for (const auto &pc : m.pieces) {
        // the scalars, then every node of the piece (its two ends, or a bent
        // piece's nodes: momwire#1669)
        py::list row;
        row.append(py::int_(py::str(pc.tag.str())));
        row.append(pc.first_node);
        row.append(pc.last_node);
        row.append(pc.radius);
        row.append(pc.cut_start);
        row.append(pc.cut_end);
        for (long long k = 0; k < pc.n_points(); k++)
            row.append(py::make_tuple(pc.points[3 * k], pc.points[3 * k + 1], pc.points[3 * k + 2]));
        pieces.append(py::tuple(row));
    }
    for (const auto &g : m.junctions) {
        py::list members;
        for (const auto &e : g)
            members.append(py::make_tuple(e.first, e.second == mw::nec5::End::start ? "start" : "end"));
        junctions.append(members);
    }
    static const char *spell[] = {"gap", "node", "virtual"};
    static const char *ends[] = {"start", "end", "interior", "none"};
    for (const auto &s : m.sites) {
        py::dict x;
        x["at"] = node_tuple(s.at);
        x["spelling"] = spell[s.spelling];
        x["piece"] = s.piece;
        x["end"] = ends[s.end];
        x["sign"] = s.sign;
        x["arclength"] = s.arclength;
        x["contact"] = s.contact;
        x["crossing"] = s.crossing;
        x["index"] = s.index;
        x["column"] = s.column;
        x["weight"] = s.weight;
        sites.append(x);
    }
    for (long long i : m.feeds) feeds.append(i);
    for (long long i : m.gaps) gaps.append(i);
    d["pieces"] = pieces;
    d["junctions"] = junctions;
    d["sites"] = sites;
    d["feeds"] = feeds;
    d["gaps"] = gaps;
    py::list element_of;
    for (const auto &e : m.element_of) element_of.append(py::make_tuple(e.first, e.second));
    d["element_of"] = element_of;
    // the chained pieces (momwire#2507): index, each run edge's elements,
    // the chained cards' tags
    py::list chains;
    for (size_t i = 0; i < m.pieces.size(); i++) {
        const auto &pc = m.pieces[i];
        if (pc.edge_counts.empty()) continue;
        py::list counts, tags;
        for (long long e : pc.edge_counts) counts.append(e);
        for (const auto &t : pc.tags) tags.append(py::int_(py::str(t.str())));
        chains.append(py::make_tuple(static_cast<long long>(i), py::tuple(counts), py::tuple(tags)));
    }
    d["chains"] = chains;
    py::dict split;
    for (const auto &kv : m.split_elements)
        split[py::int_(kv.first)] = py::make_tuple(kv.second.lower, kv.second.upper,
                                                    kv.second.centre_piece, kv.second.centre_s);
    d["split_elements"] = split;
    // the elements a chain runs against (momwire#2535), ascending
    py::list reversed;
    for (long long k : m.reversed_elements) reversed.append(k);
    d["reversed_elements"] = reversed;
    d["node_count"] = p.structure.node_count;
    d["wire_element_count"] = p.structure.wire_element_count;
    d["unknown_count"] = p.structure.unknown_count;
    d["ground_plane"] = p.structure.ground_plane;
    d["frequency"] = p.frequency_mhz;
    d["wavelength"] = p.wavelength;
    d["omega"] = p.omega;
    if (p.has_medium)
        d["medium"] = py::make_tuple(p.medium_eps_r, p.medium_sigma,
                                     std::complex<double>(p.medium_eps_c[0], p.medium_eps_c[1]));
    else
        d["medium"] = py::none();
    py::list src;
    for (const auto &n : p.source_sites) src.append(node_tuple(n));
    d["source_sites"] = src;
    py::list cards;
    for (const auto &c : p.cards) {
        py::list payload;
        for (double v : c.payload) payload.append(v);
        cards.append(py::make_tuple(c.kind == mw::nec5::SeamCard::tl ? "TL" : "NT", py::tuple(payload),
                                    c.site_a, c.site_b, py::int_(py::str(c.tag_from.str())),
                                    c.segment_from, py::int_(py::str(c.tag_to.str())), c.segment_to));
    }
    d["cards"] = cards;
    py::list phantom;
    for (const auto &t : p.phantom_tags) phantom.append(py::int_(py::str(t.str())));
    d["phantom_tags"] = phantom;
    return d;
}

py::dict nec5_razor_seam(py::bytes latin1, bool solve, std::vector<std::string> features) {
    // `features` (registry names) requested for this call only: TEST-ONLY, how
    // a test runs a reach-1 feature the executables refuse through their own
    // C++ route (momwire#1454's `exact_kernel_series`). The scope is taken with
    // the GIL released (FeatureRequest's lock may wait on another thread's
    // scope), then held, GIL and all, for the whole hook: `solve` below fills.
    std::optional<ni_eval::FeatureRequest> requested;
    {
        py::gil_scoped_release nogil;
        requested.emplace(features);
    }
    const std::string text = latin1;
    mw::nec5::SeamResult r;
    {
        py::gil_scoped_release release;
        r = mw::nec5::razor_seam(text);
    }
    static const char *route[] = {"served", "refused", "raised", "declined"};
    // one name per `Answer::Kind`, in its order: a kind past the end of this
    // table read out of bounds (stepped and sequence did, and macOS arm64
    // faulted on it, 0.79.2)
    static const char *read[] = {"refused", "raised", "single", "multi", "stepped", "sequence"};
    static_assert(sizeof(read) / sizeof(read[0]) == mw::nec5::Answer::sequence + 1,
                  "a name for every Answer::Kind");
    static const char *run[] = {"prepared", "shared", "refused", "raised", "declined"};
    py::dict out;
    out["route"] = route[r.route];
    out["message"] = r.message;
    out["error_kind"] = r.error_kind;
    out["chained"] = r.chained;
    py::list structures;
    for (const auto &so : r.structures) {
        py::list runs;
        for (const auto &o : so.runs) {
            py::dict x;
            x["kind"] = run[o.kind];
            x["message"] = o.message;
            x["error_kind"] = o.error_kind;
            x["prepared"] = o.prepared_index;
            runs.append(x);
        }
        py::dict sd;
        sd["read"] = read[so.read];
        sd["runs"] = runs;
        structures.append(sd);
    }
    out["structures"] = structures;
    py::list prepared;
    for (const auto &p : r.prepared) {
        py::dict pd;
        pd["kwargs"] = seam_kwargs(p);
        pd["mesh"] = seam_mesh(p);
        const mw::razor::Front &f = *mw::nec5::razor_part(p).front;
        pd["cols"] = np2(f.cols, f.n_basis, f.n_ports);
        pd["ties"] = ties_list(f);
        if (solve && !p.unsolved) {
            const ptrdiff_t n = f.n_basis, m = f.n_ports;
            const mw::razor::Lapack &lp = scipy_lapack();
            py::array_t<cd, py::array::f_style> X({n, m});
            int info = 0;
            {
                cd *x = X.mutable_data();
                py::gil_scoped_release release;
                mw::razor::SolveContext ctx;
                info = mw::razor::solve_ports(f, ctx, lp, x, 0);
            }
            pd["X"] = X;
            pd["info"] = info;
        }
        prepared.append(pd);
    }
    out["prepared"] = prepared;
    return out;
}

// momwire#1517 step 1: the bspline seam's structure half,
// test-facing, as `nec5_razor_seam` is razor's: the route, each run's
// outcome, and per preparation BSplineSolver's keyword arguments (spelled as
// `construct_solver` spells them) and the mesh.
py::dict bspline_kwargs(const mw::nec5::Prepared &p) {
    const mw::nec5::BSplineFrontInputs &in = mw::nec5::bspline_part(p).inputs;
    py::dict kw;
    py::list wires, npe, feeds;
    size_t at = 0;
    for (size_t w = 0; w < in.n_per_edge.size(); w++) {
        const size_t n = static_cast<size_t>(in.wire_points[w]);
        py::array_t<double> a({static_cast<ptrdiff_t>(n), static_cast<ptrdiff_t>(3)});
        std::copy(in.points.begin() + at, in.points.begin() + at + 3 * n, a.mutable_data());
        at += 3 * n;
        wires.append(a);
        py::list c;
        for (int64_t v : in.n_per_edge[w]) c.append(v);
        npe.append(c);
    }
    kw["wires"] = wires;
    kw["n_per_edge_per_wire"] = npe;
    for (const auto &f : in.feeds) feeds.append(py::make_tuple(f.wire, f.arc, cd(0.0, 0.0)));
    kw["feeds"] = feeds;
    kw["wavelength"] = in.wavelength;
    if (!in.radius_per_wire) {
        kw["wire_radius"] = in.radius[0];
    } else {
        py::list r;
        for (double v : in.radius) r.append(v);
        kw["wire_radius"] = r;
    }
    kw["cancel"] = py::none();
    if (!in.node_gaps.empty()) {
        py::list gaps;
        for (const auto &g : in.node_gaps)
            gaps.append(py::make_tuple(g.wire, g.end == mw::nec5::End::start ? "start" : "end",
                                       cd(0.0, 0.0)));
        kw["node_gaps"] = gaps;
    }
    if (in.junctions.empty()) {
        kw["junctions"] = py::none();
    } else {
        py::list js;
        for (const auto &g : in.junctions) {
            py::list members;
            for (const auto &e : g)
                members.append(py::make_tuple(e.first, e.second == mw::nec5::End::start ? "start" : "end"));
            js.append(members);
        }
        kw["junctions"] = js;
    }
    if (in.extended_kernel) kw["extended_kernel"] = true;
    if (in.has_conductivity) {
        py::array_t<double> a(static_cast<ptrdiff_t>(in.conductivity.size()));
        std::copy(in.conductivity.begin(), in.conductivity.end(), a.mutable_data());
        kw["wire_conductivity"] = a;
    }
    if (in.has_rlc) {
        py::object rlc_type = py::module_::import("momwire._wire_loading").attr("DistributedRLC");
        py::list rlc;
        for (const auto &e : in.rlc) {
            if (e.kind == 0)
                rlc.append(py::none());
            else
                rlc.append(rlc_type(e.kind == 1 ? "series" : "parallel", e.r, e.l, e.c, e.skin));
        }
        kw["distributed_rlc"] = rlc;
    }
    if (in.has_ground) kw["ground_z"] = in.ground_z;
    if (in.ground_eps_given) {
        kw["ground_eps"] = py::make_tuple(in.ground_eps_r, in.ground_sigma);
        kw["ground_model"] = "sommerfeld";
    }
    kw["exact_kernel"] = "auto";
    if (!in.exact_auto_skip.empty()) {
        py::list skip;
        for (int64_t w : in.exact_auto_skip) skip.append(w);
        kw["exact_kernel_auto_skip"] = py::tuple(skip);
    }
    return kw;
}

py::dict nec5_bspline_seam(py::bytes latin1) {
    const std::string text = latin1;
    mw::nec5::SeamResult r;
    {
        py::gil_scoped_release release;
        r = mw::nec5::bspline_seam(text);
    }
    static const char *route[] = {"served", "refused", "raised", "declined"};
    static const char *run[] = {"prepared", "shared", "refused", "raised", "declined"};
    py::dict out;
    out["route"] = route[r.route];
    out["message"] = r.message;
    out["error_kind"] = r.error_kind;
    py::list structures;
    for (const auto &so : r.structures) {
        py::list runs;
        for (const auto &o : so.runs) {
            py::dict x;
            x["kind"] = run[o.kind];
            x["message"] = o.message;
            x["error_kind"] = o.error_kind;
            x["prepared"] = o.prepared_index;
            runs.append(x);
        }
        structures.append(runs);
    }
    out["structures"] = structures;
    py::list prepared;
    for (const auto &p : r.prepared) {
        py::dict pd;
        pd["kwargs"] = bspline_kwargs(p);
        pd["mesh"] = seam_mesh(p);
        prepared.append(pd);
    }
    out["prepared"] = prepared;
    return out;
}

// momwire#1517 step 1: the bspline front half's geometry for a
// deck's preparations (`_bspline_front_core.h`), test-facing.
py::list bspline_front_geometry(py::bytes latin1, uintptr_t syrk_addr,
                                std::vector<uintptr_t> blas,
                                std::vector<std::vector<double>> samples, double chunk_mb,
                                std::vector<std::string> features) {
    // `features` (registry names) requested for this call only: the solve
    // reads `kcl_nullspace` from the requested set (momwire#1898). The scope
    // is taken with the GIL released (FeatureRequest's lock may wait on
    // another thread's scope), then held, GIL and all, for the whole hook.
    std::optional<ni_eval::FeatureRequest> requested;
    {
        py::gil_scoped_release nogil;
        requested.emplace(features);
    }
    const std::string text = latin1;
    const mw::nec5::SeamResult r = mw::nec5::bspline_seam(text);
    py::list out;
    for (const auto &p : r.prepared) {
        const mw::nec5::BSplineFrontInputs &in = mw::nec5::bspline_part(p).inputs;
        mw::bspline::WireArgs wa;
        size_t at = 0;
        for (size_t w = 0; w < in.n_per_edge.size(); w++) {
            const size_t n = static_cast<size_t>(3 * in.wire_points[w]);
            wa.polylines.emplace_back(in.points.begin() + at, in.points.begin() + at + n);
            at += n;
            wa.n_per_edge.push_back(in.n_per_edge[w]);
        }
        wa.radius = in.radius;
        wa.radius_per_wire = in.radius_per_wire;
        wa.has_conductivity = in.has_conductivity;
        wa.conductivity = in.conductivity;
        wa.has_rlc = in.has_rlc;
        for (const auto &e : in.rlc) wa.rlc.push_back({e.kind, e.r, e.l, e.c, e.skin});
        for (const auto &f : in.feeds) wa.feeds.push_back({f.wire, f.arc});
        for (const auto &g : in.node_gaps) wa.node_gaps.push_back({g.wire, g.end == mw::nec5::End::start});
        wa.junctions_given = !in.junctions.empty();
        for (const auto &g : in.junctions) {
            std::vector<std::pair<int64_t, bool>> mm;
            for (const auto &e : g) mm.push_back({e.first, e.second == mw::nec5::End::start});
            wa.junctions.push_back(mm);
        }
        py::dict entry;
        entry["kwargs"] = bspline_kwargs(p);
        mw::bspline::WireDedup dd;
        try {
            dd = mw::bspline::drop_duplicated_wires(wa);
            if (in.has_ground) mw::bspline::soil_free_ends(wa, in.ground_z);
            mw::bspline::check_ports(wa);
        } catch (const mw::bspline::FrontValueError &e) {
            entry["raised"] = py::make_tuple("ValueError", e.what());
            out.append(entry);
            continue;
        } catch (const mw::bspline::FrontNotPorted &e) {
            entry["declined"] = e.what();
            out.append(entry);
            continue;
        }
        if (dd.active) {
            py::list kept, removed;
            for (int64_t w : dd.kept) kept.append(w);
            for (const auto &r : dd.removed) removed.append(py::make_tuple(r.copy, r.twin, r.reversed));
            entry["dedup"] = py::make_tuple(dd.n_input, py::tuple(kept), py::tuple(removed));
        } else {
            entry["dedup"] = py::none();
        }
        const mw::bspline::Geometry g = mw::bspline::build_geometry(wa.polylines, wa.n_per_edge);
        auto arr = [](const std::vector<double> &v, bool rows3) {
            const ptrdiff_t n = static_cast<ptrdiff_t>(v.size());
            py::array_t<double> a = rows3 ? py::array_t<double>({n / 3, static_cast<ptrdiff_t>(3)})
                                          : py::array_t<double>(n);
            std::copy(v.begin(), v.end(), a.mutable_data());
            return a;
        };
        py::dict d;
        py::list per_wire;
        for (const auto &wg : g.per_wire) {
            py::dict x;
            x["seg_l"] = arr(wg.seg_l, true);
            x["seg_r"] = arr(wg.seg_r, true);
            x["tangents"] = arr(wg.tangents, true);
            x["h_per_seg"] = arr(wg.h_per_seg, false);
            py::list eo, ea;
            for (int64_t v : wg.edge_offsets) eo.append(v);
            for (const auto &e : wg.edge_arc_edges) ea.append(arr(e, false));
            x["edge_offsets"] = eo;
            x["edge_arc_edges"] = ea;
            x["arc_at_knot"] = arr(wg.arc_at_knot, false);
            x["n_total"] = wg.n_total;
            per_wire.append(x);
        }
        py::list so;
        for (int64_t v : g.seg_offsets) so.append(v);
        d["per_wire"] = per_wire;
        d["seg_offsets"] = so;
        d["n_segs_total"] = g.n_segs_total;
        d["h_per_seg"] = arr(g.h_per_seg, false);
        d["tangents"] = arr(g.tangents, true);
        d["seg_l"] = arr(g.seg_l, true);
        d["seg_r"] = arr(g.seg_r, true);
        entry["geom"] = d;
        try {
            std::vector<double> radii = wa.radius;
            if (!wa.radius_per_wire) radii.assign(wa.polylines.size(), wa.radius[0]);
            std::vector<std::pair<int64_t, bool>> gap_members;
            for (const auto &gp : wa.node_gaps) gap_members.emplace_back(gp.wire, gp.at_start);
            const mw::bspline::Basis bs = mw::bspline::build_basis(
                g, wa.polylines, wa.junctions, radii, in.has_ground, in.ground_z, 2,
                in.has_ground && in.ground_eps_given, gap_members);
            const ptrdiff_t nb = static_cast<ptrdiff_t>(bs.n_basis), W = 3;
            py::array_t<int64_t> ss({nb, W});
            std::copy(bs.supp_seg.begin(), bs.supp_seg.end(), ss.mutable_data());
            py::array_t<double> pp({nb, W, W});
            std::copy(bs.polys.begin(), bs.polys.end(), pp.mutable_data());
            py::array_t<double> ka({static_cast<ptrdiff_t>(bs.n_kcl), nb});
            std::copy(bs.kcl_A.begin(), bs.kcl_A.end(), ka.mutable_data());
            py::list knots;
            for (const auto &k : bs.wire_knots) knots.append(arr(k, false));
            entry["basis"] = py::make_tuple(ss, pp, ka, knots);
            const std::vector<double> gc = mw::bspline::node_gap_columns(wa, bs);
            py::array_t<double> gcol({nb, static_cast<ptrdiff_t>(wa.node_gaps.size())});
            std::copy(gc.begin(), gc.end(), gcol.mutable_data());
            entry["node_gap_cols"] = gcol;
            py::list js, ngs, fs;
            for (const auto &g2 : wa.junctions) {
                py::list mm;
                for (const auto &m : g2) mm.append(py::make_tuple(m.first, m.second ? "start" : "end"));
                js.append(mm);
            }
            for (const auto &g2 : wa.node_gaps)
                ngs.append(py::make_tuple(g2.wire, g2.at_start ? "start" : "end", cd(0.0, 0.0)));
            for (const auto &f : wa.feeds) fs.append(py::make_tuple(f.wire, f.arc, cd(0.0, 0.0)));
            entry["spec"] = py::make_tuple(js, ngs, fs);
            const std::vector<double> B = mw::bspline::port_columns(wa, g, bs);
            const ptrdiff_t n_p = static_cast<ptrdiff_t>(wa.feeds.size() + wa.node_gaps.size());
            py::array_t<cd> Bc({nb, n_p});
            for (size_t q = 0; q < B.size(); q++) Bc.mutable_data()[q] = cd(B[q], 0.0);
            entry["port_cols"] = Bc;
            // the free-space fill (proto): `_build_J_blocks(geom, k)`
            if (!in.has_ground) {
                mw::bspline::FillParams fp;
                const double c = 1.0 / std::sqrt(8.8541878188e-12 * 1.25663706127e-6);
                const double freq = c / in.wavelength;
                const double omega = (2.0 * 3.141592653589793) * freq;
                fp.k = omega / c;
                fp.degree = 2;
                fp.n_qp_pair = 8;
                fp.ladder = mw::bspline::default_ladder(8);
                fp.n_qp_same_edge = 4;
                fp.extended_kernel = in.extended_kernel;
                const mw::bspline::CArray J = mw::bspline::build_J_blocks(g, radii, fp);
                py::array_t<cd> Ja({static_cast<ptrdiff_t>(3), static_cast<ptrdiff_t>(3),
                                    static_cast<ptrdiff_t>(g.n_segs_total),
                                    static_cast<ptrdiff_t>(g.n_segs_total)});
                std::copy(J.begin(), J.end(), Ja.mutable_data());
                entry["J"] = Ja;
                if (chunk_mb > 0) {
                    const std::vector<std::complex<double>> Zc = mw::bspline::compute_Z_chunked(
                        g, bs, radii, fp, omega, 8.8541878188e-12, 1.25663706127e-6, chunk_mb);
                    py::array_t<cd> Zca({nb, nb});
                    std::copy(Zc.begin(), Zc.end(), Zca.mutable_data());
                    entry["Z_chunked"] = Zca;
                }
                if (syrk_addr != 0) {
                    const std::vector<std::complex<double>> Z = mw::bspline::assemble_Z(
                        J, bs, g, omega, 8.8541878188e-12, 1.25663706127e-6,
                        reinterpret_cast<mw::bspline::dsyrk_fn>(syrk_addr));
                    py::array_t<cd> Za({nb, nb});
                    std::copy(Z.begin(), Z.end(), Za.mutable_data());
                    entry["Z"] = Za;
                    if (blas.size() == 4) {
                        mw::nec5::NumpyLinalg npl;
                        npl.zgemm = reinterpret_cast<mw::nec5::cblas_zgemm_fn>(blas[0]);
                        npl.zgemv = reinterpret_cast<mw::nec5::cblas_zgemv_fn>(blas[1]);
                        npl.zdotu_sub = reinterpret_cast<mw::nec5::cblas_zdotu_sub_fn>(blas[2]);
                        npl.zgesv = reinterpret_cast<mw::nec5::zgesv_fn>(blas[3]);
                        const int64_t n_p = static_cast<int64_t>(wa.feeds.size() + wa.node_gaps.size());
                        const mw::bspline::PortSolve ps = mw::bspline::solve_ports(
                            Z, bs.n_basis, B, n_p, bs.kcl_A, bs.n_kcl, scipy_lapack(), npl, &scipy_sym_lapack());
                        entry["solve_info"] = ps.info;
                        entry["kcl_route"] = ps.kcl_route;
                        if (ps.info == 0) {
                            py::array_t<cd> Xa({nb, static_cast<ptrdiff_t>(n_p)});
                            for (int64_t i = 0; i < bs.n_basis; i++)
                                for (int64_t j = 0; j < n_p; j++)
                                    Xa.mutable_data()[i * n_p + j] =
                                        ps.X[static_cast<size_t>(ps.x_c_order ? i * n_p + j : j * bs.n_basis + i)];
                            py::array_t<cd> Ya({static_cast<ptrdiff_t>(n_p), static_cast<ptrdiff_t>(n_p)});
                            std::copy(ps.Y.begin(), ps.Y.end(), Ya.mutable_data());
                            entry["X"] = Xa;
                            entry["Y"] = Ya;
                            // the readouts on coeffs = X[:, 0]
                            std::vector<std::complex<double>> c0(static_cast<size_t>(bs.n_basis));
                            for (int64_t m = 0; m < bs.n_basis; m++) c0[static_cast<size_t>(m)] = ps.X[static_cast<size_t>(ps.x_c_order ? m * n_p : m)];
                            auto lists = [](const std::vector<std::vector<std::complex<double>>> &v) {
                                py::list l;
                                for (const auto &a : v) {
                                    py::array_t<cd> x(static_cast<ptrdiff_t>(a.size()));
                                    std::copy(a.begin(), a.end(), x.mutable_data());
                                    l.append(x);
                                }
                                return l;
                            };
                            entry["knot_currents"] = lists(mw::bspline::spline_readout(bs, g, dd, c0, nullptr, false));
                            if (!samples.empty() && samples.size() == in.n_per_edge.size()) {
                                entry["sample_currents"] = lists(mw::bspline::spline_readout(bs, g, dd, c0, &samples, false));
                                entry["sample_slopes"] = lists(mw::bspline::spline_readout(bs, g, dd, c0, &samples, true));
                            }
                        }
                    }
                }
            }
        } catch (const mw::bspline::FrontValueError &e) {
            entry["basis_raised"] = py::make_tuple("ValueError", e.what());
        } catch (const mw::bspline::FrontNotPorted &e) {
            entry["basis_declined"] = e.what();
        }
        out.append(entry);
    }
    return out;
}


// TEST HOOK (momwire#1898): `bspline::solve_ports` on a caller's Z (C order,
// n x n), real port columns B (n x n_p) and constraint rows (n_c x n), with
// `features` requested around it: (info, X C order, Y, the kcl route).
// `blas`: numpy's ILP64 cblas_zgemm / zgemv / zdotu_sub and zgesv.
py::tuple bspline_solve_ports(cdarr Z, darr B, darr kcl, std::vector<uintptr_t> blas,
                              std::vector<std::string> features) {
    if (Z.ndim() != 2 || Z.shape(0) != Z.shape(1)) throw std::invalid_argument("Z: (n, n)");
    const int64_t n = Z.shape(0);
    if (B.ndim() != 2 || B.shape(0) != n) throw std::invalid_argument("B: (n, n_p)");
    if (kcl.ndim() != 2 || kcl.shape(1) != n) throw std::invalid_argument("kcl: (n_c, n)");
    if (blas.size() != 4) throw std::invalid_argument("blas: four addresses");
    const int64_t n_p = B.shape(1), n_c = kcl.shape(0);
    mw::nec5::NumpyLinalg npl;
    npl.zgemm = reinterpret_cast<mw::nec5::cblas_zgemm_fn>(blas[0]);
    npl.zgemv = reinterpret_cast<mw::nec5::cblas_zgemv_fn>(blas[1]);
    npl.zdotu_sub = reinterpret_cast<mw::nec5::cblas_zdotu_sub_fn>(blas[2]);
    npl.zgesv = reinterpret_cast<mw::nec5::zgesv_fn>(blas[3]);
    std::vector<cd> z(Z.data(), Z.data() + Z.size());
    const std::vector<double> b(B.data(), B.data() + B.size()), a(kcl.data(), kcl.data() + kcl.size());
    const mw::razor::Lapack &lp = scipy_lapack();
    const mw::bspline::SymLapack &sym = scipy_sym_lapack();
    mw::bspline::PortSolve ps;
    {
        py::gil_scoped_release nogil;  // FeatureRequest's rule; the solve needs no Python
        const ni_eval::FeatureRequest requested(features);
        ps = mw::bspline::solve_ports(std::move(z), n, b, n_p, a, n_c, lp, npl, &sym);
    }
    py::array_t<cd> Xa({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(n_p)});
    py::array_t<cd> Ya({static_cast<py::ssize_t>(n_p), static_cast<py::ssize_t>(n_p)});
    if (ps.info == 0) {
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n_p; j++)
                Xa.mutable_data()[i * n_p + j] = ps.X[static_cast<size_t>(ps.x_c_order ? i * n_p + j : j * n + i)];
        std::copy(ps.Y.begin(), ps.Y.end(), Ya.mutable_data());
    }
    return py::make_tuple(ps.info, Xa, Ya, ps.kcl_route);
}

// TEST HOOK (momwire#1898): `_kcl_nullspace.COUNTS`' twin, the routes the
// C++ solve took with `kcl_nullspace` requested, per process.
py::dict bspline_kcl_nullspace_counts() {
    py::dict d;
    for (const auto &kv : mw::bspline::kcl_nullspace_counts()) d[py::str(kv.first)] = kv.second;
    return d;
}

// TEST HOOK (momwire#2237 step 1b): the C++ crossing serve's two-radius
// routes, per process (`_crossing_fill._ROUTES`' two_radius_main_shared /
// two_radius_main_twice, plus the rows the shared main's restricted memo
// held); `reset` zeroes them after reading.
py::dict bspline_two_radius_routes(bool reset) {
    const mw::bspline::TwoRadiusRoutes r = mw::bspline::two_radius_routes();
    if (reset) mw::bspline::reset_two_radius_routes();
    py::dict d;
    d["two_radius_main_shared"] = r.main_shared;
    d["two_radius_main_twice"] = r.main_twice;
    d["rows_held"] = r.rows_held;
    return d;
}

// TEST HOOK (momwire#2237 step 6): the C++ crossing serve's keyed main
// sandwiches (`pair_reuse`'s keyed cross family), per process: `_crossing_fill._ROUTES`'
// keyed_main_splits / keyed_declined / far_aca_blocks / far_dense_blocks and
// `_TRIPLE_KEY_STATS`' counters (bar peak_classes); `reset` zeroes them after
// reading.
py::dict bspline_cross_triple_routes(bool reset) {
    const mw::bspline::CrossTripleRoutes r = mw::bspline::cross_triple_routes();
    if (reset) mw::bspline::reset_cross_triple_routes();
    py::dict d;
    d["keyed_main_splits"] = r.keyed_main_splits;
    d["keyed_declined"] = r.keyed_declined;
    d["far_aca_blocks"] = r.far_aca_blocks;
    d["far_dense_blocks"] = r.far_dense_blocks;
    d["calls"] = r.calls;
    d["asked"] = r.asked;
    d["distinct"] = r.distinct;
    d["classes"] = r.classes;
    d["merged"] = r.merged;
    d["evaluated"] = r.evaluated;
    d["sample_rows"] = r.sample_rows;
    d["sample_classes"] = r.sample_classes;
    return d;
}

// TEST HOOK (momwire#2237 step 1b): `_SHARE_TWO_RADIUS_MAIN`'s twin for the
// C++ crossing serve; returns the previous setting.
bool bspline_share_two_radius_main(bool on) { return mw::bspline::set_share_two_radius_main(on); }

// TEST HOOK (momwire#2237 step 6): `_crossing_fill._KEYED_CROSS`'s twin for
// the C++ crossing serve (false: `pair_reuse` without the keyed cross
// family); returns the previous setting.
bool bspline_keyed_cross(bool on) { return mw::bspline::set_keyed_cross(on); }

// TEST HOOK (momwire#2380): the C++ crossing serve's bookkeeping counters
// (`mw::bspline::ServeBookkeeping`), per process; `reset` zeroes them after
// reading.
py::dict bspline_serve_bookkeeping(bool reset) {
    const mw::bspline::ServeBookkeeping r = mw::bspline::serve_bookkeeping(reset);
    py::dict d;
    d["plan_hits"] = r.plan_hits;
    d["plan_recorded"] = r.plan_recorded;
    d["plan_stored"] = r.plan_stored;
    d["plan_evicted"] = r.plan_evicted;
    d["plan_oversize"] = r.plan_oversize;
    d["plan_ineligible"] = r.plan_ineligible;
    d["plans_held"] = r.plans_held;
    d["plan_bytes"] = r.plan_bytes;
    d["plan_budget"] = r.plan_budget;
    d["team_groups"] = r.team_groups;
    d["team_end_sums"] = r.team_end_sums;
    d["team"] = r.team;
    d["far_skipped"] = r.far_skipped;
    d["far_range_skipped"] = r.far_range_skipped;
    d["far_point_checks"] = r.far_point_checks;
    d["direct_unread"] = r.direct_unread;
    d["direct_range_skipped"] = r.direct_range_skipped;
    d["aca_early"] = r.aca_early;
    d["range_hits"] = r.range_hits;
    return d;
}

// TEST HOOK (momwire#2291): the line key plans of the core TU's coaxial cross
// rows (`mw::ek::cross_plan_routes`), which the C++ bs2 route's exact
// correction reads; `reset` zeroes them after reading.
py::dict bspline_exact_cross_plans(bool reset) {
    const mw::ek::CrossPlanRoutes r = mw::ek::cross_plan_routes(reset);
    py::dict d;
    d["built"] = r.built;
    d["found"] = r.found;
    d["declined"] = r.declined;
    d["plan_windows"] = r.plan_windows;
    d["legacy_windows"] = r.legacy_windows;
    return d;
}

bool bspline_exact_cross_plan(bool on) { return mw::ek::set_cross_plan(on); }

// TEST HOOK (momwire#2291): the line key plans of the core TU's point cross
// rows (`mw::ek::point_cross_plan_routes`), which the C++ razor2p route's
// exact correction reads; `reset` zeroes them after reading.
py::dict razor_exact_cross_plans(bool reset) {
    const mw::ek::PointCrossPlanRoutes r = mw::ek::point_cross_plan_routes(reset);
    py::dict d;
    d["built"] = r.built;
    d["found"] = r.found;
    d["declined"] = r.declined;
    d["plan_windows"] = r.plan_windows;
    d["legacy_windows"] = r.legacy_windows;
    return d;
}

bool razor_exact_cross_plan(bool on) { return mw::ek::set_point_cross_plan(on); }

int64_t razor_exact_cross_plan_keys(int64_t keys) { return mw::ek::set_point_cross_plan_keys(keys); }

// TEST HOOK (momwire#2291): the exact correction's base subtraction on every
// thread (`mw::bspline::base_rows_routes`); `reset` zeroes them after reading.
py::dict bspline_base_rows_routes(bool reset) {
    const mw::bspline::BaseRowsRoutes r = mw::bspline::base_rows_routes(reset);
    py::dict d;
    d["task_phases"] = r.task_phases;
    d["tasks"] = r.tasks;
    d["row_splits"] = r.row_splits;
    return d;
}

bool bspline_base_rows_parallel(bool on, int64_t min_elements) {
    return mw::bspline::set_base_rows_parallel(on, min_elements);
}

// TEST HOOK (momwire#1517 step 3c): per bspline Sommerfeld preparation, the
// raised pairs and their graded / base-order moments in C++.
py::list bspline_somm_pairs(py::bytes latin1, std::vector<uintptr_t> blas) {
    const std::string text = latin1;
    const mw::nec5::SeamResult r = mw::nec5::bspline_seam(text);
    py::list out;
    mw::nec5::NumpyLinalg npl;
    if (blas.size() == 3) {
        npl.dgemm = reinterpret_cast<mw::nec5::cblas_dgemm_fn>(blas[0]);
        npl.dgemv = reinterpret_cast<mw::nec5::cblas_dgemv_fn>(blas[1]);
        npl.ddot = reinterpret_cast<mw::nec5::cblas_ddot_fn>(blas[2]);
    }
    for (const auto &p : r.prepared) {
        py::dict d;
        const auto &part = mw::nec5::bspline_part(p);
        if (!part.front || !part.front->compose) {
            out.append(d);
            continue;
        }
        const auto &fr = *part.front;
        std::vector<int64_t> I, J, Q;
        mw::bspline::remainder_raised_pairs(fr.geom, fr.ground_z, 3, npl, I, J, Q);
        d["I"] = I;
        d["J"] = J;
        d["Q"] = Q;
        if (!I.empty()) {
            const std::complex<double> eps_t(fr.ground_eps_r, (-fr.ground_sigma) / (fr.omega * mw::nec5::BSPLINE_EPS));
            const double r1 = mw::razor::max_image_distance(fr.geom.seg_l.data(), fr.geom.seg_r.data(),
                                                            static_cast<size_t>(fr.geom.n_segs_total), fr.ground_z);
            const auto &grid = somm_core::get_grid(eps_t, fr.k, r1, fr.omega, mw::nec5::BSPLINE_MU);
            std::vector<std::complex<double>> gr, fx;
            mw::bspline::debug_pair_moments(fr.geom, fr.ground_z, fr.k, grid, 3, I, J, 3, gr, fx);
            d["graded"] = gr;
            d["fixed"] = fx;
            py::list chunks;
            for (size_t t = 0; t < I.size(); t++) {
                std::vector<int64_t> op;
                std::vector<double> so, wo;
                std::vector<std::complex<double>> vv;
                mw::bspline::debug_chunk_pair(fr.geom, fr.ground_z, fr.k, grid, 3, I[t], J[t], op, so, wo, vv);
                chunks.append(py::make_tuple(op, so, wo, vv));
            }
            d["chunks"] = chunks;

        }
        out.append(d);
    }
    return out;
}
// TEST HOOK (momwire#1517 step 4): per preparation, the buried fill's Z
// before the crossing serve and the loading -- (n_basis, n_basis), or the
// reason it stopped. `features` (registry names) are requested for this call
// only (momwire#1847's `transmitted_anchors`), the scope taken with the GIL
// released and then held for the whole hook, as `bspline_front_geometry`'s.
py::list bspline_buried_stages(py::bytes latin1, std::vector<uintptr_t> blas, bool cross,
                               std::vector<std::string> features) {
    std::optional<ni_eval::FeatureRequest> requested;
    {
        py::gil_scoped_release nogil;
        requested.emplace(features);
    }
    const std::string text = latin1;
    const mw::nec5::SeamResult r = mw::nec5::bspline_seam(text, false, true);
    // the below/below table filled in C++, as the executable fills it
    struct Restore {
        ~Restore() { somm_below::set_source(nullptr); }
    } restore;
    somm_below::set_source(somm_below::fill_source());
    py::list out;
    mw::nec5::NumpyLinalg npl;
    if (blas.size() >= 3) {
        npl.dgemm = reinterpret_cast<mw::nec5::cblas_dgemm_fn>(blas[0]);
        npl.dgemv = reinterpret_cast<mw::nec5::cblas_dgemv_fn>(blas[1]);
        npl.ddot = reinterpret_cast<mw::nec5::cblas_ddot_fn>(blas[2]);
    }
    if (blas.size() >= 6) {
        npl.zgemm = reinterpret_cast<mw::nec5::cblas_zgemm_fn>(blas[3]);
        npl.zgemv = reinterpret_cast<mw::nec5::cblas_zgemv_fn>(blas[4]);
        npl.zdotu_sub = reinterpret_cast<mw::nec5::cblas_zdotu_sub_fn>(blas[5]);
    }
    if (blas.size() >= 7) npl.zdotc_sub = reinterpret_cast<mw::nec5::cblas_zdotu_sub_fn>(blas[6]);
    for (const auto &p : r.prepared) {
        py::dict d;
        const auto &part = mw::nec5::bspline_part(p);
        if (!part.front || !part.front->buried) {
            out.append(d);
            continue;
        }
        const auto &fr = *part.front;
        mw::bspline::FillParams fp;
        fp.k = fr.k;
        fp.degree = fr.basis.degree;
        // `BURIED_PAIR_ORDER_LADDER` (momwire#1752 S2); the order is the free-space 8
        // (`DEFAULT_N_QP_PAIR`, one for every deck since momwire#2374)
        fp.ladder = {{4.0, 4}};
        fp.n_qp_same_edge = 4;
        fp.extended_kernel = fr.extended_kernel;
        fp.close_pairs_exact = fr.exact_kernel;
        // `pair_reuse` as the printout's buried fill takes it
        // (`_nec5_bspline_printout_core.cpp`): the same-edge Toeplitz form,
        // and the crossing serve's keyed cross family (momwire#2237 step 6)
        fp.pair_reuse = ni_eval::requested_features().pair_reuse;
        fp.offset_reuse = fp.pair_reuse;
        try {
            py::gil_scoped_release release;
            mw::bspline::CrossingStages st;
            std::vector<std::complex<double>> Z =
                mw::bspline::fill_buried(fr.geom, fr.basis, fr.radii, fp, fr.omega, mw::nec5::BSPLINE_EPS,
                                         mw::nec5::BSPLINE_MU, fr.ground_z, fr.ground_eps_r, fr.ground_sigma, 3, 256,
                                         npl, !cross, &st);
            // `_compute_Z_operator`'s exact ring kernel on the above-ground
            // pairs, after the buried fill (momwire#1619 stage 1), as the
            // printout applies it: "auto" engages on a buried deck whose
            // above-ground segments are short -- a plane split's sliver
            // included -- so the stages a gate compares carry it too; then
            // the buried coaxial pairs at Re(k_m) (momwire#2418)
            if (fr.exact_kernel) {
                mw::bspline::add_exact_correction(Z, fr.geom, fr.basis, fr.radii, fp, fr.omega, mw::nec5::BSPLINE_EPS,
                                                  mw::nec5::BSPLINE_MU, 256.0, &fr.basis.below_wire);
                const mw::bspline::BuriedMedium bm = mw::bspline::buried_medium(
                    fr.ground_eps_r, fr.ground_sigma, fr.omega, mw::nec5::BSPLINE_EPS, fr.k);
                mw::bspline::add_exact_correction(Z, fr.geom, fr.basis, fr.radii, fp, fr.omega, mw::nec5::BSPLINE_EPS,
                                                  mw::nec5::BSPLINE_MU, 256.0, &fr.basis.below_wire, true,
                                                  bm.k_m.real(), bm.eps_m);
            }
            py::gil_scoped_acquire acquire;
            d["Z"] = Z;
            if (cross) {
                d["t_main"] = st.t_main;
                d["t_ab"] = st.t_ab;
                d["completions"] = st.completions;
            }
            d["n_basis"] = fr.basis.n_basis;
        } catch (const mw::bspline::FrontNotPorted &e) {
            d["stopped"] = std::string(e.what());
        }
        out.append(d);
    }
    return out;
}
}  // namespace

// TEST-ONLY (momwire#1595 option A): the C++ crossing fills' sheet plan over
// (above, below) node pairs (z relative to the interface) and the designed
// tables of rows (rho, z, zp) through a memo carrying it -- `sheet_plan` and
// `designed_tables` as `_razor_crossing_core` / `_bspline_crossing_core` call
// them, so a test can hold them to the Python route's bits.
static py::dict near_interface_eval_designed(double k_p, cd k_m, py::list specs, double wire_radius, darr rho,
                                      darr z, darr zp, std::vector<std::string> features) {
    std::vector<darr> keep;
    std::vector<ni_eval::NodePair> pairs;
    for (py::handle h : specs) {
        py::tuple t = py::reinterpret_borrow<py::tuple>(h);
        darr a = t[0].cast<darr>(), b = t[1].cast<darr>();
        if (a.ndim() != 2 || a.shape(1) != 3 || b.ndim() != 2 || b.shape(1) != 3)
            throw std::invalid_argument("specs are (above (n, 3), below (n, 3)) pairs");
        keep.push_back(a);
        keep.push_back(b);
        pairs.push_back({a.data(), static_cast<size_t>(a.shape(0)), b.data(), static_cast<size_t>(b.shape(0))});
    }
    if (z.shape(0) != rho.shape(0) || zp.shape(0) != rho.shape(0))
        throw std::invalid_argument("rho, z, zp must be one length");
    const size_t n = static_cast<size_t>(rho.shape(0));
    ni_eval::Evaluator ev;
    ev.k_p = k_p;
    ev.k_m = k_m;
    ni_eval::Memo memo;
    {
        // `features` (registry names) requested around this plan only, as an
        // executable's fill would have them on (momwire#1956's twin test). The
        // scope is taken with the GIL released (FeatureRequest's lock may wait
        // on another thread's scope), then held, GIL and all, for the plan:
        // nothing outside a scope can then run beside the `FeatureFill`
        // (momwire#2007).
        std::optional<ni_eval::FeatureRequest> requested;
        {
            py::gil_scoped_release nogil;
            requested.emplace(features);
        }
        const ni_eval::FeatureFill on;
        memo.plan = ni_eval::sheet_plan(k_p, k_m, pairs, wire_radius);
    }
    memo.have_plan = true;
    py::array_t<cd> out({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(ni_eval::N_KEYS)});
    ni_eval::designed_tables(ev, &memo, rho.data(), z.data(), zp.data(), n, nullptr,
                             reinterpret_cast<ni_eval::Six *>(out.mutable_data()));
    py::list cones;
    for (const ni_eval::Cone &c : memo.plan.cones)
        cones.append(py::make_tuple(c.zf, c.blo, c.bhi, c.d,
                                    py::array_t<double>(static_cast<py::ssize_t>(c.zs.size()), c.zs.data()),
                                    c.p_fan));
    py::dict d;
    d["planes"] = memo.plan.planes;
    d["heights"] = memo.plan.heights;
    d["depths"] = memo.plan.depths;
    d["cones"] = cones;
    d["fold"] = memo.plan.fold;
    d["values"] = out;
    return d;
}

// TEST-ONLY (momwire#1595 option A): one C++ cone surface's table.
static py::tuple near_interface_eval_cone_table(double k_p, cd k_m, double d, double zf, double beta,
                                                double a, std::vector<double> zs, int p, double u_max) {
    std::vector<double> edges;
    std::vector<cd> vals;
    ni_eval::cone_table(k_p, k_m, d, zf, beta, a, zs, p, u_max, 0, edges, vals);
    py::array_t<cd> v(static_cast<py::ssize_t>(vals.size()), vals.data());
    return py::make_tuple(py::array_t<double>(static_cast<py::ssize_t>(edges.size()), edges.data()), v);
}

// The opt-in `crossing_anchors` for the Python route (`razor.py`'s
// `_crossing_anchors_now`): the C++ fill's own plan, entries and
// interpolation (`_razor_crossing_core.h`'s `anchors`), so both routes write
// the same bits.
static mw::razor::anchors::Size anchor_size(double span, double eps_r, double sigma, double c) {
    mw::razor::anchors::Size s;
    s.span = span;
    s.eps_r = eps_r;
    s.sigma = sigma;
    s.c = c;
    return s;
}

static py::dict crossing_anchor_plan(std::vector<double> wavelengths, double span, double eps_r, double sigma,
                                     double c) {
    const mw::razor::anchors::Plan p = mw::razor::anchors::plan_of(wavelengths, anchor_size(span, eps_r, sigma, c));
    py::dict d;
    d["ok"] = p.ok;
    d["why"] = p.why;
    d["n_a"] = p.n_a;
    d["k"] = p.k;
    d["anchor_k"] = p.anchor_k;
    d["x"] = p.x;
    d["rho"] = p.rho;
    d["est"] = p.est;
    // The plan's inputs, so `crossing_anchor_apply` re-forms the same plan.
    d["size"] = py::make_tuple(span, eps_r, sigma, c);
    return d;
}

// `anchors::span_of` over a geometry's segments (seg_p0 / seg_t (n_seg, 3),
// seg_h (n_seg), C order).
static double crossing_anchor_span(darr seg_p0, darr seg_t, darr seg_h, double ground_z) {
    const py::ssize_t n = seg_h.size();
    if (seg_p0.ndim() != 2 || seg_p0.shape(0) != n || seg_p0.shape(1) != 3 || seg_t.ndim() != 2 ||
        seg_t.shape(0) != n || seg_t.shape(1) != 3)
        throw std::invalid_argument("seg_p0 / seg_t must be (n_seg, 3), seg_h (n_seg)");
    return mw::razor::anchors::span_of(static_cast<int64_t>(n), seg_p0.data(), seg_t.data(), seg_h.data(), ground_z);
}

static py::array_t<int64_t> crossing_anchor_entries(int64_t n, std::vector<int64_t> rows_a, std::vector<int64_t> rows_b,
                                                    std::vector<int64_t> tent_cols) {
    const std::vector<int64_t> idx = mw::razor::anchors::entries(n, rows_a, rows_b, tent_cols);
    py::array_t<int64_t> out(static_cast<py::ssize_t>(idx.size()));
    std::copy(idx.begin(), idx.end(), out.mutable_data());
    return out;
}

// Z (n x n, Fortran order) += the anchors' values at k; 0 on an anchor, 1
// interpolated.
static int crossing_anchor_apply(py::array z, iarr idx, cdarr raw, std::vector<double> wavelengths, double k,
                                 double span, double eps_r, double sigma, double c) {
    if (!(z.flags() & py::array::f_style) || z.dtype().kind() != 'c' || z.itemsize() != 16 || z.ndim() != 2 ||
        z.shape(0) != z.shape(1) || !z.writeable())
        throw std::invalid_argument("Z must be a writeable square complex128 Fortran-order array");
    const mw::razor::anchors::Plan p = mw::razor::anchors::plan_of(wavelengths, anchor_size(span, eps_r, sigma, c));
    if (!mw::razor::anchors::in_plan(p, k)) throw std::invalid_argument("k is not in the plan");
    const size_t m = static_cast<size_t>(idx.size());
    if (raw.ndim() != 2 || static_cast<size_t>(raw.shape(0)) != p.anchor_k.size() || static_cast<size_t>(raw.shape(1)) != m)
        throw std::invalid_argument("raw must be (n_a, entries)");
    const int64_t n2 = static_cast<int64_t>(z.shape(0)) * static_cast<int64_t>(z.shape(0));
    for (size_t e = 0; e < m; e++)
        if (idx.data()[e] < 0 || idx.data()[e] >= n2) throw std::invalid_argument("entry out of range");
    return mw::razor::anchors::apply(static_cast<cd *>(z.mutable_data()), idx.data(), m, raw.data(), p, k);
}

void register_razor_solve(py::module_ &m) {
    m.attr("razor_solve_proto") = true;
    py::class_<mw::razor::SolveContext>(m, "RazorSolveContext",
        "razor2p's k-dependent solve in one C++ call (prototype): every row "
        "window of the fill (free space or a perfect ground's image fold) "
        "written into Z, then SciPy's own zgetrf/zgetrs. Holds the buffer "
        "pool reused across windows and solves, and counters.")
        .def(py::init<>())
        .def("port_solution", &port_solution, py::arg("cent"), py::arg("group_i"),
             py::arg("b_obs"), py::arg("seg_h"), py::arg("a"), py::arg("xg"),
             py::arg("wg"), py::arg("s_a"), py::arg("s_b"), py::arg("h_a"),
             py::arg("h_b"), py::arg("q_a"), py::arg("q_b"), py::arg("fall_a"),
             py::arg("fall_b"), py::arg("tans"), py::arg("wts"), py::arg("grounded"),
             py::arg("k"), py::arg("c_a_imag"), py::arg("c_phi_imag"), py::arg("real"),
             py::arg("image"), py::arg("window_rows"), py::arg("rhs"),
             py::arg("cancel_flag") = 0, py::arg("want_z") = false,
             "Fill Z and solve Z X = rhs. Returns (X, info, Z): X (n, n_rhs) "
             "column-major; info > 0 when U(info, info) is exactly zero (X "
             "is then the right-hand side, unsolved); Z the filled matrix "
             "before factorisation when want_z, else None.")
        .def("release", &mw::razor::SolveContext::release,
             "Free Z and the window pool; the counters are kept.")
        .def_property_readonly("counters", &counters)
        .def_property_readonly("reuse_last",
             [](const mw::razor::SolveContext &c) -> py::object {
                 const auto p = c.last_plan().lock();
                 if (!p) return py::none();
                 return py::make_tuple(ReusePlanRef{p}, plan_stats(*p), c.last_plan_built(),
                                       c.last_plan_q());
             },
             "The last fill's reuse plan as (RazorReusePlanRef, stats, built, remainder "
             "planned), or None when that fill read none (momwire#2016).")
        .def_property_readonly("reuse_declined_reason",
                               &mw::razor::SolveContext::reuse_declined_reason,
                               "Why the last fill asked for pair reuse and did not take it, or ''.")
        .def_property_readonly("n_basis", &mw::razor::SolveContext::n_basis)
        .def("front_port_solution", &front_port_solution, py::arg("kwargs"),
             py::arg("chunk_elems") = 2000000, py::arg("cancel_flag") = 0,
             py::arg("want_z") = false, py::arg("want_front") = false,
             "razor2p's whole solve from RazorSolver's own keyword arguments: "
             "construction, geometry, the prepared tables, the port columns, "
             "the fill and the LU, all in C++ (`_razor_front_core.h`). Returns "
             "a dict: 'decline' names what the front half does not cover (and "
             "nothing else is set), else X (n_basis, n_ports) column-major, "
             "info (> 0: U(info, info) exactly zero), cols, geom "
             "(`_build_geometry`'s dict), ties, buried (None, or the buried deck's "
             "kind -- 'crossing', 'detached', 'below_plane' -- filled by the buried "
             "fill over the in-process below table, momwire#2344), and Z / front "
             "on request.");

    // crossing_anchors for the Python route (`_razor_crossing_core.h`).
    m.attr("crossing_anchors_1117") = true;
    m.def("crossing_anchor_plan", &crossing_anchor_plan, py::arg("wavelengths"), py::arg("span"),
          py::arg("eps_r"), py::arg("sigma"), py::arg("c"),
          "crossing_anchors' plan over a sweep's wavelengths for a deck of that span and lower "
          "medium: ok, why, n_a, k, anchor_k, x, rho, est, size.");
    m.def("crossing_anchor_span", &crossing_anchor_span, py::arg("seg_p0"), py::arg("seg_t"), py::arg("seg_h"),
          py::arg("ground_z"), "The largest distance from an above segment's end to a below segment's.");
    m.attr("crossing_anchor_bound_target") = mw::razor::anchors::BOUND_TARGET;
    m.attr("crossing_anchor_nodes_max") = mw::razor::anchors::NODES_MAX;
    m.def("crossing_anchor_fits", &mw::razor::anchors::fits, py::arg("n_a"), py::arg("entries"), py::arg("n"),
          "Whether the anchors' values and their scratch fit crossing_anchors' memory budget.");
    m.def("crossing_anchor_bound", &mw::razor::anchors::bound, py::arg("n"), py::arg("x"), py::arg("rho"),
          "crossing_anchors' a-priori bound on |dZ|/|Z| at n anchors.");
    m.def("crossing_anchor_entries", &crossing_anchor_entries, py::arg("n"), py::arg("rows_a"),
          py::arg("rows_b"), py::arg("tent_cols"),
          "The column-major Z entries the cross blocks and node charges write.");
    m.def("crossing_anchor_apply", &crossing_anchor_apply, py::arg("z"), py::arg("idx"), py::arg("raw"),
          py::arg("wavelengths"), py::arg("k"), py::arg("span"), py::arg("eps_r"), py::arg("sigma"), py::arg("c"),
          "Z[idx] += the anchors' values at k (Z Fortran order); 0 on an anchor, 1 interpolated.");

    // momwire#1971: fill-pair reuse for the Python route.
    m.attr("razor_pair_reuse_1971") = true;
    m.attr("razor_reuse_rows_2144") = true;
    py::class_<ReuseValues, std::shared_ptr<ReuseValues>>(m, "RazorReuseValues",
        "One wavenumber's class values of a razor reuse plan.")
        .def_readonly("k", &ReuseValues::k);
    py::class_<ReusePlanRef>(m, "RazorReusePlanRef",
        "A reuse plan held weakly for the fill report (momwire#2016).")
        .def_property_readonly("alive", [](const ReusePlanRef &r) { return !r.plan.expired(); },
             "Whether the process's cache (or a fill) still holds the plan.")
        .def("wire_map", &reuse_wire_map, py::arg("wire_of_seg"), py::arg("n_wires"),
             "The (3, W, W, 3) int64 map of family x observer wire x source wire x (computed, "
             "reused, near), or None when the plan is gone (`reuse::wire_map`).");
    py::class_<ReusePlanHandle>(m, "RazorReusePlan",
        "razor2p's fill-pair reuse plan (momwire#1971): the classes of the "
        "(centroid observer, source segment) pairs of the direct and image "
        "blocks, and of the composing ground's remainder, from the process's "
        "cache.")
        .def("stats", &reuse_stats)
        .def_readonly("built", &ReusePlanHandle::built,
             "Whether this call's census built the plan (False: found in the cache).")
        .def("ref", [](const ReusePlanHandle &h) { return ReusePlanRef{h.plan}; },
             "The plan, held weakly (the fill report's).")
        .def_property_readonly("declined", [](const ReusePlanHandle &h) -> py::object {
            if (h.plan->declined.empty()) return py::none();
            return py::str(h.plan->declined);
        }, "Why this plan does not serve the deck (it then has no classes), or None.")
        .def("values", &reuse_values, py::arg("k"), py::arg("xg"), py::arg("wg"),
             py::arg("cancel_flag") = 0,
             "The direct classes' M0, M1 at real k (the shipped seg_moments).")
        .def("q_groups", &reuse_q_groups,
             "The remainder representatives' groups: (observer segments, sources).")
        .def("store_q", &reuse_store_q, py::arg("values"), py::arg("group"), py::arg("mom"),
             "A group's remainder moments (n_obs, n_src, 2) into the values.")
        .def("gather", &reuse_gather, py::arg("values"), py::arg("block"), py::arg("need"),
             "A window's (M0, M1) rows for observers `need` of block 0 (real) or 1 (image).")
        .def("gather_q", &reuse_gather_q, py::arg("values"), py::arg("seg"), py::arg("sign"),
             "The remainder rows (m, n_seg, 2): row r is segment seg[r]'s times sign[r].")
        .def("assemble_rows", &reuse_assemble_rows, py::arg("values"), py::arg("block"),
             py::arg("lo"), py::arg("hi"), py::arg("out"), py::arg("s_a"), py::arg("s_b"),
             py::arg("h_a"), py::arg("h_b"), py::arg("q_a"), py::arg("q_b"), py::arg("fall_a"),
             py::arg("fall_b"), py::arg("wts"), py::arg("grounded"), py::arg("c_a_imag"),
             py::arg("c_phi_imag"), py::arg("tans") = py::none(), py::arg("td_a") = py::none(),
             py::arg("td_b") = py::none(), py::arg("obs_tans") = py::none(),
             py::arg("src_t") = py::none(), py::arg("sig_a") = py::none(),
             py::arg("sig_b") = py::none(), py::arg("c2") = py::none(),
             "momwire#2144: rows [lo, hi) of block 0 (real) or 1 (image) as c_A T1 - T2 / "
             "c_Phi, from the class values, into `out` in place; the gather, T1 and the fused "
             "T2's entries bit for bit.");
    m.def("razor_reuse_plan", &reuse_plan, py::arg("cent"), py::arg("group_i"), py::arg("b_obs"),
          py::arg("seg_h"), py::arg("a"), py::arg("real"), py::arg("image"), py::arg("remainder"),
          py::arg("ground_z"), py::arg("cost_rule") = false,
          "The reuse plan for this geometry, from the process's cache or built; `cost_rule` judges it "
          "by THE COST RULE (momwire#2047, #2061: its sample before the census, its counts after).");
    m.attr("razor_reuse_costs") =
        py::make_tuple(mw::razor::reuse::COST_REP_PAIR, mw::razor::reuse::COST_GROUP);
    m.def("razor_reuse_set_cost_rule", &mw::razor::reuse::set_cost_rule, py::arg("on"),
          "TEST HOOK (momwire#2047): False serves every plan THE COST RULE would decline and draws no "
          "sample; True restores. Plans are keyed on it.");
    m.def("razor_reuse_cache", []() {
        const auto c = mw::razor::reuse::cache_counters();
        py::dict d;
        d["built"] = c.built;
        d["found"] = c.found;
        d["declined"] = c.declined;
        return d;
    }, "The process's reuse plans built and found, and how many of those built declined.");
    m.def("razor_reuse_cache_clear", &mw::razor::reuse::clear_cache,
          "Drop every cached reuse plan (TEST HOOK).");
    m.def("razor_reuse_probe", &mw::razor::reuse::set_probe, py::arg("probe"),
          "TEST HOOK (momwire#1971's adversarial gates): build later plans with a "
          "deliberately wrong key (0 none, 1 no height, 2 no flip, 3 no type, "
          "4 no remainder code, 5 no orientation fold: right, uncompressed).");
    m.def("razor_reuse_class_limit", &mw::razor::reuse::set_class_limit, py::arg("direct"),
          py::arg("remainder") = 0,
          "TEST HOOK: later plans decline past `direct` direct classes or `remainder` "
          "remainder classes (0: the int32 coding's own limit only).");
    m.def("razor_reuse_plan_allowance", &mw::razor::reuse::set_plan_allowance, py::arg("bytes"),
          "TEST HOOK (momwire#2123): later plans decline past `bytes` of kept plan (<= 0: the derived "
          "allowance, 4 B per pair per map plus `razor_reuse_kept_bytes_per_class` per class the 4/3x cap allows).");
    m.def("pair_reuse_cap_compression", [](double c) {
        if (c != 0.0) mw::pair_reuse::set_cap_compression(c);
        return mw::pair_reuse::cap_compression();
    }, py::arg("c") = 0.0,
          "TEST HOOK (momwire#2123): the class cap's compression for later plans, every basis (< 0 "
          "restores 4/3, 1 caps nothing; 0 only reads it). Returns the one in force.");
    m.attr("pair_reuse_class_cap_compression") = mw::pair_reuse::CLASS_CAP_COMPRESSION;
    {
        mw::pair_reuse::FamilySpec d;
        d.value_bytes = 2 * static_cast<int64_t>(sizeof(std::complex<double>));  // the direct family: M0, M1
        m.attr("razor_reuse_kept_bytes_per_class") = mw::razor::reuse::kept_bytes_per_class(d);
    }
    m.attr("razor_reuse_max_segs") = mw::razor::reuse::MAX_SEGS;
    m.def("razor_reuse_small_deck_segs", &mw::razor::reuse::small_deck_segs, py::arg("finite"),
          "Segments below which pair reuse steps aside: over a finite ground when "
          "`finite`, else in free space and over PEC.");
    m.def("razor_reuse_set_small_deck_segs", &mw::razor::reuse::set_small_deck_segs,
          py::arg("free_space"), py::arg("finite_ground"),
          "TEST HOOK: move the small-deck thresholds (negative restores the constant).");
    m.attr("razor_reuse_verify_tol") = mw::razor::reuse::VERIFY_TOL;
    m.attr("razor_reuse_key_bits") = mw::razor::reuse::KEY_BITS;

    m.attr("razor_front_proto") = true;
    m.def("bessel_ive01", [](py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast> z) {
        py::array_t<std::complex<double>> a0(z.request().shape), a1(z.request().shape);
        mw::razor::bessel_ive01(z.data(), a0.mutable_data(), a1.mutable_data(), static_cast<std::size_t>(z.size()));
        return py::make_tuple(a0, a1);
    }, py::arg("z"),
          "scipy.special.ive(0, z), ive(1, z) elementwise (xsf's cyl_bessel_ie, scipy's own code); "
          "`_wire_loading.wire_internal_impedance` reads them here to keep scipy.special unimported.");
    m.def("near_interface_eval_cone_table", &near_interface_eval_cone_table, py::arg("k_p"), py::arg("k_m"),
          py::arg("d"), py::arg("zf"), py::arg("beta"), py::arg("a"), py::arg("zs"), py::arg("p"),
          py::arg("u_max"), "TEST-ONLY (momwire#1595): one C++ cone surface's (u edges, values).");
    m.def("near_interface_eval_designed", &near_interface_eval_designed, py::arg("k_p"), py::arg("k_m"),
          py::arg("specs"), py::arg("wire_radius"), py::arg("rho"), py::arg("z"), py::arg("zp"),
          "TEST-ONLY (momwire#1595): the C++ fills' sheet plan over node pairs and the designed "
          "tables of rows through a memo carrying it.", py::arg("features") = std::vector<std::string>());
    m.def("razor_buried_stages", &razor_buried_stages, py::arg("kwargs"),
          py::arg("chunk_elems") = 2000000, py::arg("below_tables") = std::string(),
          "momwire#1512 step 3's gate: a buried solve's matrix at each stage the "
          "C++ fill reaches ('above', 'below', 'cross', 'final'), column-major.");
    m.attr("crossing_cheb_1173") = true;
    m.attr("crossing_cheb_bs2") = true;
    m.def("razor_crossing_cheb", &razor_crossing_cheb, py::arg("kwargs"), py::arg("k"), py::arg("Z"),
          py::arg("seg_p0"), py::arg("wing_seg"), py::arg("factored_columns"),
          py::arg("chunk_elems") = 2000000, py::arg("cancel_flag") = 0, py::arg("z_rows") = py::none(),
          py::arg("replay") = true,
          "The opt-in crossing_cheb: the cross blocks and node charges from the C++ table route, "
          "added into Z in place; '' when added, else why not. z_rows: a restricted fill's row map "
          "(basis row -> its row of Z, -1 off the kept rows), Z then (m, n_basis) of any strides.");
    m.attr("razor_crossing_cheb_rows_2323") = true;
    m.attr("razor_crossing_cheb_rows_noreplay") = true;
    m.def("razor_row_plan_counts", &razor_row_plan_counts, py::arg("reset") = false,
          "TEST HOOK (momwire#2379): what razor2p's table row plans did, per process, and the plans held.");
    m.def("razor_row_plan_set", &mw::razor::row_plan_set, py::arg("on"),
          "TEST HOOK (momwire#2379): False makes every later razor2p table fill read every row (the "
          "shipped reads). Returns the previous setting.");
    m.def("razor_row_plan_clear", &mw::razor::row_plan_clear,
          "TEST HOOK (momwire#2379): drops every kept razor2p table row plan.");
    m.def("crossing_cheb_counts", &crossing_cheb_counts, py::arg("reset") = false,
          "TEST HOOK (crossing_cheb): what the crossing tables did, per process.");
    m.def("crossing_cheb_set_depth_cache", &ni_eval::crossing_cheb_set_depth_cache, py::arg("on"),
          "TEST HOOK (crossing_cheb): False contracts every table row whole, the reference the per-thread "
          "depth-sum cache is held to bit for bit. Returns the previous setting.");
    m.def("bspline_crossing_cheb", &bspline_crossing_cheb, py::arg("Z"), py::arg("seg_l"), py::arg("seg_r"),
          py::arg("h_per_seg"), py::arg("tangents"), py::arg("seg_offsets"), py::arg("supp_seg"), py::arg("polys"),
          py::arg("degree"), py::arg("medium"), py::arg("ground_z"), py::arg("omega"), py::arg("mu"), py::arg("eps"),
          py::arg("a_idx"), py::arg("b_idx"), py::arg("a_wire"), py::arg("a_above") = 0.0, py::arg("a_below") = 0.0,
          py::arg("wire_radius") = std::vector<double>(), py::arg("blas") = std::vector<uintptr_t>(),
          py::arg("cross_keyed") = false, py::arg("factored_columns") = false, py::arg("cancel_flag") = 0,
          py::arg("z_rows") = py::none(), py::arg("detached") = false, py::arg("near_factor") = py::none(),
          "The opt-in crossing_cheb on bs2: the whole crossing serve by the C++ table route, folded into Z in "
          "place; '' when served, else why not. z_rows: a restricted fill's row map (basis row -> its row of Z, "
          "-1 off the kept rows). detached: a deck with no crossing node (momwire#2354), whose above wires "
          "off a_above are filled one radius group at a time. near_factor: per segment, the factor on the axes' "
          "plain Gauss order (CrossingContext.near_factor, momwire#2354 follow-up), or None.");
    m.def("bspline_crossing_cheb_in_scope", &bspline_crossing_cheb_in_scope, py::arg("seg_l"), py::arg("seg_r"),
          py::arg("h_per_seg"), py::arg("a_idx"), py::arg("b_idx"), py::arg("ground_z"), py::arg("a_wire"),
          "Whether bs2's crossing serve over these segments is inside crossing_cheb's size scope; counted "
          "nowhere (momwire#2316).");
    m.def("razor_crossing_cheb_in_scope", &razor_crossing_cheb_in_scope, py::arg("z_lo"), py::arg("z_hi"),
          py::arg("seg_h"), py::arg("radius"), py::arg("below"), py::arg("ground_z"),
          "Whether razor's crossing serve over these segments is inside crossing_cheb's size scope; counted "
          "nowhere (momwire#2323).");
    m.def("crossing_cheb_set_max_built", &ni_eval::crossing_cheb_set_max_built, py::arg("boxes"),
          "TEST HOOK (crossing_cheb): the boxes a table may build before its fill declines it (0: the "
          "shipped limit); returns the previous setting.");
    m.def("crossing_cheb_set_preload", &ni_eval::crossing_cheb_set_preload, py::arg("on"),
          "TEST HOOK (crossing_cheb, momwire#2320): False makes a restricted fill's table build only what "
          "its own asks need, in its own calls; returns the previous setting.");
    m.def("crossing_cheb_set_check", &ni_eval::crossing_cheb_set_check, py::arg("per_box"),
          "TEST HOOK (crossing_cheb): check every later table's boxes against the column twin at "
          "per_box points each (0: off); returns the previous setting.");
    m.def("crossing_cheb_set_min_node_pairs", &ni_eval::crossing_cheb_set_min_node_pairs, py::arg("pairs"),
          "TEST HOOK (crossing_cheb): one bound in place of both of the size scope's, node pairs and "
          "plane pairs, for every later fill (0: the scope); returns the previous setting.");
    // `crossing_cheb`'s size scope (`ni_eval::CROSSING_CHEB_MIN_NODE_PAIRS`,
    // `CROSSING_CHEB_MIN_PLANE_PAIRS`), for the tests that place a deck
    m.attr("crossing_cheb_min_node_pairs") = py::int_(ni_eval::CROSSING_CHEB_MIN_NODE_PAIRS);
    m.attr("crossing_cheb_min_plane_pairs") = py::int_(ni_eval::CROSSING_CHEB_MIN_PLANE_PAIRS);
    m.def("razor_front_build", &razor_front_build, py::arg("kwargs"),
          py::arg("chunk_elems") = 2000000,
          "The front half alone (no fill, no LU): the same dict as "
          "RazorSolveContext.front_port_solution's, without X, with 'front'.");
    m.def("razor_front_format_numbers",
          [](std::vector<double> v) { return mw::razor::format_numbers(v); },
          "TEST HOOK: the core's `_wire_spec.format_numbers`.");
    m.def("razor_front_leggauss",
          [](int64_t n) -> py::object {
              std::vector<double> x, w;
              if (!mw::razor::leggauss(n, x, w)) return py::none();
              return py::make_tuple(np1(x), np1(w));
          },
          "TEST HOOK: the core's frozen Gauss-Legendre rule of order n (None "
          "beyond the table).");
    m.def("bspline_front_geometry", &bspline_front_geometry, py::arg("latin1"),
          py::arg("syrk_addr") = 0, py::arg("blas") = std::vector<uintptr_t>(),
          py::arg("samples") = std::vector<std::vector<double>>(), py::arg("chunk_mb") = 0.0,
          py::arg("features") = std::vector<std::string>(),
          "TEST HOOK (momwire#1517 step 1): per bspline preparation, its "
          "BSplineSolver keyword arguments and the C++ front half's geometry.");
    m.def("bspline_solve_ports", &bspline_solve_ports, py::arg("Z"), py::arg("B"), py::arg("kcl"),
          py::arg("blas"), py::arg("features") = std::vector<std::string>(),
          "TEST HOOK (momwire#1898): bspline::solve_ports on a caller's (Z, B, kcl), "
          "`features` requested: (info, X, Y, kcl route).");
    m.def("bspline_kcl_nullspace_counts", &bspline_kcl_nullspace_counts,
          "TEST HOOK (momwire#1898): the C++ solve's kcl_nullspace routes, per process.");
    m.def("bspline_two_radius_routes", &bspline_two_radius_routes, py::arg("reset") = false,
          "TEST HOOK (momwire#2237 step 1b): the C++ crossing serve's two-radius routes, per process.");
    m.def("bspline_cross_triple_routes", &bspline_cross_triple_routes, py::arg("reset") = false,
          "TEST HOOK (momwire#2237 step 6): the C++ crossing serve's keyed main sandwiches and their "
          "counters, per process.");
    m.def("bspline_serve_bookkeeping", &bspline_serve_bookkeeping, py::arg("reset") = false,
          "TEST HOOK (momwire#2380): the C++ crossing serve's split plans and teams, per process.");
    m.def("bspline_clear_split_plans", &mw::bspline::clear_split_plans,
          "TEST HOOK (momwire#2380): drop every stored split plan.");
    m.def("bspline_split_plans", &mw::bspline::set_split_plans, py::arg("on"),
          "TEST HOOK (momwire#2380): take and store split plans (TEST-ONLY off); returns the previous "
          "setting.");
    m.def("bspline_split_plan_budget", &mw::bspline::set_split_plan_budget, py::arg("bytes"),
          "TEST HOOK (momwire#2380): the split plan store's budget in bytes (negative: the shipped one); "
          "returns the previous budget.");
    m.def("bspline_serve_team", &mw::bspline::set_serve_team, py::arg("on"),
          "TEST HOOK (momwire#2380): the crossing serve's bookkeeping by a team (TEST-ONLY off: the shipped "
          "serial code); returns the previous setting.");
    m.def("bspline_range_settled", &mw::bspline::set_range_settled, py::arg("on"),
          "TEST HOOK (momwire#2338): a restricted fill asks an unread block's extent whether it is settled "
          "before its points (TEST-ONLY off: the points alone); returns the previous setting.");
    m.def("bspline_dense_beats_aca_early", &mw::bspline::set_dense_beats_aca_early, py::arg("on"),
          "TEST HOOK (momwire#2338): a far block's route decided once its distinct rho settle it "
          "(TEST-ONLY off: every rho counted); returns the previous setting.");
    m.def("bspline_share_two_radius_main", &bspline_share_two_radius_main, py::arg("on"),
          "TEST HOOK (momwire#2237 step 1b): share the one-radius two-radius main (TEST-ONLY off); "
          "returns the previous setting.");
    m.def("bspline_exact_cross_plans", &bspline_exact_cross_plans, py::arg("reset") = false,
          "TEST HOOK (momwire#2291): the C++ exact correction's line key plans, per process.");
    m.def("razor_exact_cross_plans", &razor_exact_cross_plans, py::arg("reset") = false,
          "TEST HOOK (momwire#2291): the C++ razor2p exact correction's line key plans, per "
          "process.");
    m.def("razor_exact_cross_plan", &razor_exact_cross_plan, py::arg("on"),
          "TEST HOOK (momwire#2291): the C++ razor2p exact correction's line key plans "
          "(TEST-ONLY off); returns the previous setting.");
    m.def("razor_exact_cross_plan_keys", &razor_exact_cross_plan_keys, py::arg("keys"),
          "TEST HOOK (momwire#2291): the most keys one of those plans holds (negative: the "
          "default); returns the previous setting.");
    m.def("bspline_exact_cross_plan", &bspline_exact_cross_plan, py::arg("on"),
          "TEST HOOK (momwire#2291): the C++ exact correction's line key plans (TEST-ONLY off); "
          "returns the previous setting.");
    m.def("bspline_base_rows_routes", &bspline_base_rows_routes, py::arg("reset") = false,
          "TEST HOOK (momwire#2291): the exact correction's parallel base subtraction, per process.");
    m.def("bspline_base_rows_parallel", &bspline_base_rows_parallel, py::arg("on"),
          py::arg("min_elements") = -1,
          "TEST HOOK (momwire#2291): the exact correction's base subtraction on every thread "
          "(TEST-ONLY off) and the size from which a subtraction is split; returns the previous on/off.");
    m.def("bspline_keyed_cross", &bspline_keyed_cross, py::arg("on"),
          "TEST HOOK (momwire#2237 step 6): key pair_reuse's buried cross family (TEST-ONLY off); "
          "returns the previous setting.");
    m.def("bspline_buried_stages", &bspline_buried_stages, py::arg("latin1"),
          py::arg("blas") = std::vector<uintptr_t>(), py::arg("cross") = false,
          py::arg("features") = std::vector<std::string>(),
          "TEST HOOK (momwire#1517 step 4): the buried fill's Z before the crossing serve and the loading; "
          "`features` requested for this call only.");
    m.def("bspline_somm_pairs", &bspline_somm_pairs, py::arg("latin1"), py::arg("blas") = std::vector<uintptr_t>(),
          "TEST HOOK (momwire#1517 step 3c): the raised remainder pairs and their moments.");
    m.def("nec5_bspline_seam", &nec5_bspline_seam, py::arg("latin1"),
          "TEST HOOK (momwire#1517 step 1): the NEC-5 seam's structure half "
          "for bspline in C++: the route, each run's outcome, and per "
          "preparation BSplineSolver's keyword arguments and the mesh.");
    m.def(
        "razor_bend_counts",
        []() {
            const mw::razor::BendCounts c = mw::razor::bend_counts();
            return py::make_tuple(c.corrections, c.pairs, c.evaluated);
        },
        "TEST HOOK (momwire#2494): the C++ front fill's bent-pair corrections under "
        "bend_exact_kernel, per process: (corrections, pairs, unique moments evaluated).");
    m.attr("nec5_razor_seam_proto") = true;
    m.def("nec5_razor_seam", &nec5_razor_seam, py::arg("latin1"), py::arg("solve") = false,
          py::arg("features") = std::vector<std::string>(),
          "TEST HOOK: the NEC-5 seam's structure half for razor2p in C++ "
          "(`_nec5_razor_seam_core.h`): a deck's latin-1 bytes in; the route, "
          "each structure's and run's outcome, and per preparation the "
          "RazorSolver keyword arguments, the mesh, the port columns and, "
          "with solve, the solved coefficients X (n_basis, n_ports). "
          "`features` (registry names) are asked of the C++ route for this "
          "call only, unstamped, whatever their reach.");
    m.def("nec5_seam_constants", []() {
        py::dict d;
        d["speed_of_light_mhz_m"] = mw::nec5::SPEED_OF_LIGHT_MHZ_M;
        d["node_eps"] = mw::nec5::NODE_EPS;
        d["probe_volts"] = mw::nec5::PROBE_VOLTS;
        d["epsc_conductivity_factor"] = mw::nec5::EPSC_CONDUCTIVITY_FACTOR;
        d["chain_sine"] = mw::nec5::CHAIN_SINE;
        return d;
    }, "TEST HOOK: the constants the C++ seam carries in place of Python's.");
    m.def("bspline_exact_kernel_constants", []() {
        namespace bs = mw::bspline;
        py::dict d;
        d["exact_kernel_auto_h_over_a"] = bs::EXACT_KERNEL_AUTO_H_OVER_A;
        d["gap_estimate_z_over_eta"] = bs::GAP_ESTIMATE_Z_OVER_ETA;
        d["exact_kernel_auto_gap_error"] = bs::EXACT_KERNEL_AUTO_GAP_ERROR;
        d["exact_kernel_auto_buried_gap_error"] = bs::EXACT_KERNEL_AUTO_BURIED_GAP_ERROR;
        d["exact_kernel_auto_break_h_over_a"] = bs::EXACT_KERNEL_AUTO_BREAK_H_OVER_A;
        py::list t;
        for (const auto &row : bs::GAP_EXCESS_REDUCED) t.append(py::make_tuple(row[0], row[1]));
        d["gap_excess_reduced"] = t;
        return d;
    }, "TEST HOOK: the constants of the C++ \"auto\" gate (`_exact_kernel_seam`'s twins).");
    m.def("bspline_gap_excess", &mw::bspline::gap_excess, py::arg("h_over_a"), "TEST HOOK.");
    m.def("bspline_gap_error_estimate", &mw::bspline::gap_error_estimate, py::arg("k_abs"), py::arg("a"),
          py::arg("h"), "TEST HOOK.");
    m.def("bspline_exact_kernel_gap_engages",
          [](double above, double below) {
              mw::bspline::GapEstimate e;
              e.above = above;
              e.below = below;
              return mw::bspline::exact_kernel_gap_engages(e);
          },
          py::arg("above"), py::arg("below"), "TEST HOOK (momwire#2498: one threshold per medium).");
    m.def("bspline_break_segment_asked", &mw::bspline::break_segment_asked, py::arg("h"), py::arg("a"),
          py::arg("below"), "TEST HOOK.");
    m.def("bspline_exact_kernel_auto_parts",
          [](const std::vector<double> &seg_l, const std::vector<double> &seg_r,
             const std::vector<int64_t> &seg_offsets, const std::vector<double> &radius_per_wire,
             const std::vector<std::pair<int64_t, bool>> &node_gaps,
             const std::vector<std::vector<std::pair<int64_t, bool>>> &junctions,
             const std::vector<uint8_t> &below_wire, const std::vector<uint8_t> &skip, bool extended_kernel,
             double k, double k_below_abs, const std::map<int64_t, std::vector<int64_t>> &breaks) {
              mw::bspline::Geometry g;
              g.seg_l = seg_l;
              g.seg_r = seg_r;
              g.seg_offsets = seg_offsets;
              g.n_segs_total = seg_offsets.back();
              g.per_wire.resize(seg_offsets.size() - 1);
              for (size_t w = 0; w + 1 < seg_offsets.size(); w++)
                  g.per_wire[w].n_total = seg_offsets[w + 1] - seg_offsets[w];
              const bool shorter = mw::bspline::exact_kernel_auto(g, radius_per_wire, nullptr, &skip);
              const mw::bspline::GapEstimate est = mw::bspline::exact_kernel_gap_estimate(
                  g, radius_per_wire, node_gaps, junctions, below_wire.empty() ? nullptr : &below_wire, &skip,
                  extended_kernel, k, k_below_abs, breaks.empty() ? nullptr : &breaks);
              return py::make_tuple(shorter, est.above, est.below);
          },
          py::arg("seg_l"), py::arg("seg_r"), py::arg("seg_offsets"), py::arg("radius_per_wire"),
          py::arg("node_gaps"), py::arg("junctions"), py::arg("below_wire"), py::arg("skip"),
          py::arg("extended_kernel"), py::arg("k"), py::arg("k_below_abs"),
          py::arg("breaks") = std::map<int64_t, std::vector<int64_t>>{},
          "TEST HOOK: `_resolve_exact_kernel_auto`'s two tests as the C++ seam runs them, on a mesh given "
          "by its segment end points (flat, 3 per segment): (some segment is short, the above-ground gap "
          "estimate, the buried one). "
          "`breaks`: `{wire: [knot, ...]}`, the `feed_break` breaks on that mesh (momwire#2407).");
    m.def("razor_front_constants", []() {
        py::dict d;
        d["eps"] = mw::razor::EPS;
        d["mu"] = mw::razor::MU;
        d["junction_tol"] = mw::razor::JUNCTION_TOL;
        d["ambiguity_tol_frac"] = mw::razor::AMBIGUITY_TOL_FRAC;
        d["exact_kernel_auto_h_over_a"] = mw::razor::EXACT_KERNEL_AUTO_H_OVER_A;
        d["chunk_elems"] = mw::razor::FrontInputs().chunk_elems;
        d["n_qp_source"] = mw::razor::FrontInputs().n_qp_source;
        // momwire#2498: "auto"'s buried node-gap estimate
        d["gap_estimate_z_over_eta"] = mw::razor::GAP_ESTIMATE_Z_OVER_ETA;
        d["exact_kernel_auto_buried_gap_error"] = mw::razor::EXACT_KERNEL_AUTO_BURIED_GAP_ERROR;
        py::list t;
        for (const auto &row : mw::razor::GAP_EXCESS_REDUCED) t.append(py::make_tuple(row[0], row[1]));
        d["gap_excess_reduced"] = t;
        return d;
    }, "TEST HOOK: the constants the front half carries in place of Python's.");
    m.def("razor_gap_error_estimate", &mw::razor::gap_error_estimate, py::arg("k_abs"), py::arg("a"),
          py::arg("h"), "TEST HOOK (momwire#2498).");
    // The front half's refusals, as the Python front half raises them.
    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) std::rethrow_exception(p);
        } catch (const mw::razor::FrontError &e) {
            PyErr_SetString(e.kind == mw::razor::FrontErrorKind::not_implemented
                                ? PyExc_NotImplementedError
                                : PyExc_ValueError,
                            e.what());
        }
    });
}
