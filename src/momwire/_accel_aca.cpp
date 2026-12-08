#include "_accel_common.h"
#include "_crossing_split_inline.h"  // mw::crossing::aca_partial, the C++ crossing serve's
#include "_near_interface_core.h"
#include "_near_interface_eval.h"
#include "_triple_table_bridge.h"

#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

// momwire#2289: the bs2 crossing fill's table bookkeeping in C++ for the
// Python fill, the Python kept as the reference of each stage.
//
// Stage 1, `aca_far_designed`: `_crossing_fill._main_split`'s far-block ACA,
// the samples' designed tables included. The Python loop asks one `_tables`
// call per sample, each a pass through `designed_tables`' Python (the dedup,
// the memo, the sheet take, the plane-by-plane serve): 1.9 s of the 2238
// measuring deck's fill at 32 radials.
//   * the ACA is the C++ crossing serve's `crossing::aca_partial` (the bs2
//     executables' twin of `_aca.aca_partial`, numpy's BLAS for its norms);
//   * the blocks, kernels and samples are taken in the Python loop's order.
//
// Stage 2, `sheet_plan_designed`: `_near_interface._sheet_plan_made`'s census
// (`ni_eval::sheet_plan`).
//
// Stage 3, `designed_tables_on_memo`: `_crossing_fill._direct_group`'s one
// `_tables` call over a group of direct blocks.
//
// Stages 1 and 3 evaluate `designed_tables` over the fill's OWN memo (a
// `TripleMemo`'s `TripleTable`, `_triple_table_bridge.h`): the asked rows'
// distinct triples in first-appearance order, the memo's hits, the fresh rows
// through `ni_eval::evaluate_fresh` (the executables' `_evaluate_fresh`:
// sheets and column twin), inserted in order. Which rows are fresh, how they
// group into columns and in which order the memo receives them are the
// Python's, so every value is too: a designed value depends on which call
// first asks its triple and on the other fresh rows of its rho in that call.
//
// What the C++ side holds apart from the Python fill is a `FillTwin` per
// fill (the Python memo carries it): the plan as the C++ evaluator reads it,
// its column cache and the sheets it built, dropped with it. None decides a
// value (a sheet node is a function of its key and position, a cache hit
// the floats a miss computes).

namespace aca2289 {

using cd = std::complex<double>;
using ni_eval::Six;

// What the routes did since the last reset: ACA calls, blocks factored,
// samples asked (and those the memo answered whole), rows looked up, fresh
// rows; direct-group calls; plans.
std::atomic<int64_t> g_calls{0}, g_blocks{0}, g_samples{0}, g_hit_samples{0}, g_rows{0}, g_fresh{0};
std::atomic<int64_t> g_direct_calls{0}, g_plans{0};
// The active feature set and the sheet store are process-wide: one call at
// a time.
std::mutex g_mu;

using f64arr = py::array_t<double, py::array::c_style | py::array::forcecast>;

std::vector<double> doubles(py::handle h) {
    if (h.is_none()) return {};
    f64arr a = py::cast<f64arr>(h);
    return std::vector<double>(a.data(), a.data() + a.size());
}

// The Python `SheetPlan` as the C++ one: (planes, heights, depths, lo, hi,
// cones, fold), lo / hi None for no windows, each cone (zf, blo, bhi, d,
// zs, p_fan).
ni_eval::SheetPlan plan_of(py::tuple t) {
    if (t.size() != 7) throw py::value_error("plan: (planes, heights, depths, lo, hi, cones, fold)");
    ni_eval::SheetPlan p;
    p.planes = doubles(t[0]);
    p.heights = doubles(t[1]);
    p.depths = doubles(t[2]);
    p.lo = doubles(t[3]);
    p.hi = doubles(t[4]);
    for (py::handle c : py::cast<py::list>(t[5])) {
        py::tuple ct = py::cast<py::tuple>(c);
        if (ct.size() != 6) throw py::value_error("plan cone: (zf, blo, bhi, d, zs, p_fan)");
        ni_eval::Cone cone;
        cone.zf = py::cast<double>(ct[0]);
        cone.blo = py::cast<double>(ct[1]);
        cone.bhi = py::cast<double>(ct[2]);
        cone.d = py::cast<double>(ct[3]);
        cone.zs = doubles(ct[4]);
        cone.p_fan = py::cast<int>(ct[5]);
        p.cones.push_back(std::move(cone));
    }
    p.fold = py::cast<double>(t[6]);
    return p;
}

// One fill's C++ side: its wavenumbers, its plan (None: every row exact),
// its column cache (`SheetPlan.column_cache`'s budget, `_COLUMN_CACHE_MB`)
// and the sheets the fill's calls built (`ni_eval::SheetScope`).
class FillTwin {
  public:
    FillTwin(py::object plan_obj, double k_p, cd k_m) : k_p_(k_p), k_m_(k_m), cache_(16u << 20) {
        if (!plan_obj.is_none()) plan_ = plan_of(py::cast<py::tuple>(plan_obj));
        std::lock_guard<std::mutex> lock(g_mu);
        sheets_.reset(new ni_eval::SheetScope());
    }
    ~FillTwin() {
        std::lock_guard<std::mutex> lock(g_mu);
        sheets_.reset();
    }
    const ni_eval::SheetPlan *plan() const { return plan_.any() ? &plan_ : nullptr; }
    ni_core::ColumnCache *cache() { return &cache_; }
    double k_p() const { return k_p_; }
    cd k_m() const { return k_m_; }

  private:
    double k_p_;
    cd k_m_;
    ni_eval::SheetPlan plan_;
    ni_core::ColumnCache cache_;
    std::unique_ptr<ni_eval::SheetScope> sheets_;
};

// `designed_tables(..., memo=memo, keep=keep)` (`_designed_block` through a
// `TripleMemo`) over asked points, rho already folded.
struct Tables {
    const ni_eval::Evaluator &ev;
    FillTwin &twin;
    void *table;
    const void *keep;  // a `TripleMemo.key_set`'s table, or null: insert every fresh row
    int64_t lookups = 0, hits = 0, inserts = 0, samples = 0, hit_samples = 0;
    ni_eval::FreshStats fresh;

    // `_CROSS_KEYS`' four tables (U, V, W, dzpW: KEYS 0, 1, 2, 5) of n points,
    // each written at out[q] + i * stride.
    void ask(const double *re, const double *z, const double *zp, size_t n, std::array<cd *, 4> out) {
        static const int KEYS[4] = {0, 1, 2, 5};
        // `_unique_rows`: distinct rows (-0.0 == 0.0), first-appearance order,
        // the first appearance's floats kept.
        ni_eval::TripleIndex seen;
        seen.reserve(n);
        std::vector<double> rows;
        rows.reserve(3 * n);
        std::vector<uint32_t> inv(n);
        for (size_t i = 0; i < n; i++) {
            const double row[3] = {re[i], z[i], zp[i]};
            if (!(std::isfinite(row[0]) && std::isfinite(row[1]) && std::isfinite(row[2])))
                throw std::domain_error("designed tables: a non-finite row");
            bool ins = false;
            inv[i] = seen.find_or_insert(row, static_cast<uint32_t>(rows.size() / 3), ins);
            if (ins) rows.insert(rows.end(), row, row + 3);
        }
        const size_t m = rows.size() / 3;
        // `memo.lookup(rows)`, then the fresh rows in ascending position
        std::vector<Six> block(m);
        std::vector<size_t> fresh_pos;
        std::vector<double> fr;
        for (size_t u = 0; u < m; u++) {
            const cd *v = triple_table_bridge::find(table, &rows[3 * u]);
            if (v != nullptr) {
                for (int k = 0; k < ni_eval::N_KEYS; k++) block[u][static_cast<size_t>(k)] = v[k];
            } else {
                fresh_pos.push_back(u);
                fr.insert(fr.end(), &rows[3 * u], &rows[3 * u] + 3);
            }
        }
        lookups += static_cast<int64_t>(m);
        hits += static_cast<int64_t>(m - fresh_pos.size());
        samples++;
        if (!fresh_pos.empty()) {
            const size_t f = fresh_pos.size();
            std::vector<Six> vals(f);
            ni_eval::evaluate_fresh(ev, fr.data(), f, nullptr, twin.plan(), twin.cache(), vals.data(), &fresh);
            for (size_t k = 0; k < f; k++) block[fresh_pos[k]] = vals[k];
            static_assert(sizeof(Six) == ni_eval::N_KEYS * sizeof(cd), "Six is six packed complex values");
            if (keep == nullptr) {
                triple_table_bridge::insert(table, fr.data(), reinterpret_cast<const cd *>(vals.data()), f);
                inserts += static_cast<int64_t>(f);
            } else {
                // `keep.contains(sub)`: only the rows a later call asks
                std::vector<double> kr;
                std::vector<Six> kv;
                for (size_t k = 0; k < f; k++)
                    if (triple_table_bridge::find(keep, &fr[3 * k]) != nullptr) {
                        kr.insert(kr.end(), &fr[3 * k], &fr[3 * k] + 3);
                        kv.push_back(vals[k]);
                    }
                if (!kv.empty())
                    triple_table_bridge::insert(table, kr.data(), reinterpret_cast<const cd *>(kv.data()), kv.size());
                inserts += static_cast<int64_t>(kv.size());
            }
        } else {
            hit_samples++;
        }
        for (int q = 0; q < 4; q++) {
            cd *o = out[static_cast<size_t>(q)];
            for (size_t i = 0; i < n; i++) o[i] = block[inv[i]][static_cast<size_t>(KEYS[q])];
        }
    }

    void ask(const std::vector<double> &re, const std::vector<double> &z, const std::vector<double> &zp,
             std::array<std::vector<cd>, 4> &out) {
        std::array<cd *, 4> to;
        for (int q = 0; q < 4; q++) {
            out[static_cast<size_t>(q)].resize(re.size());
            to[static_cast<size_t>(q)] = out[static_cast<size_t>(q)].data();
        }
        ask(re.data(), z.data(), zp.data(), re.size(), to);
    }
};

// One far block's four factorisations, `_main_split`'s per-block loop: the
// samples cached across the kernels (`row_s` / `col_s`), each kernel's
// `aca_partial` in `_CROSS_KEYS` order.
void block_factors(Tables &s, const mw::nec5::NumpyLinalg &np, const double *pa, int64_t m, const double *pb,
                   int64_t n, double gz, double a_wire, double tol, std::array<std::vector<cd>, 4> &Uf,
                   std::array<std::vector<cd>, 4> &Vf, std::array<int64_t, 4> &rk) {
    std::vector<double> zA(static_cast<size_t>(m)), zB(static_cast<size_t>(n));
    for (int64_t i = 0; i < m; i++) zA[static_cast<size_t>(i)] = pa[3 * i + 2] - gz;
    for (int64_t j = 0; j < n; j++) zB[static_cast<size_t>(j)] = pb[3 * j + 2] - gz;
    // `np.hypot(pa[i, 0] - pb[:, 0], pa[i, 1] - pb[:, 1])`, then
    // `radius_fold`'s `np.hypot(rho, a)`
    auto re_of = [&](int64_t i, int64_t j) {
        const double rho = std::hypot(pa[3 * i] - pb[3 * j], pa[3 * i + 1] - pb[3 * j + 1]);
        return std::hypot(rho, a_wire);
    };
    std::map<int64_t, std::array<std::vector<cd>, 4>> row_s, col_s;
    auto row6 = [&](int64_t i) -> const std::array<std::vector<cd>, 4> & {
        auto it = row_s.find(i);
        if (it != row_s.end()) return it->second;
        std::vector<double> re(static_cast<size_t>(n)), z(static_cast<size_t>(n), zA[static_cast<size_t>(i)]);
        for (int64_t j = 0; j < n; j++) re[static_cast<size_t>(j)] = re_of(i, j);
        std::array<std::vector<cd>, 4> &o = row_s[i];
        s.ask(re, z, zB, o);
        return o;
    };
    auto col6 = [&](int64_t j) -> const std::array<std::vector<cd>, 4> & {
        auto it = col_s.find(j);
        if (it != col_s.end()) return it->second;
        std::vector<double> re(static_cast<size_t>(m)), zp(static_cast<size_t>(m), zB[static_cast<size_t>(j)]);
        for (int64_t i = 0; i < m; i++) re[static_cast<size_t>(i)] = re_of(i, j);
        std::array<std::vector<cd>, 4> &o = col_s[j];
        s.ask(re, zA, zp, o);
        return o;
    };
    for (int q = 0; q < 4; q++) {
        std::vector<std::vector<cd>> U, V;
        mw::crossing::aca_partial(
            np, [&](int64_t i) { return row6(i)[static_cast<size_t>(q)]; },
            [&](int64_t j) { return col6(j)[static_cast<size_t>(q)]; }, m, n, tol, U, V);
        const int64_t r = static_cast<int64_t>(U.size());
        rk[static_cast<size_t>(q)] = r;
        std::vector<cd> &uf = Uf[static_cast<size_t>(q)];
        std::vector<cd> &vf = Vf[static_cast<size_t>(q)];
        uf.assign(static_cast<size_t>(m * r), cd(0.0, 0.0));
        vf.assign(static_cast<size_t>(r * n), cd(0.0, 0.0));
        for (int64_t k = 0; k < r; k++) {
            for (int64_t i = 0; i < m; i++)
                uf[static_cast<size_t>(i * r + k)] = U[static_cast<size_t>(k)][static_cast<size_t>(i)];
            for (int64_t j = 0; j < n; j++)
                vf[static_cast<size_t>(k * n + j)] = V[static_cast<size_t>(k)][static_cast<size_t>(j)];
        }
    }
}

// The fill's levers as the evaluator reads them: (factored_columns,
// height_sheet_recal, crossing_sheet_retune), the crossing table off (the
// caller declines a fill that took it).
ni_eval::Features levers_of(py::tuple levers) {
    if (levers.size() != 3)
        throw py::value_error("levers: (factored_columns, height_sheet_recal, crossing_sheet_retune)");
    ni_eval::Features want = ni_eval::active_features();
    want.factored_columns = py::cast<bool>(levers[0]);
    want.height_sheet_recal = py::cast<bool>(levers[1]);
    want.crossing_sheet_retune = py::cast<bool>(levers[2]);
    want.crossing_table = false;
    return want;
}

py::dict stats_of(const Tables &s) {
    py::dict d;
    d["lookups"] = s.lookups;
    d["hits"] = s.hits;
    d["inserts"] = s.inserts;
    d["samples"] = s.samples;
    d["hit_samples"] = s.hit_samples;
    d["exact_rows"] = s.fresh.exact_rows;
    d["sheet_rows"] = s.fresh.sheet_rows;
    d["height_rows"] = s.fresh.height_rows;
    d["sheet_planes"] = s.fresh.sheet_planes;
    d["cone_rows"] = s.fresh.cone_rows;
    return d;
}

ni_eval::Evaluator evaluator(const FillTwin &twin, int n_threads, uintptr_t cancel_flag) {
    ni_eval::Evaluator ev;
    ev.k_p = twin.k_p();
    ev.k_m = twin.k_m();
    ev.n_threads = n_threads;
    ev.cancel_flag = cancel_flag;
    return ev;
}

py::tuple aca_far_designed(FillTwin &twin, py::object table_obj, int n_threads, uintptr_t cancel_flag,
                           py::tuple levers, py::list blocks, double gz, double a_wire, double tol,
                           std::vector<uintptr_t> blas) {
    if (blas.size() != 2) throw py::value_error("blas: numpy's cblas_ddot and cblas_zdotc_sub");
    void *table = triple_table_bridge::table_of(table_obj);
    if (triple_table_bridge::width(table) != ni_eval::N_KEYS) throw py::value_error("the memo's table is not six wide");
    mw::nec5::NumpyLinalg np;
    np.ddot = reinterpret_cast<mw::nec5::cblas_ddot_fn>(blas[0]);
    np.zdotc_sub = reinterpret_cast<mw::nec5::cblas_zdotu_sub_fn>(blas[1]);
    const ni_eval::Features want = levers_of(levers);
    struct In {
        f64arr pa, pb;
    };
    std::vector<In> in;
    for (py::handle b : blocks) {
        py::tuple bt = py::cast<py::tuple>(b);
        In x{py::cast<f64arr>(bt[0]), py::cast<f64arr>(bt[1])};
        if (x.pa.ndim() != 2 || x.pa.shape(1) != 3 || x.pb.ndim() != 2 || x.pb.shape(1) != 3)
            throw py::value_error("a block is (above nodes (m, 3), below nodes (n, 3))");
        in.push_back(std::move(x));
    }
    const size_t nb = in.size();
    std::vector<std::array<std::vector<cd>, 4>> Uf(nb), Vf(nb);
    std::vector<std::array<int64_t, 4>> rk(nb);
    const ni_eval::Evaluator ev = evaluator(twin, n_threads, cancel_flag);
    Tables s{ev, twin, table, nullptr};
    {
        py::gil_scoped_release nogil;
        std::lock_guard<std::mutex> lock(g_mu);
        ni_eval::ActiveFeatures on(want);
        try {
            for (size_t b = 0; b < nb; b++)
                block_factors(s, np, in[b].pa.data(), in[b].pa.shape(0), in[b].pb.data(), in[b].pb.shape(0), gz,
                              a_wire, tol, Uf[b], Vf[b], rk[b]);
        } catch (const ni_core::Aborted &) {
            throw AbortedError{};
        }
    }
    g_calls++;
    g_blocks += static_cast<int64_t>(nb);
    g_samples += s.samples;
    g_hit_samples += s.hit_samples;
    g_rows += s.lookups;
    g_fresh += s.inserts;
    py::list out;
    for (size_t b = 0; b < nb; b++) {
        const py::ssize_t m = in[b].pa.shape(0), n = in[b].pb.shape(0);
        py::list kern;
        for (int q = 0; q < 4; q++) {
            const py::ssize_t r = rk[b][static_cast<size_t>(q)];
            py::array_t<cd> U({m, r}), V({r, n});
            if (m > 0 && r > 0) std::memcpy(U.mutable_data(), Uf[b][static_cast<size_t>(q)].data(), sizeof(cd) * m * r);
            if (r > 0 && n > 0) std::memcpy(V.mutable_data(), Vf[b][static_cast<size_t>(q)].data(), sizeof(cd) * r * n);
            kern.append(py::make_tuple(U, V));
        }
        out.append(kern);
    }
    return py::make_tuple(out, stats_of(s));
}

// Stage 3: `_tables(ctx, eps_t, k_p, rho, z, zp, _CROSS_RTOL, memo=memo,
// keep=keep)` for `_direct_group`, rho not yet folded: `_CROSS_KEYS`' four
// tables, (4, n).
py::tuple designed_tables_on_memo(FillTwin &twin, py::object table_obj, py::object keep_obj, int n_threads,
                                  uintptr_t cancel_flag, py::tuple levers, f64arr rho, f64arr z, f64arr zp,
                                  double a_wire) {
    void *table = triple_table_bridge::table_of(table_obj);
    if (triple_table_bridge::width(table) != ni_eval::N_KEYS) throw py::value_error("the memo's table is not six wide");
    const void *keep = keep_obj.is_none() ? nullptr : triple_table_bridge::table_of(keep_obj);
    const py::ssize_t n = rho.size();
    if (z.size() != n || zp.size() != n) throw py::value_error("rho, z and z' are one length");
    const ni_eval::Features want = levers_of(levers);
    py::array_t<cd> out({static_cast<py::ssize_t>(4), n});
    const ni_eval::Evaluator ev = evaluator(twin, n_threads, cancel_flag);
    Tables s{ev, twin, table, keep};
    {
        cd *o = out.mutable_data();
        const double *r = rho.data(), *zz = z.data(), *zzp = zp.data();
        py::gil_scoped_release nogil;
        std::lock_guard<std::mutex> lock(g_mu);
        ni_eval::ActiveFeatures on(want);
        // `radius_fold`: np.hypot(rho, a)
        std::vector<double> re(static_cast<size_t>(n));
        for (py::ssize_t i = 0; i < n; i++) re[static_cast<size_t>(i)] = std::hypot(r[i], a_wire);
        try {
            s.ask(re.data(), zz, zzp, static_cast<size_t>(n), {o, o + n, o + 2 * n, o + 3 * n});
        } catch (const ni_core::Aborted &) {
            throw AbortedError{};
        }
    }
    g_direct_calls++;
    g_rows += s.lookups;
    g_fresh += s.inserts;
    return py::make_tuple(out, stats_of(s));
}

// Stage 2: `_near_interface._sheet_plan_made`'s census as the executables
// make it (`ni_eval::sheet_plan`). `pairs`: (above (n, 3), below (m, 3))
// node arrays, z relative to the interface; `levers`: (height_sheet_recal,
// crossing_sheet_retune), the two the census reads. Returns (planes,
// heights, depths, lo, hi, cones, fold, stats), lo / hi None without
// windows, each cone (zf, blo, bhi, d, zs, p_fan).
py::tuple sheet_plan_designed(py::list pairs, double k_p, cd k_m, double wire_radius, py::tuple levers,
                              uintptr_t cancel_flag) {
    if (levers.size() != 2) throw py::value_error("levers: (height_sheet_recal, crossing_sheet_retune)");
    std::vector<f64arr> held;
    std::vector<ni_eval::NodePair> specs;
    for (py::handle p : pairs) {
        py::tuple pt = py::cast<py::tuple>(p);
        f64arr above = py::cast<f64arr>(pt[0]), below = py::cast<f64arr>(pt[1]);
        if (above.ndim() != 2 || above.shape(1) != 3 || below.ndim() != 2 || below.shape(1) != 3)
            throw py::value_error("a pair is (above nodes (n, 3), below nodes (m, 3))");
        specs.push_back(ni_eval::NodePair{above.data(), static_cast<size_t>(above.shape(0)), below.data(),
                                          static_cast<size_t>(below.shape(0))});
        held.push_back(std::move(above));
        held.push_back(std::move(below));
    }
    ni_eval::Features want = ni_eval::active_features();
    want.height_sheet_recal = py::cast<bool>(levers[0]);
    want.crossing_sheet_retune = py::cast<bool>(levers[1]);
    ni_eval::SheetPlan plan;
    ni_eval::PlanStats st;
    {
        py::gil_scoped_release nogil;
        std::lock_guard<std::mutex> lock(g_mu);
        ni_eval::ActiveFeatures on(want);
        try {
            plan = ni_eval::sheet_plan(k_p, k_m, specs, wire_radius, &st, cancel_flag);
        } catch (const ni_core::Aborted &) {
            throw AbortedError{};
        }
    }
    g_plans++;
    auto arr = [](const std::vector<double> &v) {
        py::array_t<double> a(static_cast<py::ssize_t>(v.size()));
        if (!v.empty()) std::memcpy(a.mutable_data(), v.data(), sizeof(double) * v.size());
        return a;
    };
    py::list cones;
    for (const ni_eval::Cone &c : plan.cones)
        cones.append(py::make_tuple(c.zf, c.blo, c.bhi, c.d, arr(c.zs), c.p_fan));
    py::object lo = py::none(), hi = py::none();
    if (want.height_sheet_recal) {  // `_sheet_plan_made` passes windows exactly then
        lo = arr(plan.lo);
        hi = arr(plan.hi);
    }
    py::dict stats;
    stats["guarded_rows"] = st.guarded_rows;
    stats["declined_rows"] = st.declined_rows;
    stats["cone_declined_rows"] = st.cone_declined_rows;
    return py::make_tuple(arr(plan.planes), arr(plan.heights), arr(plan.depths), lo, hi, cones, plan.fold, stats);
}

// TEST-ONLY: a feature set as {name: on}, for a test that the C++ routes
// called from a Python fill leave the process-wide sets as they found them.
py::dict features_dict(const ni_eval::Features &f) {
    py::dict d;
    d["point_cplx_staged"] = f.point_cplx_staged;
    d["factored_columns"] = f.factored_columns;
    d["height_sheet_recal"] = f.height_sheet_recal;
    d["crossing_table"] = f.crossing_table;
    d["crossing_above_rule"] = f.crossing_above_rule;
    d["crossing_sheet_retune"] = f.crossing_sheet_retune;
    d["kcl_nullspace"] = f.kcl_nullspace;
    d["exact_kernel_series"] = f.exact_kernel_series;
    d["crossing_anchors"] = f.crossing_anchors;
    d["crossing_cheb"] = f.crossing_cheb;
    d["pair_reuse"] = f.pair_reuse;
    d["transmitted_anchors"] = f.transmitted_anchors;
    return d;
}

}  // namespace aca2289

void register_aca(py::module_ &m) {
    m.def(
        "near_interface_feature_sets",
        []() {
            py::dict d;
            d["active"] = aca2289::features_dict(ni_eval::active_features());
            d["requested"] = aca2289::features_dict(ni_eval::requested_features());
            return d;
        },
        "TEST-ONLY: the evaluator's active and requested feature sets as this thread "
        "reads them, {name: on} each.");
    py::class_<aca2289::FillTwin>(m, "CrossingFillTwin")
        .def(py::init<py::object, double, aca2289::cd>(), py::arg("plan"), py::arg("k_p"), py::arg("k_m"),
             "momwire#2289: one crossing fill's C++ side (its plan as the evaluator reads it, "
             "column cache and sheets), for `aca_far_designed` / `designed_tables_on_memo`.");
    m.def("aca_far_designed", &aca2289::aca_far_designed, py::arg("twin"), py::arg("table"), py::arg("n_threads"),
          py::arg("cancel_flag"), py::arg("levers"), py::arg("blocks"), py::arg("gz"), py::arg("a_wire"),
          py::arg("tol"), py::arg("blas"),
          "momwire#2289: `_main_split`'s far-block ACA, samples included, through a "
          "TripleMemo's table: ([[(U, V) per _CROSS_KEYS kernel] per block], stats).");
    m.def("designed_tables_on_memo", &aca2289::designed_tables_on_memo, py::arg("twin"), py::arg("table"),
          py::arg("keep"), py::arg("n_threads"), py::arg("cancel_flag"), py::arg("levers"), py::arg("rho"),
          py::arg("z"), py::arg("zp"), py::arg("a_wire"),
          "momwire#2289 stage 3: `_direct_group`'s `_tables` call through a TripleMemo's table "
          "(rho unfolded): ((4, n) _CROSS_KEYS tables, stats).");
    m.def("sheet_plan_designed", &aca2289::sheet_plan_designed, py::arg("pairs"), py::arg("k_p"), py::arg("k_m"),
          py::arg("wire_radius"), py::arg("levers"), py::arg("cancel_flag"),
          "momwire#2289: `_sheet_plan_made`'s census in C++: (planes, heights, depths, lo, hi, "
          "cones, fold, stats).");
    m.def(
        "sheet_plan_designed_counts", []() { return aca2289::g_plans.load(); },
        "How many plans `sheet_plan_designed` made (a test's proof it ran).");
    m.def(
        "aca_far_designed_counts",
        []() {
            py::dict d;
            d["calls"] = aca2289::g_calls.load();
            d["blocks"] = aca2289::g_blocks.load();
            d["samples"] = aca2289::g_samples.load();
            d["hit_samples"] = aca2289::g_hit_samples.load();
            d["rows"] = aca2289::g_rows.load();
            d["fresh"] = aca2289::g_fresh.load();
            d["direct_calls"] = aca2289::g_direct_calls.load();
            return d;
        },
        "What `aca_far_designed` and `designed_tables_on_memo` did since the last reset "
        "(a test's proof they ran).");
    m.def(
        "aca_far_designed_reset",
        []() {
            aca2289::g_calls = 0;
            aca2289::g_blocks = 0;
            aca2289::g_samples = 0;
            aca2289::g_hit_samples = 0;
            aca2289::g_rows = 0;
            aca2289::g_fresh = 0;
            aca2289::g_direct_calls = 0;
        },
        "Zero `aca_far_designed_counts`.");
}
