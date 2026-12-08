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
#include <mutex>
#include <stdexcept>
#include <vector>

// momwire#2289 stage 1: `_crossing_fill._main_split`'s far-block ACA in C++,
// the samples' designed tables included, through the fill's own memo.
//
// The Python loop asks one `_tables` call per sample, and each is a pass
// through `designed_tables`' Python (the dedup, the memo, the sheet take,
// the plane-by-plane serve): ~0.4 ms of a sample's cost on the 2238
// measuring deck, 1.9 s of its fill at 32 radials. Here every sample is
// that call's arithmetic with no Python in it:
//
//   * the ACA is the C++ crossing serve's `crossing::aca_partial` (the bs2
//     executables' twin of `_aca.aca_partial`, numpy's BLAS for its norms);
//   * a sample is `designed_tables` over the Python memo's own store (a
//     `TripleMemo`'s `TripleTable`, `_triple_table_bridge.h`): the asked
//     rows' distinct triples in first-appearance order, the memo's hits, the
//     fresh rows through `ni_eval::evaluate_fresh` (the executables'
//     `_evaluate_fresh`, sheets and column twin), inserted in order. Which
//     rows are fresh, how they group into columns and in which order the
//     memo receives them are the Python loop's, so every value is too;
//   * the blocks, kernels and samples are taken in the Python loop's order.
//
// What the C++ side holds apart from the Python fill: its plane and cone
// sheets (dropped when the call ends, `ni_eval::SheetScope`) and its column
// cache. Neither
// decides a value (a sheet node is a function of its key and position, a
// cache hit the floats a miss computes).

namespace aca2289 {

using cd = std::complex<double>;
using ni_eval::Six;

// What the route did since the last reset: calls, blocks factored, samples
// asked (and those the memo answered whole), rows looked up, fresh rows.
std::atomic<int64_t> g_calls{0}, g_blocks{0}, g_samples{0}, g_hit_samples{0}, g_rows{0}, g_fresh{0};
// The active feature set and the sheet store are process-wide: one call at
// a time.
std::mutex g_mu;

struct Sampler {
    const ni_eval::Evaluator &ev;
    const ni_eval::SheetPlan *plan;
    ni_core::ColumnCache *cache;
    void *table;
    int64_t lookups = 0, hits = 0, inserts = 0, samples = 0, hit_samples = 0;

    // `designed_tables(eps_t, k_p, re, z, zp, memo=memo)` (`_designed_block`
    // through a `TripleMemo`) over n asked points, rho already folded:
    // `_CROSS_KEYS`' four tables.
    void sample(const std::vector<double> &re, const std::vector<double> &z, const std::vector<double> &zp,
                std::array<std::vector<cd>, 4> &out) {
        static const int KEYS[4] = {0, 1, 2, 5};  // U, V, W, dzpW in KEYS
        const size_t n = re.size();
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
                throw std::domain_error("aca_far_designed: a non-finite sample row");
            bool ins = false;
            inv[i] = seen.find_or_insert(row, static_cast<uint32_t>(rows.size() / 3), ins);
            if (ins) rows.insert(rows.end(), row, row + 3);
        }
        const size_t m = rows.size() / 3;
        // `memo.lookup(rows)`, then the fresh rows in ascending position
        std::vector<Six> block(m);
        std::vector<size_t> fresh_pos;
        std::vector<double> fresh;
        for (size_t u = 0; u < m; u++) {
            const cd *v = triple_table_bridge::find(table, &rows[3 * u]);
            if (v != nullptr) {
                for (int k = 0; k < ni_eval::N_KEYS; k++) block[u][static_cast<size_t>(k)] = v[k];
            } else {
                fresh_pos.push_back(u);
                fresh.insert(fresh.end(), &rows[3 * u], &rows[3 * u] + 3);
            }
        }
        lookups += static_cast<int64_t>(m);
        hits += static_cast<int64_t>(m - fresh_pos.size());
        samples++;
        if (!fresh_pos.empty()) {
            const size_t f = fresh_pos.size();
            std::vector<Six> vals(f);
            ni_eval::evaluate_fresh(ev, fresh.data(), f, nullptr, plan, cache, vals.data());
            for (size_t k = 0; k < f; k++) block[fresh_pos[k]] = vals[k];
            static_assert(sizeof(Six) == ni_eval::N_KEYS * sizeof(cd), "Six is six packed complex values");
            triple_table_bridge::insert(table, fresh.data(), reinterpret_cast<const cd *>(vals.data()), f);
            inserts += static_cast<int64_t>(f);
        } else {
            hit_samples++;
        }
        for (int q = 0; q < 4; q++) {
            std::vector<cd> &o = out[static_cast<size_t>(q)];
            o.resize(n);
            for (size_t i = 0; i < n; i++) o[i] = block[inv[i]][static_cast<size_t>(KEYS[q])];
        }
    }
};

// One far block's four factorisations, `_main_split`'s per-block loop: the
// samples cached across the kernels (`row_s` / `col_s`), each kernel's
// `aca_partial` in `_CROSS_KEYS` order.
void block_factors(Sampler &s, const mw::nec5::NumpyLinalg &np, const double *pa, int64_t m, const double *pb,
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
        s.sample(re, z, zB, o);
        return o;
    };
    auto col6 = [&](int64_t j) -> const std::array<std::vector<cd>, 4> & {
        auto it = col_s.find(j);
        if (it != col_s.end()) return it->second;
        std::vector<double> re(static_cast<size_t>(m)), zp(static_cast<size_t>(m), zB[static_cast<size_t>(j)]);
        for (int64_t i = 0; i < m; i++) re[static_cast<size_t>(i)] = re_of(i, j);
        std::array<std::vector<cd>, 4> &o = col_s[j];
        s.sample(re, zA, zp, o);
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

py::tuple aca_far_designed(py::object table_obj, py::object plan_obj, double k_p, cd k_m, int n_threads,
                           uintptr_t cancel_flag, py::tuple levers, py::list blocks, double gz, double a_wire,
                           double tol, std::vector<uintptr_t> blas) {
    if (blas.size() != 2) throw py::value_error("blas: numpy's cblas_ddot and cblas_zdotc_sub");
    if (levers.size() != 3)
        throw py::value_error("levers: (factored_columns, height_sheet_recal, crossing_sheet_retune)");
    void *table = triple_table_bridge::table_of(table_obj);
    if (triple_table_bridge::width(table) != ni_eval::N_KEYS) throw py::value_error("the memo's table is not six wide");
    mw::nec5::NumpyLinalg np;
    np.ddot = reinterpret_cast<mw::nec5::cblas_ddot_fn>(blas[0]);
    np.zdotc_sub = reinterpret_cast<mw::nec5::cblas_zdotu_sub_fn>(blas[1]);
    ni_eval::SheetPlan plan;
    const bool have_plan = !plan_obj.is_none();
    if (have_plan) plan = plan_of(py::cast<py::tuple>(plan_obj));
    ni_eval::Features want = ni_eval::active_features();
    want.factored_columns = py::cast<bool>(levers[0]);
    want.height_sheet_recal = py::cast<bool>(levers[1]);
    want.crossing_sheet_retune = py::cast<bool>(levers[2]);
    want.crossing_table = false;  // the caller declines a fill that took it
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
    ni_eval::Evaluator ev;
    ev.k_p = k_p;
    ev.k_m = k_m;
    ev.n_threads = n_threads;
    ev.cancel_flag = cancel_flag;
    Sampler s{ev, nullptr, nullptr, table};
    {
        py::gil_scoped_release nogil;
        std::lock_guard<std::mutex> lock(g_mu);
        ni_eval::ActiveFeatures on(want);
        // `SheetPlan.column_cache`'s budget (`_COLUMN_CACHE_MB`, 16 MiB)
        ni_core::ColumnCache cache(16u << 20);
        s.plan = have_plan && plan.any() ? &plan : nullptr;
        s.cache = &cache;
        ni_eval::SheetScope sheets;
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
    py::dict stats;
    stats["lookups"] = s.lookups;
    stats["hits"] = s.hits;
    stats["inserts"] = s.inserts;
    stats["samples"] = s.samples;
    stats["hit_samples"] = s.hit_samples;
    return py::make_tuple(out, stats);
}

// momwire#2289 stage 2: `_near_interface._sheet_plan_made`'s census as the
// executables make it (`ni_eval::sheet_plan`). `pairs`: (above (n, 3),
// below (m, 3)) node arrays, z relative to the interface; `levers`:
// (height_sheet_recal, crossing_sheet_retune), the two the census reads.
// Returns (planes, heights, depths, lo, hi, cones, fold, stats), lo / hi
// None without windows, each cone (zf, blo, bhi, d, zs, p_fan).
std::atomic<int64_t> g_plans{0};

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

}  // namespace aca2289

void register_aca(py::module_ &m) {
    m.def("sheet_plan_designed", &aca2289::sheet_plan_designed, py::arg("pairs"), py::arg("k_p"), py::arg("k_m"),
          py::arg("wire_radius"), py::arg("levers"), py::arg("cancel_flag"),
          "momwire#2289: `_sheet_plan_made`'s census in C++: (planes, heights, depths, lo, hi, "
          "cones, fold, stats).");
    m.def(
        "sheet_plan_designed_counts", []() { return aca2289::g_plans.load(); },
        "How many plans `sheet_plan_designed` made (a test's proof it ran).");
    m.def("aca_far_designed", &aca2289::aca_far_designed, py::arg("table"), py::arg("plan"), py::arg("k_p"),
          py::arg("k_m"), py::arg("n_threads"), py::arg("cancel_flag"), py::arg("levers"), py::arg("blocks"),
          py::arg("gz"), py::arg("a_wire"), py::arg("tol"), py::arg("blas"),
          "momwire#2289: `_main_split`'s far-block ACA, samples included, through a "
          "TripleMemo's table: ([[(U, V) per _CROSS_KEYS kernel] per block], stats).");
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
            return d;
        },
        "What `aca_far_designed` did since the last reset (a test's proof it ran).");
    m.def(
        "aca_far_designed_reset",
        []() {
            aca2289::g_calls = 0;
            aca2289::g_blocks = 0;
            aca2289::g_samples = 0;
            aca2289::g_hit_samples = 0;
            aca2289::g_rows = 0;
            aca2289::g_fresh = 0;
        },
        "Zero `aca_far_designed_counts`.");
}
