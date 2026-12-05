// momwire#2237: the binding of the cross family's keyed triples
// (`_crossing_fill._TripleKeys`, the opt-in `cross_triple_reuse`). The class
// itself is `_triple_keys_core.h`, which the bs2 executables' crossing serve
// includes too, so the two key the same triples the same way; this TU only
// moves arrays in and out, with the GIL released for the pass.
//
// Its own TU, which is the repo's rule for float arithmetic whose order is
// the numpy route's; MSVC's /fp:fast is switched off here, before the header,
// as in `_accel_cmul.cpp`.
#if defined(_MSC_VER)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#endif

#include "_accel_common.h"
#include "_triple_keys_core.h"

#include <cstring>
#include <stdexcept>
#include <vector>

namespace triple_keys_py {

using Core = mw::triple_keys::TripleKeyMap;

class TripleKeyMap {
  public:
    explicit TripleKeyMap(int key_bits) : core_(key_bits) {}

    // rows (m, 3), distinct exact triples. Answers (out, first, rinv, n_new,
    // merged): out[i] row i's representative; `first` ascending and `rinv`
    // the first-appearance groups of `out` (`_unique_tri(out)`'s first and
    // inverse); n_new the classes this call made; merged the rows whose
    // representative differs from them under `!=`.
    py::tuple assign(py::array_t<double, py::array::c_style | py::array::forcecast> rows) {
        if (rows.ndim() != 2 || rows.shape(1) != 3)
            throw std::runtime_error("TripleKeyMap.assign: rows must be (m, 3)");
        const py::ssize_t m = rows.shape(0);
        py::array_t<double> out_a({m, static_cast<py::ssize_t>(3)});
        py::array_t<int64_t> rinv_a(m);
        std::vector<int64_t> first;
        mw::triple_keys::Counts c;
        {
            const double *r = rows.data();
            double *out = out_a.mutable_data();
            int64_t *rinv = rinv_a.mutable_data();
            py::gil_scoped_release nogil;
            c = core_.assign(r, static_cast<size_t>(m), out, first, rinv);
        }
        py::array_t<int64_t> first_a(static_cast<py::ssize_t>(first.size()));
        if (!first.empty()) std::memcpy(first_a.mutable_data(), first.data(), first.size() * sizeof(int64_t));
        return py::make_tuple(out_a, first_a, rinv_a, static_cast<py::ssize_t>(c.n_new), c.merged);
    }

    // `assign` fused with the exact dedup before it, over three equal-length
    // 1-D columns (rho_eff, z, z') of ASKED points, repeats included.
    // Answers (urep, idx, n_distinct, n_new, merged): urep the
    // representatives' distinct rows (`assign`'s out[first]) and idx each
    // asked point's row of it (`rinv[inverse]`).
    py::tuple assign_asked(py::array_t<double, py::array::c_style | py::array::forcecast> rho,
                           py::array_t<double, py::array::c_style | py::array::forcecast> z,
                           py::array_t<double, py::array::c_style | py::array::forcecast> zp) {
        if (rho.ndim() != 1 || z.ndim() != 1 || zp.ndim() != 1 || z.shape(0) != rho.shape(0) ||
            zp.shape(0) != rho.shape(0))
            throw std::runtime_error("TripleKeyMap.assign_asked: three equal 1-D columns");
        const py::ssize_t n = rho.shape(0);
        py::array_t<int64_t> idx_a(n);
        std::vector<double> urep;
        int64_t n_distinct = 0;
        mw::triple_keys::Counts c;
        {
            const double *c0 = rho.data();
            const double *c1 = z.data();
            const double *c2 = zp.data();
            int64_t *idx = idx_a.mutable_data();
            py::gil_scoped_release nogil;
            c = core_.assign_asked(c0, c1, c2, static_cast<size_t>(n), urep, idx, &n_distinct);
        }
        const py::ssize_t n_groups = static_cast<py::ssize_t>(urep.size() / 3);
        py::array_t<double> urep_a({n_groups, static_cast<py::ssize_t>(3)});
        if (n_groups) std::memcpy(urep_a.mutable_data(), urep.data(), urep.size() * 8);
        return py::make_tuple(urep_a, idx_a, static_cast<py::ssize_t>(n_distinct), static_cast<py::ssize_t>(c.n_new),
                              c.merged);
    }

    py::ssize_t size() const { return static_cast<py::ssize_t>(core_.size()); }
    py::ssize_t nbytes() const { return static_cast<py::ssize_t>(core_.nbytes()); }

  private:
    Core core_;
};

}  // namespace triple_keys_py

// TEST HOOK (momwire#2237): `_key_round(x, scale, bits)` elementwise as the
// shared header spells it for one value (`key_round_one`, the C++ crossing
// serve's keyed rho in `dense_beats_aca`), so a test can hold it to numpy's.
static py::array_t<double> triple_key_round(py::array_t<double, py::array::c_style | py::array::forcecast> x,
                                            py::array_t<double, py::array::c_style | py::array::forcecast> scale,
                                            int bits) {
    if (x.ndim() != 1 || scale.ndim() != 1 || scale.shape(0) != x.shape(0))
        throw std::runtime_error("triple_key_round: two equal 1-D arrays");
    const py::ssize_t n = x.shape(0);
    py::array_t<double> out(n);
    const double *xs = x.data(), *ss = scale.data();
    double *o = out.mutable_data();
    for (py::ssize_t i = 0; i < n; ++i) o[i] = mw::triple_keys::key_round_one(xs[i], ss[i], bits);
    return out;
}

void register_triple_keys(py::module_ &m) {
    py::class_<triple_keys_py::TripleKeyMap>(m, "TripleKeyMap")
        .def(py::init<int>(), py::arg("key_bits"))
        .def("assign", &triple_keys_py::TripleKeyMap::assign, py::arg("rows"))
        .def("assign_asked", &triple_keys_py::TripleKeyMap::assign_asked, py::arg("rho"), py::arg("z"), py::arg("zp"))
        .def("nbytes", &triple_keys_py::TripleKeyMap::nbytes)
        .def("__len__", &triple_keys_py::TripleKeyMap::size);
    m.def("triple_key_round", &triple_key_round, py::arg("x"), py::arg("scale"), py::arg("bits"),
          "TEST HOOK (momwire#2237): `_key_round(x, scale, bits)` as the shared C++ header spells one value.");
}
