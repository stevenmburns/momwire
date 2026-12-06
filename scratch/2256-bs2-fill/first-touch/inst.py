"""momwire#2256 item 4: getrusage scopes (minor faults, sys and user CPU of
the whole process, wall) in a COPY of the tree, never the tree itself.
usage: inst.py SRCROOT"""

import sys

root = sys.argv[1] + "/src/momwire/"
hdr = r"""#pragma once
#include <sys/resource.h>
#include <chrono>
#include <cstdio>
#include <map>
#include <string>
namespace ftinst {
struct Acc { double wall = 0, sys = 0, usr = 0; long flt = 0, n = 0; };
struct Table {
    std::map<std::string, Acc> m;
    ~Table() {
        for (auto &kv : m)
            std::fprintf(stderr, "FTINST %-22s n=%5ld wall=%9.1f ms sys=%8.1f ms usr=%9.1f ms minflt=%8ld\n",
                         kv.first.c_str(), kv.second.n, kv.second.wall * 1e3, kv.second.sys * 1e3,
                         kv.second.usr * 1e3, kv.second.flt);
    }
};
inline Table &table() { static Table t; return t; }
inline double tv(const timeval &t) { return t.tv_sec + 1e-6 * t.tv_usec; }
struct S {
    const char *k; rusage r0; std::chrono::steady_clock::time_point t0;
    explicit S(const char *k_) : k(k_) { getrusage(RUSAGE_SELF, &r0); t0 = std::chrono::steady_clock::now(); }
    ~S() {
        rusage r1; getrusage(RUSAGE_SELF, &r1);
        Acc &a = table().m[k];
        a.wall += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        a.sys += tv(r1.ru_stime) - tv(r0.ru_stime);
        a.usr += tv(r1.ru_utime) - tv(r0.ru_utime);
        a.flt += r1.ru_minflt - r0.ru_minflt; a.n++;
    }
};
}
"""
open(root + "_ftinst.h", "w").write(hdr)


def patch(fn, pairs):
    p = root + fn
    s = open(p).read()
    s = s.replace("#include", '#include "_ftinst.h"\n#include', 1)
    for a, b in pairs:
        n = s.count(a)
        assert n >= 1, (fn, a)
        s = s.replace(a, b)
    open(p, "w").write(s)


F = "_bspline_fill_core.cpp"
patch(
    F,
    [
        # compute_Z_chunked
        (
            "    std::vector<cdouble> Z(static_cast<size_t>(n_basis * n_basis), cdouble(0.0, 0.0));\n    nd::array_t<std::complex<double>> Za = borrow_mut(Z, {static_cast<nd::ssize_t>(n_basis),\n                                                          static_cast<nd::ssize_t>(n_basis)});\n    const CI sa = borrow(b.supp_seg, {static_cast<nd::ssize_t>(n_basis), nd});\n    const CF pa = borrow(b.polys, {static_cast<nd::ssize_t>(n_basis), nd, nd});\n    const CF ta = borrow(g.tangents, {static_cast<nd::ssize_t>(N), 3});\n    std::vector<int64_t> all_n(static_cast<size_t>(n_basis));\n    for (int64_t m = 0; m < n_basis; m++) all_n[static_cast<size_t>(m)] = m;\n    const auto touching",
            '    std::vector<cdouble> Z = [&] { ftinst::S _s("Z_alloc_chunked"); return std::vector<cdouble>(static_cast<size_t>(n_basis * n_basis), cdouble(0.0, 0.0)); }();\n    nd::array_t<std::complex<double>> Za = borrow_mut(Z, {static_cast<nd::ssize_t>(n_basis),\n                                                          static_cast<nd::ssize_t>(n_basis)});\n    const CI sa = borrow(b.supp_seg, {static_cast<nd::ssize_t>(n_basis), nd});\n    const CF pa = borrow(b.polys, {static_cast<nd::ssize_t>(n_basis), nd, nd});\n    const CF ta = borrow(g.tangents, {static_cast<nd::ssize_t>(N), 3});\n    std::vector<int64_t> all_n(static_cast<size_t>(n_basis));\n    for (int64_t m = 0; m < n_basis; m++) all_n[static_cast<size_t>(m)] = m;\n    const auto touching',
        ),
        (
            "        const Block J_chunk = offedge(all.take(rows), all, a_sub, fp.k, d, fp.n_qp_pair,\n                                      ek_cut(ek, &rows, nullptr), fp.ladder);\n        accumulate(J_chunk, w0, w1, 0, N, touching(w0, w1), all_n);",
            '        ftinst::S _sc("chunk_total");\n        const Block J_chunk = [&] { ftinst::S _s("chunk_offedge"); return offedge(all.take(rows), all, a_sub, fp.k, d, fp.n_qp_pair,\n                                      ek_cut(ek, &rows, nullptr), fp.ladder); }();\n        { ftinst::S _s("chunk_accum"); accumulate(J_chunk, w0, w1, 0, N, touching(w0, w1), all_n); }',
        ),
        (
            "CArray build_J_blocks(const Geometry &g, const std::vector<double> &radius_per_wire,\n                                    const FillParams &fp) {\n",
            'CArray build_J_blocks(const Geometry &g, const std::vector<double> &radius_per_wire,\n                                    const FillParams &fp) {\n    ftinst::S _bj("build_J_blocks");\n',
        ),
        (
            "                                double omega, double eps, double mu, dsyrk_fn syrk) {\n",
            '                                double omega, double eps, double mu, dsyrk_fn syrk) {\n    ftinst::S _az("assemble_Z");\n',
        ),
        (
            "    const nd::array_t<std::complex<double>> Z = assemble_Z_bspline(Ja, sa, pa, ta, omega, eps, mu, d, 0);\n    return std::vector<cdouble>(Z.data(), Z.data() + Z.size());",
            '    const nd::array_t<std::complex<double>> Z = [&] { ftinst::S _s("assemble_Z_kernel"); return assemble_Z_bspline(Ja, sa, pa, ta, omega, eps, mu, d, 0); }();\n    ftinst::S _cp("assemble_Z_copyout");\n    return std::vector<cdouble>(Z.data(), Z.data() + Z.size());',
        ),
        (
            "    const std::vector<cdouble> values = reuse_values(*fp.plan, g, seg_a, fp, whole_ek(fp, seg_a));\n    std::vector<cdouble> Z(static_cast<size_t>(n_basis * n_basis), cdouble(0.0, 0.0));",
            '    ftinst::S _tr("tensor_reuse");\n    const std::vector<cdouble> values = [&] { ftinst::S _s("reuse_values"); return reuse_values(*fp.plan, g, seg_a, fp, whole_ek(fp, seg_a)); }();\n    std::vector<cdouble> Z = [&] { ftinst::S _s("Z_alloc_treuse"); return std::vector<cdouble>(static_cast<size_t>(n_basis * n_basis), cdouble(0.0, 0.0)); }();',
        ),
        (
            "    const mw_times::Scope timed(mw_times::factor);\n",
            '    const mw_times::Scope timed(mw_times::factor);\n    ftinst::S _sp("solve_ports");\n',
        ),
        (
            "    transpose_in_place(Z.data(), nb);\n",
            '    { ftinst::S _s("transpose_in_place"); transpose_in_place(Z.data(), nb); }\n',
        ),
    ],
)
patch(
    "_nec5_bspline_printout_core.cpp",
    [
        (
            "    std::vector<cd> Z;\n    if (!fr.buried) {",
            '    ftinst::S *_fill = new ftinst::S("fill_front");\n    std::vector<cd> Z;\n    if (!fr.buried) {',
        ),
        (
            "    if (Z_out) *Z_out = Z;\n",
            "    delete _fill;\n    if (Z_out) *Z_out = Z;\n",
        ),
    ],
)
print("patched")
