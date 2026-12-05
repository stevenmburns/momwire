"""Temporary stage timers for the bs2 exe's tensor fill (never committed):
each stage writes `MW2249 <stage> <ms>` to stderr."""

import re
import sys
from pathlib import Path

root = Path(sys.argv[1]) / "src" / "momwire"
T = (
    "\n#include <chrono>\n#include <cstdio>\n"
    "namespace mw2249 { inline double now_ms() { return std::chrono::duration<double, std::milli>("
    "std::chrono::steady_clock::now().time_since_epoch()).count(); } }\n"
)

f = root / "_bspline_fill_core.cpp"
s = f.read_text()
s = s.replace(
    '#include "_bspline_fill_core.h"', '#include "_bspline_fill_core.h"' + T, 1
)
# reuse_values: groups vs same-edge
s = s.replace(
    "    const Segs img = image ? mirrored(g, fp.image_gz) : Segs();\n    for (const pair_reuse::Group &G : f.groups) {",
    "    const Segs img = image ? mirrored(g, fp.image_gz) : Segs();\n    const double t_g0 = mw2249::now_ms();\n    for (const pair_reuse::Group &G : f.groups) {",
    1,
)
s = s.replace(
    "    same_edge_class_values(plan, same_edge_arcs(g, seg_a), g.n_segs_total, fp.degree, fp.k, fp.n_qp_same_edge,\n                           fp.extended_kernel, values.data());\n    if (image && fp.held) {",
    '    const double t_g1 = mw2249::now_ms();\n    same_edge_class_values(plan, same_edge_arcs(g, seg_a), g.n_segs_total, fp.degree, fp.k, fp.n_qp_same_edge,\n                           fp.extended_kernel, values.data());\n    std::fprintf(stderr, "MW2249 groups %.3f\\nMW2249 same_edge_classes %.3f\\n", t_g1 - t_g0, mw2249::now_ms() - t_g1);\n    if (image && fp.held) {',
    1,
)
# tensor reuse: values vs assembly
s = s.replace(
    "    reuse::check_window(win);\n    assemble_Z_bspline_windowed_tiles(\n        [&win](const int64_t *rows, size_t nr, const int64_t *cols, size_t nc, cdouble *out) {\n            reuse::window_tile(win, rows, nr, cols, nc, out);\n        },\n        sa, pa, ta, na, na, 0, N, 0, N, omega, eps, mu, Za, 0);\n    return Z;",
    '    reuse::check_window(win);\n    const double t_a0 = mw2249::now_ms();\n    assemble_Z_bspline_windowed_tiles(\n        [&win](const int64_t *rows, size_t nr, const int64_t *cols, size_t nc, cdouble *out) {\n            reuse::window_tile(win, rows, nr, cols, nc, out);\n        },\n        sa, pa, ta, na, na, 0, N, 0, N, omega, eps, mu, Za, 0);\n    std::fprintf(stderr, "MW2249 assemble_windowed %.3f\\n", mw2249::now_ms() - t_a0);\n    return Z;',
    1,
)
assert s.count("MW2249") == 3, s.count("MW2249")
f.write_text(s)

# the fill without reuse's same-edge overwrite (`build_J_blocks`)
s = f.read_text()
old_se = "    std::vector<DoneEdge> done;\n"
assert s.count(old_se) == 1
s = s.replace(
    old_se,
    old_se
    + "    const double t_se0 = mw2249::now_ms();\n"
    + '    struct SeT { double t0; ~SeT() { std::fprintf(stderr, "MW2249 plain_same_edge %.3f\\n",'
    + " mw2249::now_ms() - t0); } } se_t{t_se0};\n",
    1,
)
f.write_text(s)

f = root / "_nec5_bspline_printout_core.cpp"
s = f.read_text()
s = re.sub(r"(#include [^\n]*\n)", lambda m: m.group(1) + T, s, count=1)
old = """        if (fp.plan && fp.degree <= 2) {
            Z = bspline::compute_Z_tensor_reuse(fr.geom, fr.basis, fr.radii, fp, fr.omega, BSPLINE_EPS, BSPLINE_MU);
        } else {
            const bspline::CArray J = bspline::build_J_blocks(fr.geom, fr.radii, fp);
            Z = bspline::assemble_Z(J, fr.basis, fr.geom, fr.omega, BSPLINE_EPS, BSPLINE_MU, np.dsyrk);
        }"""
new = """        const double t_f0 = mw2249::now_ms();
        if (fp.plan && fp.degree <= 2) {
            Z = bspline::compute_Z_tensor_reuse(fr.geom, fr.basis, fr.radii, fp, fr.omega, BSPLINE_EPS, BSPLINE_MU);
        } else {
            const bspline::CArray J = bspline::build_J_blocks(fr.geom, fr.radii, fp);
            const double t_j = mw2249::now_ms();
            Z = bspline::assemble_Z(J, fr.basis, fr.geom, fr.omega, BSPLINE_EPS, BSPLINE_MU, np.dsyrk);
            std::fprintf(stderr, "MW2249 build_J %.3f\\nMW2249 assemble_plain %.3f\\n", t_j - t_f0, mw2249::now_ms() - t_j);
        }
        std::fprintf(stderr, "MW2249 tensor_fill %.3f\\n", mw2249::now_ms() - t_f0);"""
assert old in s
s = s.replace(old, new, 1)
f.write_text(s)
print("patched")
