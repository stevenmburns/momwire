"""momwire#2256: wall timers in a COPY of `_bspline_fill_core.cpp` (never the
tree itself): outermost `offedge` calls, split-block zero-fills, `place`, and
the kernel call. Printed to stderr at exit as INST lines.

usage: inst.py PATH/_bspline_fill_core.cpp
"""

import sys

p = sys.argv[1]
s = open(p).read()
hdr = r"""
#include <omp.h>
namespace mwinst {
struct T {
    double v[8] = {0};
    long c[8] = {0};
    ~T() {
        const char *nm[8] = {"offedge_top", "zero_out", "place", "leaf", "x4", "x5", "x6", "x7"};
        for (int i = 0; i < 8; i++)
            if (c[i]) std::fprintf(stderr, "INST %-12s %10.3f ms n=%ld\n", nm[i], v[i] * 1e3, c[i]);
    }
};
static T t;
static int depth = 0;
struct S {
    int k;
    double t0;
    S(int k_) : k(k_), t0(omp_get_wtime()) {}
    ~S() { t.v[k] += omp_get_wtime() - t0; t.c[k]++; }
};
}  // namespace mwinst
"""
a = "namespace mw {\nnamespace bspline {"
assert a in s
s = s.replace(a, hdr + a, 1)
a = "           const std::vector<size_t> &cj, int nd) {\n"
assert a in s
s = s.replace(a, a + "    mwinst::S _s(2);\n", 1)
# the base tree's signature, or the head's (momwire#2256 added `dst`)
for a in (
    "              const EK &ek, const Ladder &ladder) {\n    constexpr bool CPLX",
    "              const EK &ek, const Ladder &ladder, const Dst *dst) {\n    constexpr bool CPLX",
):
    if a in s:
        break
i = s.index(a)
j = s.index("{", i) + 1
s = (
    s[:j]
    + "\n    struct DG { bool top; double t0; DG() : top(mwinst::depth == 0), t0(omp_get_wtime()) { mwinst::depth++; } ~DG() { mwinst::depth--; if (top) { mwinst::t.v[0] += omp_get_wtime() - t0; mwinst::t.c[0]++; } } } _dg;\n"
    + s[j:]
)
a = "Block out(static_cast<size_t>(nd * nd) * Ni * Nj);"
print("zero sites", s.count(a))
s = s.replace(
    a,
    "Block out = [&] { mwinst::S _z(1); return Block(static_cast<size_t>(nd * nd) * Ni * Nj); }();",
)
a = "    const CF li = borrow(si.l"
assert a in s
s = s.replace(a, "    mwinst::S _leaf(3);\n" + a, 1)
open(p, "w").write(s)
