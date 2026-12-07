"""momwire#2256 reuse_values: instrument a COPY of `_bspline_fill_core.cpp`
for the region shim's phase (measurement only, never committed to src/).

    inst.py PATH/_bspline_fill_core.cpp

`reuse_values` calls the shim's `ompshim_phase(1)` on entry and `(0)` on
every exit, looked up with dlsym, so the build runs unchanged without the
shim preloaded.
"""

import sys

p = sys.argv[1]
s = open(p).read()
hook = """#include <dlfcn.h>
namespace { void rv_phase(int on) {
    static void (*f)(int) = reinterpret_cast<void (*)(int)>(dlsym(RTLD_DEFAULT, "ompshim_phase"));
    if (f) f(on);
} }
"""
inc = '#include "_bspline_fill_core.h"\n'
s = s.replace(inc, inc + hook, 1)
a = (
    "                                  const FillParams &fp, const EK &ek) {\n"
    "    const pair_reuse::FamilyPlan &f = plan.fam.at(0);\n"
)
assert s.count(a) == 1
s = s.replace(
    a, a + "    rv_phase(1);\n    struct RvEnd { ~RvEnd() { rv_phase(0); } } rv_end;\n"
)
open(p, "w").write(s)
print("ok")
