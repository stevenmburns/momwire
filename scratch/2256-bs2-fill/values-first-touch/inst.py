"""momwire#2256: instrument a COPY of _bspline_fill_core.cpp with the region
shim phase around reuse_values (base or head signature). Measurement only."""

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
assert s.count(inc) == 1
s = s.replace(inc, inc + hook, 1)
i = s.index(" reuse_values(const reuse::Plan &plan, const Geometry &g,")
j = s.index("{\n", i) + 2
s = (
    s[:j]
    + "    rv_phase(1);\n    struct RvEnd { ~RvEnd() { rv_phase(0); } } rv_end;\n"
    + s[j:]
)
open(p, "w").write(s)
print("ok")
