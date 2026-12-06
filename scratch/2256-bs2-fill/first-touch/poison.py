"""momwire#2256 item 4 coverage gate: in a COPY of the head tree, a reused
block handed out inside a WrittenWhole scope (where the head skips the
zeroing) is filled with 0xFF bytes (every double a NaN) instead, and the
handouts are counted to stderr at exit. If any element of such a block were
read before it is written, the NaN would reach Z and the printout."""

import sys

p = sys.argv[1] + "/src/momwire/_mw_nd_recycle.h"
s = open(p).read()
a = "            if (!WrittenWhole::active()) zero(h.ptr, bytes);\n"
assert s.count(a) == 1
b = (
    "            if (!WrittenWhole::active()) {\n"
    "                zero(h.ptr, bytes);\n"
    "            } else {\n"
    "                std::memset(h.ptr, 0xFF, bytes);\n"
    "                poison_count()++;\n"
    "                poison_bytes() += bytes;\n"
    "            }\n"
)
s = s.replace(a, b)
a = "class RecyclingHost final : public Host {\n  public:\n"
assert s.count(a) == 1
b = a + (
    '    struct PoisonReport { ~PoisonReport() { std::fprintf(stderr, "POISONED %ld blocks %.1f MB\\n", poison_count(), poison_bytes() / 1e6); } };\n'
    "    static long &poison_count() { static long n = 0; static PoisonReport r; (void)r; return n; }\n"
    "    static double &poison_bytes() { static double b = 0; return b; }\n"
)
s = s.replace(a, b)
s = s.replace("#include <cstring>", "#include <cstring>\n#include <cstdio>", 1)
open(p, "w").write(s)
print("poisoned", p)
