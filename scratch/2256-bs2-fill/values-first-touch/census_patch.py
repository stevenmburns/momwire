"""momwire#2256: instrument a COPY of _bspline_fill_core.cpp so reuse_values
fills its buffer with a NaN sentinel first and counts survivors on return.
Measurement only, never committed to src/."""

import sys

p = sys.argv[1]
s = open(p).read()
a = """    auto out = std::make_shared<ClassValues>(static_cast<size_t>(f.classes) * dd);
    ClassValues &values = *out;
"""
assert s.count(a) == 1
s = s.replace(
    a,
    a
    + """    {
        uint64_t bits = 0x7ff4deadbeef2256ull;
        double sn;
        std::memcpy(&sn, &bits, 8);
        for (auto &v : values) v = cdouble(sn, sn);
    }
    struct RvCensus {
        const ClassValues &v; size_t dd; int64_t classes; bool image;
        ~RvCensus() {
            if (std::uncaught_exceptions()) { std::fprintf(stderr, "RVCENSUS threw\n"); return; }
            int64_t bad_el = 0, bad_cls = 0;
            for (size_t c = 0; c < static_cast<size_t>(classes); c++) {
                int64_t b = 0;
                for (size_t q = 0; q < dd; q++) {
                    uint64_t x, y; double re = v[c * dd + q].real(), im = v[c * dd + q].imag();
                    std::memcpy(&x, &re, 8); std::memcpy(&y, &im, 8);
                    if (x == 0x7ff4deadbeef2256ull || y == 0x7ff4deadbeef2256ull) b++;
                }
                bad_el += b; bad_cls += b > 0;
            }
            std::fprintf(stderr, "RVCENSUS classes=%lld elems=%lld image=%d unwritten_classes=%lld unwritten_elems=%lld\\n",
                         (long long)classes, (long long)(classes * (int64_t)dd), (int)image, (long long)bad_cls, (long long)bad_el);
            if (bad_el) std::abort();
        }
    } rv_census{values, dd, f.classes, reuse::has_image(plan)};
""",
    1,
)
s = s.replace(
    '#include "_bspline_fill_core.h"\n',
    '#include "_bspline_fill_core.h"\n#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n#include <exception>\n',
    1,
)
open(p, "w").write(s)
