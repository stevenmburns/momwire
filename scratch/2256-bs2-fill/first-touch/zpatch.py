"""momwire#2256 item 4 gate: print an FNV-1a hash of each solve's Z (the
operator bspline_solve_front hands the factor) to stderr, in a COPY of a
tree. The same patch goes into the base and the head copies."""

import sys

p = sys.argv[1] + "/src/momwire/_nec5_bspline_printout_core.cpp"
s = open(p).read()
a = "    if (Z_out) *Z_out = Z;\n"
assert s.count(a) == 1
b = (
    "    {\n"
    "        std::uint64_t h = 1469598103934665603ULL;\n"
    "        const unsigned char *zb = reinterpret_cast<const unsigned char *>(Z.data());\n"
    "        for (std::size_t q = 0; q < Z.size() * sizeof(cd); q++) { h ^= zb[q]; h *= 1099511628211ULL; }\n"
    '        std::fprintf(stderr, "ZHASH n=%zu %016llx\\n", Z.size(), static_cast<unsigned long long>(h));\n'
    "    }\n"
) + a
s = s.replace(a, b)
if "#include <cstdio>" not in s:
    s = s.replace("#include <chrono>", "#include <chrono>\n#include <cstdio>", 1)
open(p, "w").write(s)
print("zpatched", p)
