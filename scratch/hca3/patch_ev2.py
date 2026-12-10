import os
os.chdir(os.path.expanduser("~/mw-hca3"))
p = "src/momwire/_contour_lanes_inline.h"; s = open(p).read()
old = """    const C g2ks = cmul(g2, cset1(k1s + k2s));
    const C d1 = csub(cdiv(2.0, cadd(g1, g2)), cdiv(cset1(2.0 * k2s), g2ks));
    const C d2 = csub(cdiv(2.0, cmul_add(cset1(k1s), g2, cmul(cset1(k2s), g1))),
                      cdiv(2.0, g2ks));
    const C e = cexp(cscale(h, cneg(g2)));
    const C x = cscale(rho, lam);
    const V nx = norm2(x);"""
new = """    const C g2ks = cmul(g2, cset1(k1s + k2s));
    C d1, d2;
    static const int hca3_fix = [] { const char *e = std::getenv("MW_HCA3_EVFIX"); return e ? std::atoi(e) : 0; }();
    if (hca3_fix & 1) {  // STUDY hca3-1209: stable D1/D2 (_somm_six_lanes_inline.h)
        const C den1 = cmul(cadd(g1, g2), g2ks);
        const C num1 = csub(cmul(cset1(k1s), g2), cmul(cset1(k2s), g1));
        d1 = cdiv(cadd(num1, num1), den1);
        d2 = cdiv(cset1(2.0 * k2s * (k1s - k2s)),
                  cmul(den1, cmul_add(cset1(k1s), g2, cmul(cset1(k2s), g1))));
    } else {
        d1 = csub(cdiv(2.0, cadd(g1, g2)), cdiv(cset1(2.0 * k2s), g2ks));
        d2 = csub(cdiv(2.0, cmul_add(cset1(k1s), g2, cmul(cset1(k2s), g1))),
                  cdiv(2.0, g2ks));
    }
    const C e = cexp(cscale(h, cneg(g2)));
    const C x = cscale(rho, lam);
    const V nx = norm2(x);"""
assert s.count(old) == 1; s = s.replace(old, new)
s = s.replace("#include <limits>", "#include <limits>\n#include <cstdlib>", 1)
open(p, "w").write(s)
print("ok")
