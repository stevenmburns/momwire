"""HCA3: env-gated evaluator fixes (MW_HCA3_EVFIX bit 1 stable D1/D2, bit 2 graded
Hankel tail start; MW_HCA3_SWITCH = the Bessel/Hankel ratio). Unset = shipped."""
import os
os.chdir(os.path.expanduser("~/mw-hca3"))

p = "src/momwire/_somm_six_lanes_inline.h"; s = open(p).read()
old = """    const C g2ks = cmul(g2, cset1(k1s + k2s));
    const C d1 = csub(cdiv(2.0, cadd(g1, g2)), cdiv(cset1(2.0 * k2s), g2ks));
    const C d2 = csub(cdiv(2.0, cmul_add(cset1(k1s), g2, cmul(cset1(k2s), g1))),
                      cdiv(2.0, g2ks));
    const C e = cexp(cscale(h, cneg(g2)));"""
new = """    const C g2ks = cmul(g2, cset1(k1s + k2s));
    C d1, d2;
    if (hca3_evfix() & 1) {
        // STUDY hca3-1209: NEC eqs 154-155 without the subtraction. D2 as coded
        // is a difference of two ~1/lam terms equal to c3/lam^3 (loses
        // (lam/k)^2 digits); over one denominator
        //   D1 = 2 (k1^2 g2 - k2^2 g1) / ((g1+g2) g2 (k1^2+k2^2))
        //   D2 = 2 k2^2 (k1^2-k2^2) / ((g1+g2)(k1^2 g2 + k2^2 g1) g2 (k1^2+k2^2)).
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
    const C e = cexp(cscale(h, cneg(g2)));"""
assert s.count(old) == 1; s = s.replace(old, new)
hdr = """// STUDY hca3-1209: MW_HCA3_EVFIX bit 1 = stable D1/D2, bit 2 = the Hankel
// tails' first step graded to the distance from {k1, k2, 0}. Unset = shipped.
inline int hca3_evfix() {
    static const int v = [] { const char *e = std::getenv("MW_HCA3_EVFIX"); return e ? std::atoi(e) : 0; }();
    return v;
}
inline double hca3_switch() {  // Bessel form iff rho < ratio * h (shipped 2)
    static const double v = [] { const char *e = std::getenv("MW_HCA3_SWITCH"); return e ? std::atof(e) : 2.0; }();
    return v;
}

namespace somm_six_lanes {"""
assert s.count("namespace somm_six_lanes {") == 1
s = s.replace("namespace somm_six_lanes {", hdr, 1)
s = s.replace('#include "_somm_lanes_inline.h"', '#include "_somm_lanes_inline.h"\n#include <cstdlib>', 1)
open(p, "w").write(s)

p = "src/momwire/_somm_kernel_core.cpp"; s = open(p).read()
old = """    const cd d1 = mw_cdiv::div(2.0, g1 + g2) - mw_cdiv::div(2.0 * k2s, g2ks);
    const cd d2 = mw_cdiv::div(2.0, mw_fma::mul_add(k1s, g2, mul(k2s, g1))) -
                  mw_cdiv::div(2.0, g2ks);
    const cd e = std::exp(-g2 * c.h);"""
new = """    cd d1, d2;
    if (hca3_evfix() & 1) {  // STUDY hca3-1209: see the lanes twin
        const cd den1 = mul(g1 + g2, g2ks);
        d1 = mw_cdiv::div(2.0 * (mul(k1s, g2) - mul(k2s, g1)), den1);
        d2 = mw_cdiv::div(2.0 * mul(k2s, k1s - k2s),
                          mul(den1, mw_fma::mul_add(k1s, g2, mul(k2s, g1))));
    } else {
        d1 = mw_cdiv::div(2.0, g1 + g2) - mw_cdiv::div(2.0 * k2s, g2ks);
        d2 = mw_cdiv::div(2.0, mw_fma::mul_add(k1s, g2, mul(k2s, g1))) -
             mw_cdiv::div(2.0, g2ks);
    }
    const cd e = std::exp(-g2 * c.h);"""
assert s.count(old) == 1; s = s.replace(old, new)
old = "    const bool use_bessel = (form == 0) ? (rho < 2.0 * h) : (form == 1);"
assert s.count(old) == 1
s = s.replace(old, "    const bool use_bessel = (form == 0) ? (rho < hca3_switch() * h) : (form == 1);")
old = """        total += tail(c, d, dir_right, panel, rtol, ref, p0);
        total -= tail(c, a, dir_left, panel, rtol, ref, p0);"""
new = """        double p0r = p0, p0l = p0;
        if (hca3_evfix() & 2) {
            // STUDY hca3-1209: d sits ~1.6 % of |k1| from the k1 branch point;
            // one 24-point rule 0.5 kmax long next to it is the Hankel form's
            // 1/R1 floor (integrands 0/3 carry H1(2)(x)/x ~ 1/x^2). Grade the
            // first step to the nearest singular point, then double as shipped.
            auto dist = [&](cd z) {
                return std::min({std::abs(z - k1), std::abs(z - k2), std::abs(z)});
            };
            p0r = std::min(p0, dist(d));
            p0l = std::min(p0, dist(a));
        }
        total += tail(c, d, dir_right, panel, rtol, ref, p0r);
        total -= tail(c, a, dir_left, panel, rtol, ref, p0l);"""
assert s.count(old) == 1; s = s.replace(old, new)
open(p, "w").write(s)

p = "src/momwire/_somm_below_six_inline.h"; s = open(p).read()
old = """    d1 = mw_cdiv::div(2.0, g1 + g2) - mw_cdiv::div(2.0 * k2s, g2ks);
    d2 = mw_cdiv::div(2.0, mw_fma::mul_add(k1s, g2, mw_fma::mul(k2s, g1))) -
         mw_cdiv::div(2.0, g2ks);
}"""
new = """    if (hca3_evfix_below() & 1) {  // STUDY hca3-1209: stable D1/D2 (_somm_six_lanes_inline.h)
        const cd den1 = mw_fma::mul(g1 + g2, g2ks);
        d1 = mw_cdiv::div(2.0 * (mw_fma::mul(k1s, g2) - mw_fma::mul(k2s, g1)), den1);
        d2 = mw_cdiv::div(2.0 * mw_fma::mul(k2s, k1s - k2s),
                          mw_fma::mul(den1, mw_fma::mul_add(k1s, g2, mw_fma::mul(k2s, g1))));
        return;
    }
    d1 = mw_cdiv::div(2.0, g1 + g2) - mw_cdiv::div(2.0 * k2s, g2ks);
    d2 = mw_cdiv::div(2.0, mw_fma::mul_add(k1s, g2, mw_fma::mul(k2s, g1))) -
         mw_cdiv::div(2.0, g2ks);
}"""
assert s.count(old) == 1; s = s.replace(old, new)
hdr = """// STUDY hca3-1209 (MW_HCA3_EVFIX bit 1), a twin of somm's reader so this
// header stands alone.
inline int hca3_evfix_below() {
    static const int v = [] { const char *e = std::getenv("MW_HCA3_EVFIX"); return e ? std::atoi(e) : 0; }();
    return v;
}

namespace mw568_below {"""
assert s.count("namespace mw568_below {") == 1
s = s.replace("namespace mw568_below {", hdr, 1)
s = s.replace("#include <complex>", "#include <complex>\n#include <cstdlib>", 1)
open(p, "w").write(s)
print("patched")
