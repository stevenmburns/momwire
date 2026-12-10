"""HCA3 probe A1: is the small-R1 floor the D2 kernel's cancellation?

D2 = 2/(k1^2 g2 + k2^2 g1) - 2/(g2 (k1^2+k2^2)) loses (lam/k)^2 digits at large
lam (both terms ~ 1/lam, the difference ~ c3/lam^3).  Algebraically
  D2 = 2 k2^2 (k1^2 - k2^2) / [(g1+g2) (k1^2 g2 + k2^2 g1) g2 (k1^2+k2^2)]
  D1 = 2 (k1^2 g2 - k2^2 g1) / [(g1+g2) g2 (k1^2+k2^2)]
with no subtraction.  Runs momwire's PYTHON evaluator (same contours) with the
shipped and the stable kernel against REF-M (mpmath 30 digits).
usage: probeA1.py out30-*.json"""
import glob, json, sys
import numpy as np
from momwire import _sommerfeld as S

F = 7e6; EPS0 = 8.8541878188e-12; MU0 = 1.25663706127e-6
K2 = 2 * np.pi * F / 299.8e6; OMEGA = K2 / np.sqrt(EPS0 * MU0); CM = OMEGA * MU0 / (4 * np.pi)
EPS_T = complex(13, -0.005 / (OMEGA * EPS0))
_orig = S._d12


def d12_stable(lam, k1, k2):
    g1 = S._gamma(lam, k1); g2 = S._gamma(lam, k2)
    k1s = k1 * k1; k2s = k2 * k2; ks = k1s + k2s
    q = k1s * g2 + k2s * g1
    s = g1 + g2
    d1 = 2.0 * (k1s * g2 - k2s * g1) / (s * g2 * ks)
    d2 = 2.0 * k2s * (k1s - k2s) / (s * q * g2 * ks)
    return d1, d2, g2


def assemble(six, r1):
    k1s = K2 * K2 * EPS_T; k2s = K2 * K2
    c1 = -1j * OMEGA * MU0 / (4 * np.pi * k2s)
    cp = c1 * r1 * np.exp(1j * K2 * r1)
    v_rr, v_zz, v_rz, v_r1, v, u = six
    return np.array([cp * k1s * v_rz, cp * k1s * (v_zz + k2s * v), cp * k2s * (v_rr + u), -cp * k2s * (v_r1 + u)])


def main():
    rows = []
    for pat in sys.argv[1:]:
        for fn in sorted(glob.glob(pat)):
            for r in json.load(open(fn))["res"]:
                rows.append((r["rho"], r["h"], np.array([complex(*v) for v in r["surf"]])))
    rows.sort(key=lambda t: (np.hypot(t[0], t[1]), np.arctan2(t[1], t[0])))
    print("  R1[m]    theta  | J-ship    H-ship    J-stab    H-stab   (|dS|/|cm| vs REF-M)")
    for rho, h, ref in rows:
        r1, th = np.hypot(rho, h), np.arctan2(h, rho)
        out = []
        for d12 in (_orig, d12_stable):
            S._d12 = d12
            for form in ("J", "H"):
                try:
                    with np.errstate(all="ignore"):
                        six = S._six_integrals(EPS_T, K2, rho, h, rtol=1e-12, form=form)
                    out.append(np.max(np.abs(assemble(six, r1) - ref)) / CM)
                except Exception:
                    out.append(np.nan)
        S._d12 = _orig
        print(f"{r1:9.3e} {th:7.4f} | " + " ".join(f"{x:9.2e}" for x in out), flush=True)


if __name__ == "__main__":
    main()
