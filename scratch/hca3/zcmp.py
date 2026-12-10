"""zcmp.py A B [deck...]: |Z_A - Z_B| / |Z_B| from runs/<tag>-<deck>.err HCAZ lines."""
import sys
def z(tag, d):
    try:
        for l in open(f"runs/{tag}-{d}.err"):
            if l.startswith("HCAZ"):
                p = l.split(); return complex(float(p[3]), float(p[4]))
    except FileNotFoundError:
        return None
a, b = sys.argv[1], sys.argv[2]
for d in sys.argv[3:] or ["rf16", "rf32", "rf64", "sr32-gn2", "dip01-gn2", "sea16"]:
    za, zb = z(a, d), z(b, d)
    if za is None or zb is None:
        print(f"{d:10s} -"); continue
    print(f"{d:10s} {abs(za - zb) / abs(zb):9.2e}   {za.real:.9f}{za.imag:+.9f}j  vs  {zb.real:.9f}{zb.imag:+.9f}j")
