import re
def zlog(log, prefix):
    for l in open(log):
        if l.startswith(prefix + " "):
            m = re.search(r"Z=(\S+) (\S+)", l)
            return complex(float(m.group(1)), float(m.group(2)))
def ladder_first(deck):
    Z = {}
    for l in open(f"ref2-{deck}.log"):
        m = re.match(r"ref2-\S+-t1e-11-f(\S+) .*Z=(\S+) (\S+)", l)
        if m and m.group(1) not in Z:
            Z[m.group(1)] = complex(float(m.group(2)), float(m.group(3)))
    return Z
hca = {"rf16": ("hca-rf16.log", "hca-rf16-A-t9"), "rf32": ("hca-rf32.log", "hca-rf32-A-t9"), "rf64": ("hca-rf64.log", "hca-rf64-A-t9"),
       "sr32-gn2": ("hca-sr32-gn2.log", "hca-sr32-gn2-A-t9"), "dip01-gn2": ("hca-dip01-gn2.log", "hca-dip01-gn2-k2-t9"),
       "sea16": ("hca-sea16.log", "hca-sea16-B-t9"), "loss80": ("hca-loss80.log", "hca-loss80-A-t9")}
t10 = {"rf16": "hca-rf16-A-t10", "rf32": "hca-rf32-A-t10", "sr32-gn2": "hca-sr32-gn2-A-t10", "dip01-gn2": "hca-dip01-gn2-k2-t10", "sea16": "hca-sea16-B-t10", "loss80": "hca-loss80-A-t10"}
n58 = {"rf16": "hca-rf16-A-n58", "rf32": "hca-rf32-A-n58", "sr32-gn2": "hca-sr32-gn2-A-n58", "dip01-gn2": "hca-dip01-gn2-k2-n58", "sea16": "hca-sea16-B-n58", "loss80": "hca-loss80-A-n58"}
for d, (lg, tag) in hca.items():
    Z = ladder_first(d)
    fs = sorted(Z, key=float, reverse=True)
    zs = [Z[f] for f in fs]
    diffs = [abs(zs[i + 1] - zs[i]) for i in range(len(zs) - 1)]
    ratios = [diffs[i] / diffs[i + 1] for i in range(len(diffs) - 1)]
    z0 = Z["0.125"]
    zx = z0 + (z0 - Z["0.25"]) / 7
    h = zlog(lg, tag)
    tm = abs(zlog(lg, t10[d]) - h) / abs(h) if d in t10 else float("nan")
    nm = abs(zlog(lg, n58[d]) - h) / abs(h) if d in n58 else float("nan")
    print(f"{d}: REF2(f=.125) {z0.real:.7f}{z0.imag:+.7f}j ratios {' '.join('%.1f' % r for r in ratios)} last-diff/|Z| {diffs[-1]/abs(z0):.1e}")
    print(f"   REF2x {zx.real:.7f}{zx.imag:+.7f}j | HCA {h.real:.7f}{h.imag:+.7f}j | HCA vs REF2x {abs(h-zx)/abs(zx):.1e} vs f.125 {abs(h-z0)/abs(z0):.1e} | tau9->10 {tm:.1e} noise5e-8 {nm:.1e}")
    if d == "sea16":
        print("   sea ladder", {f: "%.7f%+.7fj" % (Z[f].real, Z[f].imag) for f in fs})
