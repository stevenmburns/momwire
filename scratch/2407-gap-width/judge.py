# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
"""The options against mesh-converged drawn gaps of the SAME stated width.
judge.py [cells]  -> judge.csv and the memo-format table on stdout."""

import csv
import glob
import sys
import numpy as np
from common import CASES

LOW = ("dipole", "offcentre", "loop", "monopole", "sommerfeld")
HIGH = ("fullwave", "endfed", "halfloop", "fullmono")
SOIL = ("buried", "buried7")
ref = {}
unc = {}
for f in glob.glob("ref*_*.csv"):
    for r in csv.DictReader(open(f)):
        k = (r["case"], float(r["a"]), int(float(r["g_over_a"])))
        z = 1 / complex(float(r["G"]), float(r["B"]))
        if k in ref:
            unc[k] = abs(z - ref[k]) / abs(z)
        ref[k] = z
Y = {}
for f in glob.glob("arms_*.csv"):
    for r in csv.DictReader(open(f)):
        Y[r["case"], float(r["a"]), int(r["m"]), r["spelling"], r["model"]] = (
            1 / complex(float(r["G"]), float(r["B"])),
            float(r["h_over_a"]),
        )
print(
    "reference uncertainty: median %.1e worst %.1e"
    % (np.median(list(unc.values())), max(unc.values())),
    max(unc, key=unc.get),
)
rows = []
for (c, a, m, sp, mo), (z, ha) in Y.items():
    if mo != "smooth":
        continue
    for g in (1, 2, 5, 10):
        if (c, a, g) not in ref:
            continue
        R = ref[c, a, g]
        e = lambda q: 100 * abs(q - R) / abs(R)
        get = lambda x: Y[c, a, m, sp, x][0]
        ex = get("break") if ha >= (8 if sp == "centre" else 4) else z
        d = dict(
            case=c,
            a=a,
            m=m,
            sp=sp,
            ha=ha,
            g=g,
            today=e(z),
            brk=e(get("break")),
            guard=e(ex),
            gap=e(get(f"gap{g}")),
            gap2=e(get("gap2")),
        )
        for n, q in (
            ("today", z),
            ("brk", get("break")),
            ("guard", ex),
            ("gap", get(f"gap{g}")),
        ):
            if (c, a, m * 3, sp, "smooth") in Y:
                h3 = Y[c, a, m * 3, sp, "smooth"][1]
                q3 = Y[
                    c,
                    a,
                    m * 3,
                    sp,
                    {
                        "today": "smooth",
                        "brk": "break",
                        "gap": f"gap{g}",
                        "guard": "break"
                        if h3 >= (8 if sp == "centre" else 4)
                        else "smooth",
                    }[n],
                ][0]
                d["step_" + n] = 100 * abs(q3 - q) / abs(q3)
        rows.append(d)
w = csv.DictWriter(open("judge.csv", "w", newline=""), list(max(rows, key=len)))
w.writeheader()
w.writerows(rows)
classes = [
    ("ordinary h/a>=8", LOW, 1, 0),
    ("high-Z h/a>=8", HIGH, 1, 0),
    ("buried h/a>=8", SOIL, 1, 0),
    ("ordinary h/a<8", LOW, 0, 0),
    ("high-Z h/a<8", HIGH, 0, 0),
    ("buried h/a<8", SOIL, 0, 0),
]
st = lambda v: f"{np.median(v):5.2f}/{max(v):5.1f}" if len(v) else "     -     "
for ms in ((1, 3), (9,)):
    for g in (1, 2, 5, 10):
        print(
            f"\nmeshes {ms}, reference gap {g} radii, segment-centre feed: |dZ|/|Z| % median / worst"
        )
        print(
            f"{'':18s}   n  {'today':>11s} {'break':>11s} {'h/a>=8 rule':>11s} {'feed_gap':>11s}   cells better than today / than break / worst loss to each"
        )
        for n, cs, hi, _ in classes:
            s = [
                r
                for r in rows
                if r["case"] in cs
                and r["sp"] == "centre"
                and r["m"] in ms
                and r["g"] == g
                and (r["ha"] >= 8) == bool(hi)
            ]
            if not s:
                continue
            print(
                f"{n:18s} {len(s):3d}  "
                + " ".join(
                    st([r[k] for r in s]) for k in ("today", "brk", "guard", "gap")
                )
                + f"   {sum(r['gap'] < r['today'] for r in s)}/{sum(r['gap'] < r['brk'] for r in s)}   {max(r['gap'] - r['today'] for r in s):+.2f} {max(r['gap'] - r['brk'] for r in s):+.2f}"
            )
print(
    "\nsame antenna drawn three ways (centre, knot, split), spread % , x1 and x3; and x1->x3 step"
)
for n, cs, hi, _ in classes:
    out = []
    for k in ("smooth", "break", "gap2"):
        v = []
        for c in cs:
            for a in (2e-5, 2e-4, 1e-3, 3e-3, 1e-2):
                for m in (1, 3):
                    zz = [
                        Y[c, a, m, sp, k]
                        for sp in ("centre", "knot", "split")
                        if (c, a, m, sp, k) in Y
                    ]
                    if len(zz) > 1 and (zz[0][1] >= 8) == bool(hi):
                        v.append(
                            100
                            * max(abs(p[0] - q[0]) for p in zz for q in zz)
                            / abs(zz[0][0])
                        )
        out.append(st(v))
    s = [
        r
        for r in rows
        if r["case"] in cs
        and r["sp"] == "centre"
        and r["m"] == 1
        and r["g"] == 2
        and (r["ha"] >= 8) == bool(hi)
    ]
    print(
        f"{n:18s} drawing: today {out[0]} break {out[1]} gap {out[2]}   step: "
        + " ".join(
            k + " " + st([r["step_" + k] for r in s if "step_" + k in r])
            for k in ("today", "brk", "guard", "gap")
        )
    )
if len(sys.argv) > 1:
    for r in sorted(rows, key=lambda r: (r["case"], r["sp"], r["a"], r["m"])):
        if r["g"] == 2 and r["sp"] == sys.argv[1]:
            print(
                f"{r['case']:10s} a={r['a']:<6g} x{r['m']} h/a {r['ha']:7.2f} "
                + " ".join(f"{k} {r[k]:6.2f}" for k in ("today", "brk", "gap"))
            )
