# ruff: noqa: B023, E731 - study script, kept as it ran
"""The report's table: judge.csv, segment-centre feeds, median/worst % by class,
without `fullmono` (its first-segment feed sits h/2 above the plane, a
different PLACE from the base gap it is compared with)."""

import csv

import numpy as np

R = [r for r in csv.DictReader(open("judge.csv")) if r["sp"] == "centre"]
C = {
    "ordinary": ("dipole", "offcentre", "loop", "monopole", "sommerfeld"),
    "high-Z": ("fullwave", "endfed", "halfloop"),
    "buried": ("buried", "buried7"),
}
for ms in (("1", "3"), ("9",)):
    for g in ("2", "5", "10"):
        print(f"x{'+x'.join(ms)}, g {g}a: n | today | break | h/a>=8 rule | feed_gap")
        for n, cs in C.items():
            for lab, f in ((">=8", lambda h: h >= 8), ("<8", lambda h: h < 8)):
                q = [r for r in R if r["case"] in cs and r["m"] in ms and r["g"] == g]
                q = [r for r in q if f(float(r["ha"]))]
                col = lambda k: np.array([float(r[k]) for r in q])
                if not q:
                    continue
                t = " | ".join(
                    f"{np.median(col(k)):6.2f}/{max(col(k)):5.1f}"
                    for k in ("today", "brk", "guard", "gap")
                )
                w = (col("gap") - col("guard")).max()
                print(
                    f"  {n:8s} h/a{lab:3s} {len(q):3d} | {t} | worst loss to rule {w:+.2f}"
                )
