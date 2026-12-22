"""before/after evaluator dumps without the reference: timing, movement,
lanes == scalar, Python twin vs C++."""

import json
import sys

import numpy as np

a = json.load(open(sys.argv[1]))
b = json.load(open(sys.argv[2]))


def cx(v):
    return np.array([complex(*p) for p in v])


print(
    "| R1 | theta | form | auto 1e-6 ms before / after | forced-J 1e-9 ms before / after "
    "| after vs before (auto 1e-9) | lanes == scalar after | Python vs C++ after |"
)
print("|---|---|---|---|---|---|---|---|")
for ra, rb in zip(a["rows"], b["rows"]):
    r1 = np.hypot(ra["rho"], ra["h"])
    th = np.arctan2(ra["h"], ra["rho"])
    form = "J" if ra["rho"] < 2 * ra["h"] else "H"
    ref = cx(rb["auto9"])
    d = np.max(np.abs(ref - cx(ra["auto9"])) / np.abs(ref))
    pc = np.max(np.abs(cx(rb["python9"]) - ref) / np.abs(ref))
    same = np.array_equal(ref, cx(rb["auto9_scalar"]))
    print(
        f"| {r1:.0e} | {th:.2f} | {form} | {1e3 * ra['auto6_s']:.2f} / {1e3 * rb['auto6_s']:.2f} "
        f"| {1e3 * ra['bessel9_s']:.2f} / {1e3 * rb['bessel9_s']:.2f} | {d:.1e} | {same} | {pc:.1e} |"
    )
