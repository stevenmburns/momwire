# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
"""Drawn-gap references (see common.finite_gap) for the added cases, and a
1-radius gap for every case. Writes ref_<case>.csv / ref1_<case>.csv."""

import csv
import sys
from common import CASES, finite_gap

RADII = (2e-5, 2e-4, 1e-3, 3e-3, 1e-2)
case = sys.argv[1]
new = case in ("endfed", "halfloop", "fullmono")
fines = (1, 2) if CASES[case].get("soil") else (2, 3)
radii = (1e-3, 1e-2) if case == "buried7" else RADII
with open(f"ref{'' if new else '1'}_{case}.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow("case a g_over_a fine nseg G B".split())
    for a in radii:
        for g in (1, 2, 5, 10) if new else (1,):
            for f in fines:
                try:
                    y, r = finite_gap(case, a, g * a, 9, f)
                except Exception as ex:
                    print("REF", case, a, g, f, type(ex).__name__, str(ex)[:140])
                    continue
                w.writerow(
                    [case, a, g, f, r["nseg"], f"{y.real:.10e}", f"{y.imag:.10e}"]
                )
        fh.flush()
print("done", case, flush=True)
