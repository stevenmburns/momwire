# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
# the reference tool against common.finite_gap's own references
import drawnref as D

D.install()
import csv
from common import solve

R = {
    (r["case"], float(r["a"]), int(r["g_over_a"])): 1
    / complex(float(r["G"]), float(r["B"]))
    for c in ("dipole", "fullwave", "loop", "buried", "endfed")
    for r in csv.DictReader(open(f"ref_{c}.csv"))
}
for c, a, sp in (
    ("dipole", 1e-2, "centre"),
    ("fullwave", 1e-3, "centre"),
    ("loop", 3e-3, "knot"),
    ("buried", 3e-3, "centre"),
    ("endfed", 1e-3, "centre"),
    ("dipole", 3e-3, "split"),
):
    for m in (1, 3):
        D.BUILT.clear()
        y, h, _ = solve(c, a, sp, 1, "break", exact_kernel="auto")
        z = 1 / D.drawn_y(D.BUILT[0], 2.0, m)[0, 0]
        r = R[c, a, 2]
        print(
            c,
            a,
            sp,
            m,
            "ref tool %.3f%%" % (100 * abs(z - r) / abs(r)),
            "break %.2f%%" % (100 * abs(1 / y - r) / abs(r)),
        )
