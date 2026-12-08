"""Tabulate probe runs: per deck, off / on / ref Zin and |dZ|/|Z|."""

import json
import sys
from collections import defaultdict

rows = defaultdict(dict)
for path in sys.argv[1:]:
    for line in open(path):
        if not line.startswith("{"):
            continue
        d = json.loads(line)
        key = d.get("path", d["deck"]).replace("tests/fixtures/", "")
        mode = d["mode"].replace("+force", "")
        rows[key][mode] = d


def z(d):
    if not d or not d["z"]:
        return None
    r, i = d["z"][0]
    return complex(r, i)


def rel(a, b):
    return abs(a - b) / abs(b)


print(
    f"{'deck':58s} {'route':16s} {'Zin before (B1 off)':>26s} {'Zin after':>26s}"
    f" {'Zin ref (c x4)':>26s} {'before-ref':>9s} {'after-ref':>9s} {'after-before':>9s}"
)
for key in rows:
    r = rows[key]
    zo, zn, zr = z(r.get("off")), z(r.get("on")), z(r.get("ref"))
    rt = r.get("on", {}).get("routes", {})
    route = (
        "b1"
        if rt.get("b1")
        else ("forced?" if "+force" in r.get("on", {}).get("mode", "") else "declined")
    )
    if r.get("on") and "+force" in r["on"]["mode"]:
        route = "forced:b1" if rt.get("b1") else "not crossing"

    def f(x):
        return f"{x.real:.9f}{x.imag:+.9f}j" if x is not None else "-"

    def g(a, b):
        return f"{rel(a, b):.1e}" if a is not None and b is not None else "-"

    print(
        f"{key:58s} {route:16s} {f(zo):>26s} {f(zn):>26s} {f(zr):>26s} {g(zo, zr):>9s} {g(zn, zr):>9s} {g(zn, zo):>9s}"
    )
