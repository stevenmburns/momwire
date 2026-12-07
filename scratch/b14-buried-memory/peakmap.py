"""B14 (momwire#1173 U4/U5): what sets the PROCESS high-water mark.

    peakmap.py DECK.nec [--basis bspline] [--top 25] [--json OUT]

Serves DECK through the NEC-5 drop-in and brackets every call to a momwire
function (module-level functions and class methods of the modules named in
MODULES) with the kernel's VmHWM and VmRSS (/proc/self/status). A call
"raised the peak" when VmHWM after it exceeds VmHWM before it. The deepest
call that raised VmHWM to its FINAL value is where the process peak was set;
its chain of callers is printed, with RSS on entry and the HWM increase.

This is the process high-water mark, not a heap or tracemalloc peak: it sees
BLAS/LAPACK workspaces, C++ allocations and pages numpy never touches alike.
A function called more than CAP times stops being bracketed (overhead), so
attribution below it is coarse; the top-level phases are always bracketed.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib
import inspect
import json
import sys
import time
import warnings

MODULES = [
    "momwire.bspline",
    "momwire._below_interface",
    "momwire._crossing_fill",
    "momwire._near_interface",
    "momwire._lapack",
    "momwire._kcl_nullspace",
    "momwire._bspline_kernels",
    "momwire.dropin.nec5._serve",
    "momwire.sinusoidal",
    "momwire.sinusoidal_galerkin",
    "momwire._razor_class",
]
CAP = 400


def status():
    hwm = rss = 0
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                hwm = int(line.split()[1])
            elif line.startswith("VmRSS:"):
                rss = int(line.split()[1])
    return hwm, rss  # kB


PHASES: set[str] = set()
PHASE_OUT: list[tuple] = []  # (name, rss_in, phase_peak, rss_out, global_before)
GLOBAL = [0]


def reset_hwm():
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")


STACK: list[str] = []
RAISES: list[tuple] = []  # (path, hwm_before, hwm_after, rss_in, rss_out)
COUNT: dict[str, int] = {}


def wrap(name, fn):
    @functools.wraps(fn)
    def w(*a, **k):
        if name in PHASES:
            h0, r0 = status()
            GLOBAL[0] = max(GLOBAL[0], h0)
            reset_hwm()
            try:
                return fn(*a, **k)
            finally:
                h1, r1 = status()
                PHASE_OUT.append((name, r0, h1, r1, GLOBAL[0]))
                GLOBAL[0] = max(GLOBAL[0], h1)
        n = COUNT.get(name, 0) + 1
        COUNT[name] = n
        if n > CAP:
            return fn(*a, **k)
        h0, r0 = status()
        STACK.append(name)
        try:
            return fn(*a, **k)
        finally:
            h1, r1 = status()
            if h1 > h0:
                RAISES.append((tuple(STACK), h0, h1, r0, r1))
            STACK.pop()

    w.__b14_wrapped__ = True
    return w


def instrument():
    for mname in MODULES:
        try:
            m = importlib.import_module(mname)
        except ImportError:
            continue
        short = mname.rsplit(".", 1)[-1]
        for attr, obj in list(vars(m).items()):
            if inspect.isfunction(obj) and obj.__module__ == mname:
                setattr(m, attr, wrap(f"{short}.{attr}", obj))
            elif inspect.isclass(obj) and obj.__module__ == mname:
                for cattr, cobj in list(vars(obj).items()):
                    if cattr.startswith("__"):
                        continue
                    if isinstance(cobj, (staticmethod, classmethod)):
                        inner = cobj.__func__
                        if inspect.isfunction(inner):
                            setattr(
                                obj,
                                cattr,
                                type(cobj)(wrap(f"{obj.__name__}.{cattr}", inner)),
                            )
                    elif inspect.isfunction(cobj):
                        setattr(obj, cattr, wrap(f"{obj.__name__}.{cattr}", cobj))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("deck")
    ap.add_argument("--basis", default="bspline")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--json")
    ap.add_argument("--no-instrument", action="store_true")
    ap.add_argument(
        "--phase",
        action="append",
        default=[],
        help="reset VmHWM at entry of this wrapped name; report its own peak",
    )
    a = ap.parse_args()
    text = open(a.deck).read()
    h_import0, _ = status()
    from momwire.deck._nec5 import parse_nec5
    from momwire.dropin.nec5._serve import serve

    PHASES.update(a.phase)
    if not a.no_instrument:
        instrument()
    floor, _ = status()
    warnings.simplefilter("ignore")
    t = time.perf_counter()
    rd = serve(parse_nec5(text), basis=a.basis)
    wall = time.perf_counter() - t
    final, rss_end = status()
    if PHASES:
        final = max(final, GLOBAL[0])
        for name, r0, h1, r1, g in PHASE_OUT:
            print(
                f"PHASE {name}: rss_in {r0 / 1024:.1f} MB  own peak {h1 / 1024:.1f} MB "
                f"(+{(h1 - r0) / 1024:.1f} over entry)  rss_out {r1 / 1024:.1f} MB"
            )
    zin = [repr(complex(s.impedance)) for s in rd.sources]
    sha = hashlib.sha1("|".join(zin).encode()).hexdigest()[:12]
    import momwire

    print(f"deck {a.deck}  basis {a.basis}  wall {wall:.2f} s")
    print(f"momwire {momwire.__file__}")
    print(f"import floor {floor / 1024:.1f} MB  final VmHWM {final / 1024:.1f} MB")
    print(f"zin {zin}  sha {sha}")
    if not a.no_instrument:
        hit = [r for r in RAISES if r[2] == final]
        hit.sort(key=lambda r: -len(r[0]))
        print("\nchain that set the final peak (deepest first):")
        for path, h0, h1, r0, r1 in hit[: a.top]:
            print(
                f"  {' > '.join(path[-4:]):110s} rss_in {r0 / 1024:7.1f} "
                f"hwm {h0 / 1024:7.1f}->{h1 / 1024:7.1f} rss_out {r1 / 1024:7.1f}"
            )
        # biggest single raises anywhere (innermost only)
        print("\nlargest HWM raises by innermost call:")
        agg: dict[str, list] = {}
        for path, h0, h1, r0, r1 in RAISES:
            agg.setdefault(path[-1], [0, 0, 0])
            agg[path[-1]][0] = max(agg[path[-1]][0], h1)
            agg[path[-1]][1] += 1
        for k, (mx, n, _) in sorted(agg.items(), key=lambda kv: -kv[1][0])[: a.top]:
            print(f"  {k:60s} max hwm after {mx / 1024:8.1f} MB  raises {n}")
    if a.json:
        with open(a.json, "a") as f:
            f.write(
                json.dumps(
                    dict(
                        deck=a.deck,
                        basis=a.basis,
                        wall=wall,
                        floor_mb=floor / 1024,
                        peak_mb=final / 1024,
                        zin=zin,
                    )
                )
                + "\n"
            )


if __name__ == "__main__":
    sys.exit(main())
