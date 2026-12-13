"""momwire#2296 probe 3: which corpus decks the close-pair correction
touches, how much their printed answers move, and its fill-time cost.

For each deck: the bs2 printout (the launcher's Python route) with the
correction on and off; whether any byte differs, and the largest relative
change of the printed feed impedances. Then wall time of the two renders
(median of 5) on a few named decks.

    python probe3.py census DECK_DIR...
    python probe3.py timing DECK...
"""

from __future__ import annotations

import statistics
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, "scripts/core_split")
import printout_compare as pc  # noqa: E402

from momwire import _bspline_close_pairs as cp  # noqa: E402


def render(text, on):
    cp.ENABLED = on
    try:
        return pc.python_printout(text, basis="bs2")
    finally:
        cp.ENABLED = True


def zs(out):
    vals = []
    for line in out.split(b"\r\n"):
        f = line.split()
        if len(f) >= 9 and f[0].isdigit() and f[1].isdigit() and f[2].isdigit():
            try:
                vals.append(complex(float(f[7]), float(f[8])))
            except ValueError:
                pass
    return vals


def census(dirs):
    decks = sorted(
        p
        for d in dirs
        for p in Path(d).glob("*")
        if p.suffix.lower() in (".nec", ".deck", ".inp")
    )
    moved = 0
    for p in decks:
        t = p.read_bytes().decode("latin-1")
        try:
            a, b = render(t, True), render(t, False)
        except Exception as e:  # noqa: BLE001 - a census row, not a gate
            print(f"{p}: error {type(e).__name__}", flush=True)
            continue
        if a == b:
            continue
        moved += 1
        za, zb = zs(a), zs(b)
        rel = max(
            (abs(x - y) / abs(y) for x, y in zip(za, zb) if abs(y) > 0),
            default=float("nan"),
        )
        print(
            f"{p}: MOVED, feed Z max rel change {rel:.3e} ({len(za)} feed rows)",
            flush=True,
        )
    print(f"decks {len(decks)}, moved {moved}")


def timing(decks):
    for p in decks:
        t = Path(p).read_bytes().decode("latin-1")
        out = {}
        for on in (False, True, False, True):
            ts = []
            for _ in range(5):
                t0 = time.perf_counter()
                render(t, on)
                ts.append(time.perf_counter() - t0)
            out.setdefault(on, []).extend(ts)
        off, onv = statistics.median(out[False]), statistics.median(out[True])
        print(
            f"{p}: off {off:.3f} s, on {onv:.3f} s, delta {onv - off:+.3f} s ({(onv / off - 1) * 100:+.1f} %)",
            flush=True,
        )


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    {"census": census, "timing": timing}[sys.argv[1]](sys.argv[2:])
