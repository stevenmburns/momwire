"""momwire#2253: a memray capture's high-water mark, by allocation site.

    hwm.py CAPTURE.bin [--top 15] [--depth 12]

Prints the peak heap, then the records live at the peak grouped by their
innermost frames inside momwire (native or Python), largest first. Reads the
capture through `memray.FileReader` (no TUI).
"""

from __future__ import annotations

import argparse
from collections import defaultdict

from memray import FileReader


def site(rec, depth):
    frames = []
    try:
        stack = list(rec.hybrid_stack_trace(max_stacks=60))
    except Exception:  # noqa: BLE001 - a capture without native frames
        stack = list(rec.stack_trace(max_stacks=60))
    for fn, file, line in stack:
        if "momwire" in (file or "") or "_core" in (fn or "") or "mw899" in (fn or ""):
            frames.append(f"{fn.split('(')[0][-60:]}:{line}")
        if len(frames) >= depth:
            break
    return " <- ".join(frames) or (stack[0][0] if stack else "?")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--depth", type=int, default=4)
    a = ap.parse_args()
    r = FileReader(a.capture)
    print(f"peak heap {r.metadata.peak_memory / 2**20:,.1f} MiB")
    by = defaultdict(lambda: [0, 0])
    for rec in r.get_high_watermark_allocation_records(merge_threads=True):
        k = site(rec, a.depth)
        by[k][0] += rec.size
        by[k][1] += rec.n_allocations
    for k, (b, n) in sorted(by.items(), key=lambda kv: -kv[1][0])[: a.top]:
        print(f"{b / 2**20:10.1f} MiB {n:8d}  {k}")


if __name__ == "__main__":
    main()
