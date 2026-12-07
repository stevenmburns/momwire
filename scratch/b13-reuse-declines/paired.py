"""Paired, interleaved wall times of whole runs (B13 study).

    python paired.py --repeats 5 --out results.jsonl \
        --run NAME='ENV=.. cmd args' [--run ...]

Each round runs every NAME once, in a rotated order (round r starts at
name r mod n), so drift on the box falls on every config alike. Prints the
median, min and max wall per NAME and the medians' ratios to the first.
Commands run through bash; stdout and stderr are discarded.
"""

import argparse
import json
import statistics
import subprocess
import time

ap = argparse.ArgumentParser()
ap.add_argument("--repeats", type=int, default=5)
ap.add_argument("--out")
ap.add_argument("--run", action="append", required=True)
a = ap.parse_args()
runs = [r.split("=", 1) for r in a.run]
walls = {n: [] for n, _ in runs}
for r in range(a.repeats):
    order = runs[r % len(runs) :] + runs[: r % len(runs)]
    for name, cmd in order:
        t0 = time.perf_counter()
        p = subprocess.run(
            ["bash", "-c", cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        w = time.perf_counter() - t0
        walls[name].append(w)
        if a.out:
            with open(a.out, "a") as f:
                f.write(
                    json.dumps(dict(name=name, round=r, wall=w, rc=p.returncode)) + "\n"
                )
first = statistics.median(walls[runs[0][0]])
for name, _ in runs:
    w = walls[name]
    m = statistics.median(w)
    print(
        f"{name:28s} median {m:7.3f} s  min {min(w):7.3f}  max {max(w):7.3f}  ratio {m / first:.3f}"
    )
