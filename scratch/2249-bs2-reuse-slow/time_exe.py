"""Paired, interleaved timing of bs2 standalone executables, reuse off / on.

    python time_exe.py --exe NAME=PATH [--exe ...] --deck PATH[:STEPS] [...]
                       [--repeats 3] [--out results.jsonl]

Each deck is cut to STEPS frequencies (its FR card's count; the start and
step kept) when given. Per (deck, exe) the runs interleave off, on, off,
on, ...; each records wall, MOMWIRE_TIMES's fill_ms / total_ms, and the
printout's line 2-3 (what pair_reuse served). Prints the medians and the
on/off ratio of fill and total per step.
"""

import argparse
import json
import os
import statistics
import subprocess
import tempfile
import time
from pathlib import Path


def cut(text, steps):
    out = []
    for ln in text.splitlines():
        if ln.startswith("FR ") and steps:
            w = ln.split()
            w[2] = str(steps)
            ln = " ".join(w)
        out.append(ln)
    return "\n".join(out) + "\n"


def run(exe, deck_text, reuse, tmp):
    d = Path(tmp) / "deck.nec"
    d.write_text(deck_text)
    po = Path(tmp) / "out.txt"
    env = dict(os.environ, MOMWIRE_TIMES="1", MOMWIRE_X_PAIR_REUSE=str(reuse))
    t0 = time.perf_counter()
    p = subprocess.run([exe, str(d), str(po)], env=env, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    times = {}
    for ln in p.stderr.splitlines():
        if ln.startswith("times:"):
            for w in ln.split()[1:]:
                k, _, v = w.partition("=")
                times[k] = v
    lines = po.read_text(errors="replace").splitlines()
    return {
        "rc": p.returncode,
        "wall": wall,
        "fill_ms": float(times.get("fill_ms", "nan")),
        "total_ms": float(times.get("total_ms", "nan")),
        "runs": int(times.get("runs", "0")),
        "line2": lines[1] if len(lines) > 1 else "",
        "line3": lines[2] if len(lines) > 2 else "",
    }


ap = argparse.ArgumentParser()
ap.add_argument("--exe", action="append", required=True)
ap.add_argument("--deck", action="append", required=True)
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--out")
a = ap.parse_args()
exes = [e.split("=", 1) for e in a.exe]
rows = []
with tempfile.TemporaryDirectory(prefix="mwrt-") as tmp:
    os.environ.setdefault("MOMWIRE_PORTAL_RUNTIME_DIR", tmp)
    for spec in a.deck:
        path, _, steps = spec.partition(":")
        text = cut(Path(path).read_text(), int(steps) if steps else 0)
        for name, exe in exes:
            res = {0: [], 1: []}
            for _ in range(a.repeats):
                for reuse in (0, 1):
                    r = run(exe, text, reuse, tmp)
                    r.update(deck=Path(path).stem, exe=name, reuse=reuse)
                    res[reuse].append(r)
                    rows.append(r)
            med = {
                k: {
                    m: statistics.median(x[m] for x in res[k])
                    / max(res[k][0]["runs"], 1)
                    for m in ("fill_ms", "total_ms")
                }
                for k in (0, 1)
            }
            print(
                f"{Path(path).stem:12s} {name:10s} steps {res[0][0]['runs']:4d}  "
                f"fill/step off {med[0]['fill_ms']:8.2f} on {med[1]['fill_ms']:8.2f} "
                f"({med[1]['fill_ms'] / med[0]['fill_ms']:.3f})  "
                f"total/step off {med[0]['total_ms']:8.2f} on {med[1]['total_ms']:8.2f} "
                f"({med[1]['total_ms'] / med[0]['total_ms']:.3f})  | {res[1][0]['line3'].strip()}",
                flush=True,
            )
if a.out:
    with open(a.out, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
