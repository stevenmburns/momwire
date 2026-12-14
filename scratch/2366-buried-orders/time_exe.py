"""momwire#2366: base-vs-change timing of `momwire-nec5-bs2` (the no-Python
standalone, MW_EXE_VARIANT=fat), paired and interleaved.

    python time_exe.py OUT.jsonl BASE_EXE CHANGE_EXE REPS DECK...

For each deck and each configuration (avx2 at T=8, sse2 at T=2 through
MOMWIRE_FORCE_VARIANT), one untimed run of each exe fills the Sommerfeld
store (a private directory per exe and configuration), then REPS rounds
alternate base and change. Each run reports MOMWIRE_TIMES' fill_ms and
total_ms and the process wall time; line 2 of the printout names the
variant that ran, and the row is refused if it is not the one asked for.
Run under `flock -x ~/timing.lock` with the 1-minute load under 0.5.
"""

import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

out, base, change, reps, *decks = sys.argv[1:]
reps = int(reps)
CONFIGS = [("avx2", 8), ("sse2", 2)]
TIMES = re.compile(r"(\w+)_ms=([0-9.]+)")


def run(exe, deck, variant, t, rt):
    env = dict(
        os.environ,
        MOMWIRE_THREADS=str(t),
        OMP_NUM_THREADS=str(t),
        OPENBLAS_NUM_THREADS=str(t),
        MOMWIRE_FORCE_VARIANT=variant,
        MOMWIRE_TIMES="1",
        MOMWIRE_SOMM_CACHE_DIR=str(rt / "somm"),
        XDG_RUNTIME_DIR=str(rt),
        TMPDIR=str(rt),
    )
    o = rt / "o.out"
    t0 = time.perf_counter()
    p = subprocess.run([exe, deck, str(o)], env=env, capture_output=True, text=True)
    wall = (time.perf_counter() - t0) * 1e3
    line = [ln for ln in p.stderr.splitlines() if ln.startswith("times:")]
    if p.returncode != 0 or not line:
        raise RuntimeError(f"{exe} {deck}: rc {p.returncode}\n{p.stderr[-2000:]}")
    stamp = o.read_text(encoding="latin-1").splitlines()[1].split()
    if stamp[-1] != variant:
        raise RuntimeError(f"{exe} ran {stamp}, asked {variant}")
    d = {k: float(v) for k, v in TIMES.findall(line[-1])}
    return dict(fill=d["fill"], total=d["total"], wall=wall)


for deck in decks:
    for variant, t in CONFIGS:
        rts = {
            s: Path(tempfile.mkdtemp(prefix=f"mwrt-{s[0]}", dir="/tmp"))
            for s in ("base", "change")
        }
        exes = {"base": base, "change": change}
        for s in exes:
            run(exes[s], deck, variant, t, rts[s])
        rows = {s: [] for s in exes}
        for _ in range(reps):
            for s in exes:
                rows[s].append(run(exes[s], deck, variant, t, rts[s]))
        rec = dict(deck=Path(deck).name, variant=variant, threads=t, reps=reps)
        for s in exes:
            for k in ("fill", "total", "wall"):
                rec[f"{s}_{k}"] = statistics.median(r[k] for r in rows[s])
            rec[f"{s}_runs"] = rows[s]
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"{rec['deck']:28s} {variant} T={t}  fill {rec['base_fill']:8.2f} -> "
            f"{rec['change_fill']:8.2f} ms  total {rec['base_total']:8.2f} -> "
            f"{rec['change_total']:8.2f} ms",
            flush=True,
        )
