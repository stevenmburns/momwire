"""Paired, interleaved timing of two bs2 executables (base, head) on decks,
reuse on: a fresh process per run (each builds its plans), the order
alternating each round, medians of the exe's own `times:` fill_ms and
total_ms (MOMWIRE_TIMES=1).

    python paired.py ROUNDS BASE_EXE HEAD_EXE DECK...
"""

import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

TIMES = re.compile(r"fill_ms=([0-9.]+).*total_ms=([0-9.]+)")
rounds, base, head = int(sys.argv[1]), sys.argv[2], sys.argv[3]
env = dict(os.environ, MOMWIRE_TIMES="1", MOMWIRE_X_PAIR_REUSE="1")


def run(exe, deck, work):
    r = subprocess.run(
        [exe, deck.name, "out.txt"], cwd=work, env=env, capture_output=True, check=True
    )
    m = TIMES.search(r.stderr.decode("latin-1"))
    return float(m[1]), float(m[2])


for deck in map(Path, sys.argv[4:]):
    work = Path(tempfile.mkdtemp(prefix="b20t-"))
    shutil.copy(deck, work / deck.name)
    for exe in (base, head):  # warm: the ground grid's disk cache, the page cache
        run(exe, deck, work)
    got = {base: [], head: []}
    for i in range(rounds):
        for exe in (base, head) if i % 2 == 0 else (head, base):
            got[exe].append(run(exe, deck, work))
    med = {
        e: [statistics.median(x[j] for x in v) for j in (0, 1)] for e, v in got.items()
    }
    b, h = med[base], med[head]
    print(
        f"{deck.stem:10s} fill {b[0]:8.2f} -> {h[0]:8.2f} ms ({h[0] / b[0]:.3f})   "
        f"total {b[1]:8.2f} -> {h[1]:8.2f} ms ({h[1] / b[1]:.3f})",
        flush=True,
    )
    shutil.rmtree(work)
