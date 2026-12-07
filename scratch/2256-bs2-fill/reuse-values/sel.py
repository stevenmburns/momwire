"""momwire#2256 reuse_values: which corpus decks take a bs2 reuse plan.

    sel.py REPO EXE > sel.txt

Runs the bs2 executable with pair_reuse on (4 threads) over the nightly
corpus's nec5 directories and prints, per deck, the return code, the
`reuse plans built/declined/found` counts, the wall seconds and the last
fill's window line. A deck with a plan built and none declined is one whose
fill calls `reuse_values`.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

root = Path(sys.argv[1])
exe = sys.argv[2]
decks = []
for ln in (root / "scripts/nightly/corpus.txt").read_text().splitlines():
    if not ln.strip() or ln.startswith("#"):
        continue
    dia, d = ln.split()
    if "nec5" not in dia.split(","):
        continue
    decks += [p for p in sorted((root / d).iterdir()) if p.suffix in (".nec", ".deck")]
env = {k: v for k, v in os.environ.items() if not k.startswith("MOMWIRE_X_")}
env.update(
    MOMWIRE_X_PAIR_REUSE="1",
    MW_EXE_TIMES="1",
    MOMWIRE_THREADS="4",
    MOMWIRE_SOMM_CACHE="0",
)
for p in decks:
    w = Path(tempfile.mkdtemp(prefix="rvsel-", dir="/tmp"))
    shutil.copy(p, w / "d.nec")
    t = time.time()
    try:
        r = subprocess.run(
            [exe, "d.nec", "d.out"], cwd=w, env=env, capture_output=True, timeout=120
        )
        err, rc = r.stderr.decode("latin-1"), r.returncode
    except subprocess.TimeoutExpired:
        err, rc = "", "timeout"
    dt = time.time() - t
    m = re.search(r"reuse plans built (\d+), declined (\d+), found (\d+)", err)
    last = re.search(r"reuse last fill (.*)", err)
    print(
        p.relative_to(root),
        rc,
        m.groups() if m else None,
        f"{dt:.2f}",
        last.group(1)[:60] if last else "",
        flush=True,
    )
    shutil.rmtree(w, ignore_errors=True)
