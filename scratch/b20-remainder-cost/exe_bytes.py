"""Base exe against head exe, printout against printout, on every deck,
reuse on and off (MOMWIRE_X_PAIR_REUSE): byte for byte with only the
run-time lines masked (the FILL / FACTOR timings). Counts identical,
differing and refused-alike decks.

    python exe_bytes.py BASE_DIR HEAD_DIR DECK_DIR

BASE_DIR / HEAD_DIR hold <variant>/<exe name>; every exe found in both runs.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TIMING = re.compile(rb"(SEC\.|msec|RUN TIME =)")
base_dir, head_dir, decks = map(Path, sys.argv[1:4])


def printout(exe, deck, reuse):
    work = Path(tempfile.mkdtemp(prefix="b20x-"))
    try:
        shutil.copy(deck, work / deck.name)
        env = dict(os.environ, MOMWIRE_X_PAIR_REUSE=reuse)
        r = subprocess.run(
            [str(exe), deck.name, "out.txt"], cwd=work, env=env, capture_output=True
        )
        out = work / "out.txt"
        text = out.read_bytes() if out.exists() else b""
        lines = [b"<timing>" if TIMING.search(ln) else ln for ln in text.split(b"\n")]
        return r.returncode, b"\n".join(lines)
    finally:
        shutil.rmtree(work)


bad = 0
for hexe in sorted(head_dir.glob("*/momwire-*")):
    bexe = base_dir / hexe.parent.name / hexe.name
    if not bexe.exists():
        continue
    tally = {"identical": 0, "differ": 0}
    for deck in sorted(decks.glob("*.nec")):
        for reuse in ("0", "1"):
            b, h = printout(bexe, deck, reuse), printout(hexe, deck, reuse)
            if b == h:
                tally["identical"] += 1
            else:
                tally["differ"] += 1
                print(
                    f"  DIFFER {hexe.parent.name}/{hexe.name} {deck.name} reuse={reuse}"
                )
    bad += tally["differ"]
    print(f"{hexe.parent.name}/{hexe.name}: {tally}", flush=True)
sys.exit(1 if bad else 0)
