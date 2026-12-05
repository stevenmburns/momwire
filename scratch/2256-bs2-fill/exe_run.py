"""momwire#2256: a bs2 executable on each deck, in a private short working
directory (/tmp/mwrt-XXXX), MOMWIRE_SOMM_CACHE=0, MW_EXE_ARRAYS set, no
MOMWIRE_X_* switch unless GATE_KEEP_X=1, no MOMWIRE_TIMES (so the printout is a byte gate): the
printout`s sha256 and every array file`s.

    exe_run.py OUT.jsonl EXE DECK...
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


out, exe, decks = sys.argv[1], sys.argv[2], sys.argv[3:]
# GATE_KEEP_X=1 keeps the caller's MOMWIRE_X_* switches (the reuse gate).
keep_x = os.environ.get("GATE_KEEP_X") == "1"
env = {
    k: v
    for k, v in os.environ.items()
    if (keep_x or not k.startswith("MOMWIRE_X_")) and k != "MOMWIRE_TIMES"
}
env["MOMWIRE_SOMM_CACHE"] = "0"
rc = 0
with open(out, "w") as f:
    for deck in decks:
        work = Path(tempfile.mkdtemp(prefix="mwrt-", dir="/tmp"))
        try:
            shutil.copy(deck, work / "d.nec")
            arr = work / "arr"
            arr.mkdir()
            e = dict(env, MW_EXE_ARRAYS=str(arr))
            p = subprocess.run(
                [exe, "d.nec", "d.out"], cwd=work, env=e, capture_output=True
            )
            rec = dict(deck=deck, rc=p.returncode)
            if (work / "d.out").exists():
                rec["out"] = sha(work / "d.out")
            rec["files"] = {q.name: sha(q) for q in sorted(arr.iterdir())}
            if p.returncode != 0:
                rec["stderr"] = p.stderr.decode(errors="replace")[-500:]
                rc = 1
            f.write(json.dumps(rec) + "\n")
            f.flush()
        finally:
            shutil.rmtree(work, ignore_errors=True)
sys.exit(rc)
