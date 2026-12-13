"""momwire#2225: licensed NEC-5 as a black box, a fresh temp dir per run."""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "scratch/2222-free-end")
from decks import deck

EXE = "/tmp/n5bin/nec5cl-simd-d0c1383-static"


def run(text):
    with tempfile.TemporaryDirectory(prefix="n5_") as d:
        Path(d, "a.nec").write_text(text)
        subprocess.run([EXE, "a.nec", "a.out"], cwd=d, capture_output=True, timeout=600)
        out = Path(d, "a.out").read_text(errors="replace")
    i = out.find("ANTENNA INPUT PARAMETERS")
    for line in out[i:].splitlines()[1:12]:
        f = line.split()
        if len(f) >= 8 and re.match(r"^-?\d", f[0]):
            try:
                return complex(float(f[-5]), float(f[-4])), line
            except ValueError:
                pass
    return None, out[i : i + 800]


for n in sys.argv[1].split(","):
    for ze in [float(v) for v in sys.argv[2].split(",")]:
        z, line = run(deck(n, ze))
        print(n, f"{ze:+.0e}", z if z is not None else line, flush=True)
