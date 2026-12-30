"""momwire#2525 item 3: what a SommerfeldGrid lattice change does to the
Sommerfeld goldens' answers.

    python zdiff.py render out.json      # every Sommerfeld case of both corpora
    python zdiff.py compare base.json variant.json

`render` runs each golden case whose printout names a Sommerfeld ground
through `scripts/golden_printouts.py`'s own renderer (one thread, disk store
off: run with MOMWIRE_SOMM_CACHE=0 OMP_NUM_THREADS=1), and records the
printout, its input impedances and wall time (in process, so a table filled
by an earlier case is warm for a later one: these times are not fill costs).
The lattice variant comes from MOMWIRE_SOMM_STUDY. `compare` reports, per
case, whether the printout's bytes moved, the worst relative change of the
input impedance, how many lines moved, and the worst change of any printed
number relative to the largest number on its line. (The current-table parse
in `blocks` is not used: it did not read this printout's layout reliably.)
"""

import hashlib
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NUM = re.compile(r"[-+]?\d\.\d+E[-+]\d\d")
HEADER = re.compile(r"^\s*- - - .* - - -\s*$")


def load_g():
    spec = importlib.util.spec_from_file_location(
        "golden_printouts", ROOT / "scripts" / "golden_printouts.py"
    )
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    return g


def cases(g):
    for deck, basis in g.CASES:
        p = g.golden_path(deck, basis)
        if p.exists() and "SOMMERFELD" in p.read_text(errors="replace").upper():
            yield ("nec5corpus", deck, "nec5", basis)
    for deck, dialect, basis in g.STABLE_CASES:
        p = g.stable_golden_path(deck, dialect, basis)
        if p.exists() and "SOMMERFELD" in p.read_text(errors="replace").upper():
            yield ("stable", deck, dialect, basis)


def blocks(text):
    """Impedance rows and current rows, as lists of floats."""
    z, cur = [], []
    mode = None
    for line in text.splitlines():
        if "ANTENNA INPUT PARAMETERS" in line:
            mode = "z"
            continue
        if "CURRENTS AND LOCATION" in line or "Wire Currents" in line:
            mode = "c"
            continue
        if mode and HEADER.match(line):
            mode = None
        nums = [float(x) for x in NUM.findall(line)]
        if mode == "z" and len(nums) >= 8:
            z.append(nums[4:6])
        elif mode == "c" and len(nums) >= 3:
            cur.append(nums[0:2])  # real, imag of the current (E-format)
    return z, cur


def render(out):
    g = load_g()
    res = {}
    for corpus, deck, dialect, basis in cases(g):
        t = time.perf_counter()
        text = g.render_raw(deck, basis, dialect)
        dt = time.perf_counter() - t
        z, _ = blocks(text)
        key = f"{corpus}:{dialect}-{basis}:{deck}"
        res[key] = {
            "t": dt,
            "z": z,
            "sha": hashlib.sha256(text.encode()).hexdigest(),
            "text": text,
        }
        print(f"{dt:6.2f}s {key}", flush=True)
    Path(out).write_text(json.dumps(res))


def compare(a_path, b_path):
    a = json.loads(Path(a_path).read_text())
    b = json.loads(Path(b_path).read_text())
    moved = 0
    worst = (0.0, "")
    ta = tb = 0.0
    for key in a:
        ra, rb = a[key], b[key]
        ra["z"], ra["cur"] = blocks(ra["text"])
        rb["z"], rb["cur"] = blocks(rb["text"])
        ta += ra["t"]
        tb += rb["t"]
        dz = 0.0
        for za, zb in zip(ra["z"], rb["z"], strict=True):
            mag = abs(complex(*za))
            dz = max(dz, abs(complex(*za) - complex(*zb)) / mag)
        same = ra["sha"] == rb["sha"]
        la, lb = ra["text"].splitlines(), rb["text"].splitlines()
        nlines = sum(x != y for x, y in zip(la, lb, strict=False))
        dmax = 0.0
        for x, y in zip(la, lb, strict=False):
            if x != y:
                na = [float(v) for v in NUM.findall(x)]
                nb = [float(v) for v in NUM.findall(y)]
                if len(na) == len(nb) and na:
                    scale = max(abs(v) for v in na) or 1.0
                    dmax = max(
                        dmax,
                        max(abs(u - v) for u, v in zip(na, nb, strict=True)) / scale,
                    )
        moved += not same
        if dz > worst[0]:
            worst = (dz, key)
        print(
            f"{'same ' if same else 'MOVED'} dZ/|Z| {dz:8.1e}"
            f"  lines {nlines:4d} worst {dmax:7.1e}"
            f"  t {ra['t']:6.2f} -> {rb['t']:6.2f} s  {key}"
        )
    print(
        f"{moved}/{len(a)} printouts moved; worst dZ/|Z| {worst[0]:.1e} ({worst[1]});"
        f" total time {ta:.1f} -> {tb:.1f} s"
    )


if __name__ == "__main__":
    if sys.argv[1] == "render":
        render(sys.argv[2])
    else:
        compare(sys.argv[2], sys.argv[3])
