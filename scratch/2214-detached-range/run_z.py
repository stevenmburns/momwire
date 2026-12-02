"""momwire#2214: drive point Z of invented detached decks through momwire's
NEC-5 serve on each basis and through the licensed NEC-5 (black box: deck in,
printout out, run in a fresh temp dir under a short name).

    BASES=bs2,sg,razor2p,sinusoidal REFINE=1,2 NEC5=1 python run_z.py decks/*.nec

REFINE multiplies every GW card's segment count (the bs2 refinement step);
odd factors only, so the EX segment maps onto the same physical point.
One JSON line per (deck, refine, engine)."""

import json
import os
import re
import subprocess
import tempfile
import time
import warnings

from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec5._serve import serve

warnings.simplefilter("ignore")
BASES = [
    b for b in os.environ.get("BASES", "bs2,sg,razor2p,sinusoidal").split(",") if b
]
REFINE = [int(x) for x in os.environ.get("REFINE", "1").split(",")]


def refine(text, m):
    out = []
    for line in text.splitlines():
        f = line.split(",")
        if line.startswith("GW") and m != 1:
            f[1] = str(int(f[1]) * m)
            line = ",".join(f)
        elif line.startswith("EX") and m != 1:
            # the same physical segment: an odd m keeps a centre feed centred
            # (segment s of n maps to the middle of its m children)
            assert m % 2 == 1, "refine by an odd factor so the feed stays put"
            f[2] = str((int(f[2]) - 1) * m + (m + 1) // 2)
            line = ",".join(f)
        out.append(line)
    return "\n".join(out) + "\n"


def short(msg, n=400):
    msg = " ".join(str(msg).split())
    return msg if len(msg) <= n else msg[:250] + " [...] " + msg[-140:]


def run_mw(text, basis):
    t0 = time.time()
    try:
        rd = serve(parse_nec5(text), basis=basis)
        rows = list(rd.sources) or list(rd.network_excitation)
        z = complex(rows[0].impedance)
        return {
            "status": "SERVED",
            "Z": [z.real, z.imag],
            "t": round(time.time() - t0, 2),
        }
    except Exception as e:  # noqa: BLE001 - probe harness: report, do not stop
        return {
            "status": "REFUSED",
            "exc": type(e).__name__,
            "msg": short(e),
            "t": round(time.time() - t0, 2),
        }


def run_nec5(text):
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "d.nec"), "w") as fh:
            fh.write(text)
        t0 = time.time()
        p = subprocess.run(
            [os.path.expanduser("~/bin/nec5-licensed"), "d.nec", "o.txt"],
            cwd=d,
            capture_output=True,
            text=True,
            timeout=1800,
        )
        txt = (
            open(os.path.join(d, "o.txt"), errors="replace").read()
            if os.path.exists(os.path.join(d, "o.txt"))
            else ""
        )
        m = re.search(r"ANTENNA INPUT PARAMETERS", txt)
        if m:
            for line in txt[m.end() : m.end() + 3000].splitlines():
                f = line.split()
                if len(f) >= 10 and f[0].isdigit() and f[1].isdigit():
                    return {
                        "status": "SERVED",
                        "Z": [float(f[7]), float(f[8])],
                        "t": round(time.time() - t0, 2),
                    }
        return {"status": "NO-Z", "rc": p.returncode, "msg": short(p.stdout + p.stderr)}


def main(paths):
    for path in paths:
        base = open(path).read()
        for m in REFINE:
            text = refine(base, m)
            for b in BASES:
                print(
                    json.dumps(
                        {
                            "deck": os.path.basename(path),
                            "x": m,
                            "engine": b,
                            **run_mw(text, b),
                        }
                    ),
                    flush=True,
                )
            if os.environ.get("NEC5", "1") == "1":
                print(
                    json.dumps(
                        {
                            "deck": os.path.basename(path),
                            "x": m,
                            "engine": "NEC5",
                            **run_nec5(text),
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])
