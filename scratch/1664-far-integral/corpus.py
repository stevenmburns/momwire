"""momwire#1664 corpus deltas: render each RP deck with far_segment_integral
off and on; report max gain off/on and the largest |Δ| over every printed
pattern row (TOTAL dB), and any non-pattern line that moved.

Run while the integral was briefly an opt-in switch on this branch (the
variable named below, squashed out of the history since). The integral is
the default now, so this script no longer runs as written. corpus.jsonl is its output and stays the record.
The default-path record is golden_deltas.py over the regenerated goldens.
"""

import os
import sys
import re
import json
import signal
from concurrent.futures import ProcessPoolExecutor

ENV = "MOMWIRE_X_FAR_SEGMENT_INTEGRAL"
TIMING = re.compile(r"RUN TIME|SEC\.|momwire \d")


def render(slot, basis, text):
    if slot == "nec5":
        from momwire.dropin.nec5 import _shell

        return _shell.render(text, basis=basis)
    from momwire.dropin.nec5 import _nec4

    return _nec4.render(text, basis=basis)


def rows(out):
    """{line index: total dB} for pattern rows."""
    res, in_rp = {}, False
    for i, ln in enumerate(out.splitlines()):
        if "RADIATION PATTERNS" in ln:
            in_rp = True
            continue
        if in_rp:
            t = ln.split()
            try:
                vals = [float(x) for x in t[:5]]
            except ValueError:
                if (
                    ln.strip()
                    and not ln.strip().startswith(("-", "THETA", "DEGREES", "DEG"))
                    and "GAINS" not in ln
                    and "POLARIZATION" not in ln
                    and "E(THETA)" not in ln
                    and "VERT" not in ln
                ):
                    in_rp = False
                continue
            if len(t) >= 8:
                res[i] = vals[4]
    return res


def one(job):
    slot, basis, path = job
    signal.alarm(300)
    try:
        text = open(path).read()
        os.environ.pop(ENV, None)
        off = render(slot, basis, text)
        os.environ[ENV] = "1"
        on = render(slot, basis, text)
        os.environ.pop(ENV, None)
    except BaseException as e:  # noqa: BLE001
        return dict(slot=slot, basis=basis, deck=path, error=repr(e)[:120])
    if "NEC ERROR" in off or "NEC ERROR" in on:
        return dict(slot=slot, basis=basis, deck=path, error="refused")
    ro, rn = rows(off), rows(on)
    lo, ln_ = off.splitlines(), on.splitlines()
    other = [
        i
        for i in range(min(len(lo), len(ln_)))
        if lo[i] != ln_[i] and i not in ro and not TIMING.search(lo[i])
    ]
    other_txt = [(lo[i].strip()[:70], ln_[i].strip()[:70]) for i in other[:3]]
    good = [i for i in ro if i in rn and ro[i] > -900 and rn[i] > -900]
    if not good:
        return dict(slot=slot, basis=basis, deck=path, error="no rows")
    d = max(abs(rn[i] - ro[i]) for i in good)
    return dict(
        slot=slot,
        basis=basis,
        deck=path,
        rows=len(good),
        gmax_off=max(ro[i] for i in good),
        gmax_on=max(rn[i] for i in good),
        dmax=d,
        nlines=(len(lo), len(ln_)),
        other=len(other),
        other_txt=other_txt,
    )


if __name__ == "__main__":
    jobs = []
    for line in open(sys.argv[1]):
        dial, path = line.split()
        if "nec5" in dial.split(","):
            jobs.append(("nec5", "bs2", path))
        if "nec42" in dial.split(","):
            jobs.append(("nec42", "bs2", path))
            jobs.append(("nec42", "sinusoidal", path))
    with ProcessPoolExecutor(2) as ex, open(sys.argv[2], "w") as f:
        for r in ex.map(one, jobs):
            f.write(json.dumps(r) + "\n")
            f.flush()
