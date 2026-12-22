"""momwire#1664: what moved in the regenerated golden corpora, per printout.

For each golden printout the commit changed (git diff against HEAD), the
largest |dTOTAL| (dB) on any pattern row, the change of the pattern maximum,
and a census of every other moved line by kind. Run from the repo root:

    python scratch/1664-far-integral/golden_deltas.py [REV]
"""

import json
import re
import subprocess
import sys

REV = sys.argv[1] if len(sys.argv) > 1 else "HEAD"
DIRS = ("tests/fixtures/golden_printouts", "tests/fixtures/stable_path_goldens")
PATTERN_ROW = re.compile(
    r"^\s*-?\d+\.\d\d\s+-?\d+\.\d\d\s+-?[\d.]+\s+-?[\d.]+\s+-?[\d.]+\s"
)


def kind(line):
    if PATTERN_ROW.match(line):
        return "pattern row"
    if "AVERAGE POWER GAIN" in line or "AVERAGE GAIN" in line:
        return "average gain"
    if "POWER RADIATED" in line or "RADIATED POWER" in line:
        return "radiated power"
    if "momwire 0." in line:
        return "stamp"
    return "other"


def total(line):
    t = line.split()
    try:
        v = float(t[4])
    except (IndexError, ValueError):
        return None
    return None if v < -900 else v


def main():
    changed = subprocess.run(
        ["git", "diff", "--name-only", REV, "--", *DIRS],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    out, kinds = [], {}
    for path in changed:
        if path.endswith(".json"):
            continue
        old = subprocess.run(
            ["git", "show", f"{REV}:{path}"], capture_output=True, check=True
        ).stdout
        old = old.decode("latin-1").splitlines()
        new = open(path, encoding="latin-1").read().splitlines()
        if len(old) != len(new):
            out.append({"file": path, "error": f"line count {len(old)} -> {len(new)}"})
            continue
        dmax, gmax_old, gmax_new, other = 0.0, None, None, []
        for a, b in zip(old, new):
            ta, tb = (total(a), total(b)) if PATTERN_ROW.match(a) else (None, None)
            if ta is not None and tb is not None:
                gmax_old = ta if gmax_old is None else max(gmax_old, ta)
                gmax_new = tb if gmax_new is None else max(gmax_new, tb)
            if a == b:
                continue
            k = kind(a)
            kinds[k] = kinds.get(k, 0) + 1
            if ta is not None and tb is not None:
                dmax = max(dmax, abs(tb - ta))
            elif k not in ("pattern row", "average gain", "radiated power"):
                other.append((a.strip()[:80], b.strip()[:80]))
        out.append(
            {
                "file": path,
                "max_row_db": round(dmax, 2),
                "gmax_old": gmax_old,
                "gmax_new": gmax_new,
                "other": other[:3],
                "n_other": len(other),
            }
        )
    print(json.dumps({"kinds": kinds, "files": out}, indent=1))


main()
