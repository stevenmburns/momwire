import json
import pathlib
import re
import sys

NUM = re.compile(r"-?\d\.\d+E[+-]\d\d")


def drive_z(t):
    lines = t.splitlines()
    try:
        at = next(i for i, ln in enumerate(lines) if "ANTENNA INPUT PARAMETERS" in ln)
    except StopIteration:
        return None
    for ln in lines[at + 1 :]:
        v = NUM.findall(ln)
        if len(v) >= 6:
            return [float(v[4]), float(v[5])]


res = {}
for p in sorted(pathlib.Path(sys.argv[1]).glob("*.out")):
    res[p.stem] = drive_z(p.read_text(errors="replace"))
pathlib.Path(sys.argv[2]).write_text(json.dumps(res, indent=0))
bad = [k for k, v in res.items() if v is None]
print(len(res), "missing:", bad)
