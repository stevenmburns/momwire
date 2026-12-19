"""Collect runs/*/{nec42/model.out, mw.jsonl, mw5.jsonl} into results tables.

python table.py > results.md
"""

import json
import re
from pathlib import Path

NUM = re.compile(r"-?\d\.\d+E[+-]\d\d")
RUNS = Path(__file__).parent / "runs"


def printout_z(path):
    lines = path.read_text(errors="replace").splitlines()
    for i, line in enumerate(lines):
        if "ANTENNA INPUT PARAMETERS" in line:
            for row in lines[i + 1 : i + 8]:
                cells = NUM.findall(row)
                if len(cells) >= 9:
                    return complex(float(cells[4]), float(cells[5]))
    return None


def load():
    out = {}
    for d in sorted(RUNS.iterdir()):
        rec = {}
        p = d / "nec42" / "model.out"
        if p.exists():
            rec["NEC-4.2"] = printout_z(p)
        for name in ("mw.jsonl", "mw5.jsonl"):
            p = d / name
            if p.exists():
                for line in p.read_text().splitlines():
                    if line.startswith("{"):
                        r = json.loads(line)
                        rec[r["engine"]] = complex(*r["z"])
        for p in sorted(d.glob("launch_*/model.out")):
            rec["launch:" + p.parent.name[7:]] = printout_z(p)
        for p in sorted(d.glob("launch5_*/model.out")):
            rec["launch5:" + p.parent.name[8:]] = printout_z(p)
        out[d.name] = rec
    return out


def fmt(z):
    return f"{z.real:9.3f} {z.imag:+10.2f}j" if z is not None else "-"


def main():
    data = load()
    engines = [
        "NEC-4.2",
        "bs2",
        "bs2seg",
        "bs2smooth",
        "sinusoidal",
        "launch:bs2",
        "launch:sinusoidal",
        "bs2knot5",
        "razor2p5",
        "launch5:bs2",
        "launch5:razor2p",
    ]
    for deck, rec in data.items():
        ref = rec.get("NEC-4.2")
        print(f"\n### {deck}\n")
        print("| engine | Z (ohm) | B = Im Y (1e-4 S) | dZ/Z vs NEC-4.2 |")
        print("|---|---|---|---|")
        for e in engines + sorted(set(rec) - set(engines)):
            if e not in rec or rec[e] is None:
                continue
            z = rec[e]
            rel = f"{abs(z - ref) / abs(ref):.2e}" if ref else "-"
            print(f"| {e} | {fmt(z)} | {(1 / z).imag * 1e4:.4f} | {rel} |")


if __name__ == "__main__":
    main()
