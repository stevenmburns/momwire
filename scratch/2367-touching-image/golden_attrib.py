"""momwire#2367: did each golden that moved move for touching image pairs?

Renders every bs2 entry of both golden corpora (`scripts/golden_printouts.py`
render_raw) with the image census watched: per entry, how many touching
image pairs the census now keeps (the pairs `TOUCHING_IMAGES = False`
leaves out), joined against the `--check` listings given as logs.

    python golden_attrib.py NEC5_CHECK.log STABLE_CHECK.log
"""

from __future__ import annotations

import json
import re
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import golden_printouts as gp  # noqa: E402

from momwire import _bspline_close_pairs as cp  # noqa: E402

COUNT = [0]
_real = cp.close_pair_census_image


def _watch(seg_l, seg_r, a_row, gz, skip_edge, coaxial=False):
    I, J = _real(seg_l, seg_r, a_row, gz, skip_edge, coaxial=coaxial)
    Io, _Jo = cp.close_pair_census_image_numpy(
        seg_l, seg_r, a_row, gz, skip_edge, coaxial=coaxial, touching=False
    )
    COUNT[0] += len(I) - len(Io)
    return I, J


cp.close_pair_census_image = _watch


def moved(logs):
    out = {}
    pat = re.compile(r"^(\S+) \[(?:(nec4|nec5) )?(\w+)\]: (\d+) cells moved")
    for log in logs:
        for line in Path(log).read_text().splitlines():
            m = pat.match(line)
            if m:
                out[(m[1], m[2] or "nec5", m[3])] = int(m[4])
    return out


def main():
    warnings.simplefilter("ignore")
    mv = moved(sys.argv[1:])
    entries = []
    for f, default in ((gp.MANIFEST, "nec5"), (gp.STABLE / "manifest.json", None)):
        for e in json.loads(f.read_text())["entries"]:
            if e["basis"] == "bs2":
                entries.append((e["deck"], e.get("dialect", default or "nec5"), "bs2"))
    bad = []
    print("| deck | dialect | touching image pairs | cells moved |")
    print("|---|---|---|---|")
    for deck, dialect, basis in sorted(set(entries)):
        COUNT[0] = 0
        gp.render_raw(deck, basis, dialect)
        n, m = COUNT[0], mv.get((deck, dialect, basis), 0)
        if m and not n:
            bad.append(deck)
        if n or m:
            print(f"| {deck} | {dialect} | {n} | {m} |", flush=True)
    print(
        f"\n{len(entries)} bs2 entries; moved without a touching pair: {bad or 'none'}"
    )
    seen = {(d, di, b) for d, di, b in entries}
    print(f"moved entries not rendered here: {sorted(set(mv) - seen) or 'none'}")


if __name__ == "__main__":
    main()
