"""momwire#2407 PR 2: every stable-corpus case that moves with feed_break on,
through the slot that renders it (scripts/golden_printouts.py's regime):
each source's Zin flag off (the golden), flag on at PR 1 (the break-site
rule disabled: every break segment asked) and flag on here. Worst
|dZ|/|Z| over the sources of the first frequency block.

    MOMWIRE_X_FEED_BREAK is set here; run from the repo root."""

import math
import os
import re
import sys
import warnings
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "scripts"))
warnings.simplefilter("ignore")
import golden_printouts as G  # noqa: E402
from momwire import _exact_kernel_seam as SEAM  # noqa: E402

FL = re.compile(r"[-+]?\d*\.\d+E[-+]\d\d")


def zs(text):
    out = []
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if "ANTENNA INPUT PARAMETERS" in ln:
            for j in range(i + 1, min(i + 40, len(lines))):
                f = FL.findall(lines[j])
                if len(f) >= 8:
                    out.append(complex(float(f[4]), float(f[5])))
                elif out and lines[j].strip() == "":
                    break
            break
    return out


def worst(a, b):
    return max(abs(x - y) / abs(y) for x, y in zip(a, b)) if a and b else float("nan")


print("deck\tslot\tPR1-on vs off\tPR2-on vs off\tPR2 vs PR1\tZ off\tZ PR1\tZ PR2")
for deck, dialect, basis in G.STABLE_CASES:
    golden = G.stable_golden_path(deck, dialect, basis).read_bytes().decode("latin-1")
    os.environ["MOMWIRE_X_FEED_BREAK"] = "1"
    try:
        now = G.render_stable(deck, dialect, basis)
        if now == golden:
            continue
        keep = SEAM.EXACT_KERNEL_AUTO_BREAK_H_OVER_A
        SEAM.EXACT_KERNEL_AUTO_BREAK_H_OVER_A = math.inf
        try:
            pr1 = G.render_stable(deck, dialect, basis)
        finally:
            SEAM.EXACT_KERNEL_AUTO_BREAK_H_OVER_A = keep
    finally:
        os.environ.pop("MOMWIRE_X_FEED_BREAK", None)
    z0, z1, z2 = zs(golden), zs(pr1), zs(now)
    print(
        f"{deck}\t{dialect}-{basis}\t{worst(z1, z0):.2e}\t{worst(z2, z0):.2e}\t{worst(z2, z1):.2e}"
        f"\t{z0[0] if z0 else None:.5f}\t{z1[0] if z1 else None:.5f}\t{z2[0] if z2 else None:.5f}",
        flush=True,
    )
