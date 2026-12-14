"""momwire#2296: the m6 near-open collapse columns at N=321, rule on (the
branch) for both designs: gal<->bs2 and ptgap<->bs2 relative gaps."""

import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))

import test_m6_instrument_report as T  # noqa: E402

warnings.simplefilter("ignore")
rows = json.loads(T.SNAPSHOT.read_text())
for design in ("wire.lazy_h", "wire.vbeam"):
    row = next(r for r in rows if r["design"] == design and r["rung"] == 321)
    kw = T._kwargs_from_row(row)
    z = {c: T.solve(c, kw) for c in ("gal", "ptgap", "bs2")}
    print(
        f"{design}: gal<->bs2 {T._rel(z['gal'], z['bs2']):.4e} "
        f"ptgap<->bs2 {T._rel(z['ptgap'], z['bs2']):.4e}",
        flush=True,
    )
