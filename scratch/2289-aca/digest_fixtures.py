"""momwire#2289: a digest of every fixture deck's Sommerfeld bs2 Z (the runs
`probe_fixtures.py` walks), for a base-against-branch diff.

    python digest_fixtures.py [max_segments] > digests.txt
"""

import hashlib
import sys
import warnings
from pathlib import Path

import numpy as np

from momwire import BSplineSolver, _accel

ROOT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parents[2]
MAX_SEGS = int(sys.argv[1]) if len(sys.argv) > 1 else 3000


def main():
    for path in sorted((ROOT / "tests" / "fixtures").rglob("*.nec")):
        try:
            entries = _accel.acc.bspline_front_geometry(path.read_bytes())
        except Exception:  # noqa: BLE001 — a deck the front does not read is not this gate's
            continue
        for k, e in enumerate(entries):
            kw = e.get("kwargs") if isinstance(e, dict) else None
            if not kw or kw.get("ground_model") != "sommerfeld":
                continue
            if sum(sum(x) for x in kw.get("n_per_edge_per_wire", [[0]])) > MAX_SEGS:
                continue
            name = f"{path.relative_to(ROOT)}#{k}"
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    s = BSplineSolver(**kw)
                    g = s._build_geometry()
                    supp, polys, *_ = s._build_basis_polynomials(g)
                    Z = np.ascontiguousarray(s._compute_Z_operator(g, supp, polys))
            except Exception as exc:  # noqa: BLE001 — a refused run digests as its refusal
                print(name, "refused", type(exc).__name__, flush=True)
                continue
            print(name, hashlib.sha256(Z.tobytes()).hexdigest()[:16], flush=True)


if __name__ == "__main__":
    main()
