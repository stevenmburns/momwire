"""momwire#2256: the Python route (the `momwire-nec5-bs2` launcher, through
`printout_compare.python_printout`) on each deck, one process per deck: the
printout`s sha256, the sha256 of every Z handed to the factorization (hooked
at `momwire._lapack.factor_and_solve`, before it factors Z in place), each
run`s arrays, and how many times each windowed assembler was called.

    py_gate.py OUT.jsonl DECK...

Run it once per tree/variant (PYTHONPATH picks the tree, MOMWIRE_FORCE_VARIANT
the accelerator) and compare the two files with `cmp_gate.py`.
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def one(deck):
    import numpy as np

    import momwire
    from momwire import _accel, _lapack
    from momwire import bspline as B

    sys.path.insert(
        0, str(Path(momwire.__file__).resolve().parents[2] / "scripts" / "core_split")
    )
    import printout_compare as pc

    def h(a):
        return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]

    zs = []
    orig = _lapack.factor_and_solve

    def fs(Z, *a, **k):
        zs.append(h(Z))
        return orig(Z, *a, **k)

    _lapack.factor_and_solve = fs
    calls = {}
    acc = B._acc
    for name in (
        "assemble_Z_bspline_windowed",
        "assemble_Z_bspline_windowed_cplx_eps",
        "assemble_Z_bspline_weighted_windowed",
        "assemble_Z_bspline_weighted_windowed_cplx_eps",
        "assemble_Z_bspline",
        "assemble_Z_bspline_weighted",
    ):
        f = getattr(acc, name, None)
        if f is None:
            continue

        def wrapped(*a, _f=f, _n=name, **k):
            calls[_n] = calls.get(_n, 0) + 1
            return _f(*a, **k)

        setattr(acc, name, wrapped)
    runs = []
    out = pc.python_printout(Path(deck).read_text(), basis="bs2", runs=runs)
    return dict(
        deck=str(deck),
        variant=_accel.VARIANT,
        lanes=bool(acc.windowed_lanes_1290),
        src=str(Path(momwire.__file__).parent),
        printout=hashlib.sha256(out).hexdigest()[:16],
        z=zs,
        arrays=[{k: h(v) for k, v in r.items()} for r in runs],
        calls=calls,
    )


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        print(json.dumps(one(sys.argv[2])))
        sys.exit(0)
    out = Path(sys.argv[1])
    rc = 0
    with open(out, "w") as f:
        for deck in sys.argv[2:]:
            p = subprocess.run(
                [sys.executable, __file__, "--one", deck],
                capture_output=True,
                text=True,
            )
            if p.returncode != 0:
                rc = 1
                f.write(json.dumps(dict(deck=deck, error=p.stderr[-2000:])) + "\n")
            else:
                f.write(p.stdout.strip().splitlines()[-1] + "\n")
            f.flush()
    sys.exit(rc)
