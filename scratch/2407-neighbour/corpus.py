"""Every fixture deck of one dialect through its drop-in, on the momwire that
PYTHONPATH names: the masked printout and every solve's Y and coefficients
hashed, the printed source impedances and the breaks kept.

  PYTHONPATH=<tree>/src python corpus.py nec2|nec42|nec5 0|1 OUT.jsonl

0|1 is MOMWIRE_X_FEED_BREAK. `compare.py` reads the files."""

import hashlib
import json
import os
import re
import sys
import warnings
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
DIALECT, ON, OUT = sys.argv[1:4]
for _k in [k for k in os.environ if k.startswith("MOMWIRE_")]:
    del os.environ[_k]
if ON == "1":
    os.environ["MOMWIRE_X_FEED_BREAK"] = "1"
os.environ["MOMWIRE_SOMM_CACHE"] = "0"

import numpy as np  # noqa: E402

import momwire  # noqa: E402
from corpus_z import impedances  # noqa: E402
from momwire.bspline import BSplineSolver  # noqa: E402
from momwire.dropin.nec2c import _portal  # noqa: E402
from momwire.dropin.nec5 import _shell  # noqa: E402

warnings.simplefilter("ignore")
ROOT = Path(__file__).resolve().parents[2]
NEC2_DIRS = ["nec_portal", "nec2_ga_gh_1651", "nec2c_gn0", "nec2_symmetry"]

SOLVES = []
_cps = BSplineSolver.compute_port_solution


def _hook(self, *a, **k):
    ps = _cps(self, *a, **k)
    h = hashlib.sha256(np.ascontiguousarray(ps.y).tobytes())
    h.update(np.ascontiguousarray(ps.coeffs).tobytes())
    sites = self._feed_break_sites(self._build_geometry())
    SOLVES.append([h.hexdigest()[:16], sum(len(v) for v in sites.values())])
    return ps


BSplineSolver.compute_port_solution = _hook


def decks():
    if DIALECT == "nec2":
        dirs = [ROOT / "tests/fixtures" / d for d in NEC2_DIRS]
    else:
        dirs = [ROOT / "tests/fixtures/nec_portal"] if DIALECT == "nec42" else []
        for ln in (ROOT / "scripts/nightly/corpus.txt").read_text().splitlines():
            f = ln.split("#")[0].split()
            if len(f) == 2 and DIALECT in f[0].split(",") and f[1].startswith("tests/"):
                dirs.append(ROOT / f[1])
        if DIALECT == "nec42":
            dirs.append(ROOT / "tests/data/feed_break_2407")
        if DIALECT == "nec5":
            dirs += sorted(p for p in (ROOT / "tests/fixtures").glob("nec5*"))
    for d in dict.fromkeys(dirs):
        yield from sorted(p for p in d.iterdir() if p.suffix in (".nec", ".deck"))


def mask(text):
    keep = [
        ln for ln in text.splitlines() if not re.search("TIME|SEC|FILL:|momwire", ln)
    ]
    return hashlib.sha256("\n".join(keep).encode()).hexdigest()[:16]


def render(text):
    if DIALECT == "nec2":
        with _portal.engine_scope():
            return "\n".join(_portal.render_deck(text)[0])
    return _shell.render(
        text, basis="bs2", dialect="nec4" if DIALECT == "nec42" else "nec5"
    )


with open(OUT, "w") as fh:
    print(momwire.__file__)
    for p in decks():
        SOLVES.clear()
        try:
            t = render(p.read_text(encoding="latin-1"))
            row = dict(out=mask(t), z=impedances(t), solves=list(SOLVES))
        except Exception as e:  # noqa: BLE001 - a refused deck is compared too
            row = dict(err=f"{type(e).__name__}: {e}"[:300])
        row["deck"] = str(p.relative_to(ROOT))
        fh.write(json.dumps(row) + "\n")
        fh.flush()
