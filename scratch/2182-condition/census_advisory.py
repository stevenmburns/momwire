"""momwire#2182 census, on the shipped code: render every golden case (the
NEC-5 corpus and the stable-path corpus) as the byte gates do, count the
estimates that reached `_lapack._warn_ill` (so a render that took no
estimate shows as zero, not as quiet), and list every IllConditioned /
LinAlgWarning raised.

    python scratch/2182-condition/census_advisory.py > census_advisory.txt
"""

import importlib.util
import json
import warnings
from pathlib import Path

from momwire import _lapack

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "g", ROOT / "scripts" / "golden_printouts.py"
)
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)

seen = []
real = _lapack._warn_ill


def spy(rcond, dtype, x, stacklevel=4):
    seen.append(float(rcond))
    return real(rcond, dtype, x, stacklevel=stacklevel + 1)


_lapack._warn_ill = spy

cases = [
    (e["deck"], "nec5", e["basis"])
    for e in json.loads(G.MANIFEST.read_text())["entries"]
]
cases += list(G.STABLE_CASES)
n_est = 0
no_est = []
warned = []
mins = []
for deck, dialect, basis in cases:
    seen.clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        G.render_raw(deck, basis, dialect)
    n_est += len(seen)
    if not seen:
        no_est.append((deck, dialect, basis))
    else:
        mins.append((min(seen), deck, dialect, basis))
    for w in caught:
        if w.category.__name__ in ("IllConditioned", "LinAlgWarning"):
            warned.append(
                (deck, dialect, basis, w.category.__name__, str(w.message)[:90])
            )
mins.sort()
print(f"renders={len(cases)} estimates={n_est} renders_without_estimate={len(no_est)}")
for c in no_est:
    print("  no estimate:", *c)
print(f"warned={len(warned)}")
for w in warned:
    print("  ", *w)
print("lowest rcond per render (5 lowest):")
for m in mins[:5]:
    print(f"  {m[0]:.2e} {m[1]} {m[2]} {m[3]}")
