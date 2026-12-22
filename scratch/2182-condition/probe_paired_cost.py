"""momwire#2182: the condition estimate's cost as a fraction of the factor,
PAIRED, on corpus decks' own Z (small, medium, the largest the golden corpora
hold) and on larger invented wires. For each matrix, REPS rounds of: getrf on
a fresh copy, then the norm the route takes (`_finite_1norm_c`, threaded)
plus gecon, back to back; the ratio is taken per round and the median
reported, so box load moves both halves of a pair together.

    python probe_paired_cost.py > paired_cost.txt
"""

import importlib.util
import statistics
import time
from pathlib import Path

import numpy as np
import scipy.linalg
from threadpoolctl import threadpool_limits

from momwire import _lapack
from momwire.dropin.nec5 import _shell

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "g", ROOT / "scripts" / "golden_printouts.py"
)
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)

CAPTURED = []
real_lu = _lapack.lu_factor


def grab(a, *args, **kwargs):
    CAPTURED.append(np.array(a, dtype=np.complex128, order="F"))
    return real_lu(a, *args, **kwargs)


_lapack.lu_factor = grab


def corpus_z(deck, basis):
    CAPTURED.clear()
    G.render_raw(deck, basis, "nec5")
    return max(CAPTURED, key=len)


def wire_z(segs, basis):
    L = 0.5 * segs / 11
    deck = f"""CM invented long wire
CE
GW 1,{segs},0.,{-L / 2},10.,0.,{L / 2},10.,.0005
GE 0,-1
FR 0,1,0,0,299.793
GN -1
EX 4,1,{segs // 2},0,1.,0.
XQ 0
EN
"""
    CAPTURED.clear()
    _shell.render(deck, basis=basis)
    return max(CAPTURED, key=len)


def paired(z, threads, reps):
    getrf, gecon = scipy.linalg.get_lapack_funcs(("getrf", "gecon"), (z,))
    fr, es = [], []
    with threadpool_limits(limits=threads):
        for _ in range(reps):
            a = z.copy(order="F")
            t0 = time.perf_counter()
            _finite, anorm = _lapack._finite_1norm_c(a.T)
            t1 = time.perf_counter()
            lu, _piv, _info = getrf(a, overwrite_a=True)
            t2 = time.perf_counter()
            gecon(lu, anorm, norm="I")
            t3 = time.perf_counter()
            fr.append(t2 - t1)
            es.append((t1 - t0) + (t3 - t2))
    ratios = [e / f for e, f in zip(es, fr)]
    return statistics.median(fr), statistics.median(es), statistics.median(ratios)


CASES = [
    ("small", "corpus", ("eznec/decks/0002_4-square-array-w-feed-system.nec", "bs2")),
    ("medium", "corpus", ("stable_path_b1_2298/rf8_crossing.nec", "bs2")),
    ("largest", "corpus", ("eznec_one_field_ge_1116/WA7ARK-OCF-LoadOnly.nec", "bs2")),
    (
        "largest",
        "corpus",
        ("eznec_one_field_ge_1116/WA7ARK-OCF-LoadOnly.nec", "razor2p"),
    ),
    ("invented", "wire", (1000, "bs2")),
    ("invented", "wire", (2000, "bs2")),
    ("invented", "wire", (4000, "bs2")),
]
print(
    "size      source                                   basis     n   thr  factor_s   estimate_s  estimate/factor"
)
for size, kind, args in CASES:
    z = corpus_z(*args) if kind == "corpus" else wire_z(*args)
    n = z.shape[0]
    reps = 41 if n < 500 else (9 if n < 2500 else 5)
    name = args[0].split("/")[-1][:40] if kind == "corpus" else f"wire {args[0]} segs"
    for threads in (1, 8):
        f, e, r = paired(z, threads, reps)
        print(
            f"{size:9s} {name:40s} {args[1]:8s} {n:5d} {threads:3d}  {f:9.5f}  {e:10.5f}  {r:8.3f}",
            flush=True,
        )
