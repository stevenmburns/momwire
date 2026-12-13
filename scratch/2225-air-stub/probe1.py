"""momwire#2225 probe 1: bs2/razor2p over z_end, decks A-D (invented)."""

import sys
import warnings
import time

sys.path.insert(0, "scratch/2222-free-end")
from decks import deck
from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec5 import _serve


def z(name, ze, basis="bs2"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = _serve.serve(parse_nec5(deck(name, ze)), basis=basis)
    return r.sources[0].impedance


names = sys.argv[1].split(",")
bases = sys.argv[2].split(",")
zs = [float(v) for v in sys.argv[3].split(",")]
for n in names:
    for b in bases:
        ref = None
        for ze in zs:
            t = time.time()
            try:
                v = z(n, ze, b)
            except Exception as e:  # noqa: BLE001 -- a refusal is a row here
                print(n, b, ze, "ERR", type(e).__name__, str(e)[:150], flush=True)
                continue
            if ref is None:
                ref = v
            print(
                f"{n} {b:8s} {ze:+.0e} {v.real:10.4f} {v.imag:+10.4f}j  rel_vs_first={abs(v - ref) / abs(ref):.2e}  {time.time() - t:.1f}s",
                flush=True,
            )
