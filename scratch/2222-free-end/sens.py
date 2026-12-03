"""Pre-change probe: Z against the free end's depth, NEC-5 seam, one deck.

python sens.py A razor2p -1e-3 -1e-4 -1e-5 -1e-6 -4e-7 0
"""

import sys
import warnings

from decks import deck

from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec5 import _serve


def main():
    warnings.simplefilter("ignore")
    name, basis = sys.argv[1], sys.argv[2]
    for z in [float(a) for a in sys.argv[3:]]:
        try:
            run = _serve.serve(parse_nec5(deck(name, z)), basis=basis)
        except ValueError as exc:
            print(name, basis, z, "ValueError", str(exc)[:100])
            continue
        zz = run.sources[0].impedance
        print(f"{name} {basis} {z:+.1e} {zz.real:.6f} {zz.imag:+.6f}")


if __name__ == "__main__":
    main()
