"""Run decks through momwire's NEC-5 drop-in at a named basis: <basis> <deck>..."""

import sys
import time

from momwire.dropin.nec5._shell import render

basis = sys.argv[1]
for deck in sys.argv[2:]:
    t = time.time()
    out = render(open(deck).read(), basis=basis)
    open(deck.replace(".nec", f".{basis}.out"), "w").write(out)
    print(deck, basis, f"{time.time() - t:.1f}s", flush=True)
