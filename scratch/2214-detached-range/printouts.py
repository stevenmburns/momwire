"""momwire#2214: whole printouts of the decks INSIDE the old 2 λ0 cap, for a
before/after byte comparison. python printouts.py OUTDIR deck..."""

import os
import sys
import warnings

from momwire.dropin.nec5._shell import render

warnings.simplefilter("ignore")
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
for path in sys.argv[2:]:
    for basis in ("bs2", "sg", "razor2p"):
        text = render(open(path).read(), basis=basis)
        name = f"{os.path.basename(path)[:-4]}_{basis}.txt"
        with open(os.path.join(out, name), "w") as fh:
            fh.write(text)
        print(name, len(text), flush=True)
