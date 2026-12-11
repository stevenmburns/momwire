"""The cost rule's verdict per deck (momwire#2323): the route taken or the
decline sentence, under rot and partial. Usage: python verdicts.py DECK..."""

import json
import os
import sys
import warnings

from momwire.dropin.nec5 import _serve
from momwire.dropin.nec5._shell import render

warnings.simplefilter("ignore")
L = {}
_orig = _serve._solver_for


def cap(*a, **k):
    s = _orig(*a, **k)
    L["s"] = s
    return s


_serve._solver_for = cap
for deck in sys.argv[1:]:
    for cfg in ("rot", "partial"):
        for v in (
            "MOMWIRE_X_ROTATIONAL_SYMMETRY",
            "MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY",
        ):
            os.environ.pop(v, None)
        os.environ[
            "MOMWIRE_X_ROTATIONAL_SYMMETRY"
            if cfg == "rot"
            else "MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY"
        ] = "1"
        text = render(open(deck).read(), basis="razor2p")
        s = L["s"]
        print(
            json.dumps(
                {
                    "deck": deck,
                    "cfg": cfg,
                    "segments": s._total_segments(),
                    "table_serves": s._crossing_table_serves(),
                    "served": s._rotational_map is not None,
                    "declined": s.rotational_symmetry_declined,
                    "note": text.splitlines()[2],
                }
            )
        )
