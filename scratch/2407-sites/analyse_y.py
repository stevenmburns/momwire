"""Gap-invariant entries of the two-port short-circuit Y per site kind:
G00, G11 (Re of the diagonals) and Y01 (complex), each spelling's ladder
against a common Richardson limit (the 'all' spelling's, the finest three
rungs), and the limits' agreement across spellings."""

import math
import pickle
import sys
import numpy as np

d = pickle.load(open(sys.argv[1], "rb"))
M = d["mults"]


def lim(v):
    z1, z2, z3 = v[-3], v[-2], v[-1]
    r = abs(z2 - z1) / abs(z3 - z2)
    p = math.log(r) / math.log(3)
    return z3 + (z3 - z2) / (3**p - 1), p


for deck, sps in d["Y"].items():
    print(f"== {deck}")
    for q, get in (
        ("G00", lambda Y: Y[0][0].real),
        ("G11", lambda Y: Y[1][1].real),
        ("Y01", lambda Y: Y[0][1]),
    ):
        ser = {sp: np.array([get(Y) for Y in Ys]) for sp, Ys in sps.items()}
        L = {sp: lim(v) for sp, v in ser.items()}
        ref = L["all"][0]
        spread = max(abs(L[s][0] - ref) for s in L) / abs(ref)
        print(
            f"  {q}: limit {ref:.6g} (orders "
            + ", ".join(f"{s} {L[s][1]:.2f}" for s in L)
            + f"; limits agree to {spread:.1e})"
        )
        for sp, v in ser.items():
            e = np.abs(v - ref) / abs(ref)
            print(f"    {sp:4s} " + "  ".join(f"x{m}:{x:.2e}" for m, x in zip(M, e)))
