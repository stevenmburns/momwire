"""Control for the scratch seam: the patched stencil must (a) be called,
(b) at the shipped weights give the shipped answer, (c) at zero weights give
the unloaded answer."""

import variants as v
from common import deck, ld3, solve

text = deck(11, ld3(1e5))
print("unpatched (python route):", solve(text))
v.patch(0.375, 0.125)
print("patch(3/8,1/8)          :", solve(text), "calls", v.CALLS["n"])
v.patch(0.0, 0.0)
print("patch(0,0)              :", solve(text), "calls", v.CALLS["n"])
print("no-load deck            :", solve(deck(11, "LD 3,1,0,0,0.,0.,0.")))
