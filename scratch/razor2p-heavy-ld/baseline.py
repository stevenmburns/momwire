"""Control: reproduce the #2416 fixture rows for razor2p."""

import common as c

for n in (11, 21, 41):
    print(
        n,
        c.solve(c.deck(n, "LD 3,1,0,0,1.e5,0.,0.")),
        c.solve(c.deck(n, "LD 5,1,0,0,5.8e7,0.")),
    )
