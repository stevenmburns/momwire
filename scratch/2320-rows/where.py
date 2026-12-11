"""Where the route's rows differ from the square fill's (momwire#2320).

Usage: python where.py OUT.npz  (from zfill.py)"""

import sys

import numpy as np

d = np.load(sys.argv[1], allow_pickle=True)
Z, D, row_of = d["Z"], d["dense"], d["row_of"]
held = np.flatnonzero(row_of >= 0)
S = D[held]
bad = np.argwhere(Z != S)
print("entries differing:", len(bad), "of", Z.size)
rows = sorted(set(int(held[i]) for i, _ in bad))
cols = sorted(set(int(j) for _, j in bad))
print("rows:", rows[:60])
print("cols:", cols[:60], "... n cols", len(cols))
for i, j in bad[:12]:
    print(int(held[i]), int(j), Z[i, j], S[i, j], abs(Z[i, j] - S[i, j]) / abs(S[i, j]))
