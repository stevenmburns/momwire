"""diag.py TAG DIR_A DIR_B : the entries of each saved Z (zcap.py) whose
bytes differ between two capture directories, with their relative change."""

import glob
import os
import sys

import numpy as np

tag, a, b = sys.argv[1:4]
for f in sorted(glob.glob(f"{a}/{tag}.*.npy")):
    g = os.path.join(b, os.path.basename(f))
    x = np.ascontiguousarray(np.load(f))
    y = np.ascontiguousarray(np.load(g))
    d = (x.view(np.uint64) != y.view(np.uint64)).reshape(x.shape[0], -1, 2).any(axis=2)
    if not d.any():
        print(os.path.basename(f), "equal")
        continue
    print(os.path.basename(f), int(d.sum()), "entries")
    for r, c in np.argwhere(d)[:12]:
        print("  ", r, c, x[r, c], y[r, c], abs(x[r, c] - y[r, c]) / abs(y[r, c]))
