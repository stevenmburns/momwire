"""points for REF-M: V = dip01's read geometry (h = 2 x 0.428275 m), S = R1 1-10 mm."""
import json
import numpy as np
F = 7e6; EPS0 = 8.8541878188e-12; MU0 = 1.25663706127e-6
K2 = 2 * np.pi * F / 299.8e6; OMEGA = K2 / np.sqrt(EPS0 * MU0)
eps = complex(13, -0.005 / (OMEGA * EPS0))
base = {"eps_t": [eps.real, eps.imag], "k2": K2, "omega": OMEGA, "mu": MU0}
hd = 2 * 0.428275
V = [[r, hd] for r in (0.0, 0.05, 0.3, 1.0, 3.0, 10.0, 20.0)]
S = []
for r1 in (1e-5, 1e-4, 1e-3, 1.5e-3, 2e-3, 3e-3, 5e-3, 7e-3, 1e-2):
    for th in (0.05, 0.3, 0.45, 0.48, 1.0, 1.5):
        S.append([r1 * np.cos(th), r1 * np.sin(th)])
json.dump(dict(base, pts=V), open("pts-V.json", "w"))
json.dump(dict(base, pts=S), open("pts-S.json", "w"))
# shards for parallel runs: one point a file
for tag, P in (("V", V), ("S", S)):
    for i, p in enumerate(P):
        json.dump(dict(base, pts=[p]), open(f"shard-{tag}-{i:02d}.json", "w"))
print(len(V), len(S))
