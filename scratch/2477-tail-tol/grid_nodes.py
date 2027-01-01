import json
import sys
import math
import numpy as np
import momwire._sommerfeld as S

# which production grid nodes move, and by how much, against rtol 1e-12
o = S._six_integrals_batch
K = 2 * math.pi
pts = json.load(open(sys.argv[1]))["points"]
gs = {p["ground"]: complex(*p["eps_t"]) for p in pts}
res = {}
for g, e in gs.items():
    for rm in (0.5, 5.0):
        v = {}
        for rt in (1e-6, 1e-12):
            G = S.SommerfeldGrid(e, K, rm, rtol=rt)
            v[rt] = [r["vals"] for r in G._regions]
        err = [
            np.max(np.abs(a - b), axis=0) / np.max(np.abs(b), axis=0)
            for a, b in zip(v[1e-6], v[1e-12])
        ]
        res[f"{g} {rm}"] = [x.tolist() for x in err]
json.dump(res, open(sys.argv[2], "w"))
