import json
import math
import sys
import numpy as np
import momwire
import momwire._sommerfeld as S

K2 = 2 * math.pi
OM = K2 * S._C_LIGHT
KEYS = ("IrhoV", "IzV", "IrhoH", "IphiH")
pts = json.load(open(sys.argv[1]))["points"]
out = []
for p in pts:
    R = np.array(
        [complex(float(p["surf_ref"][k][0]), float(p["surf_ref"][k][1])) for k in KEYS]
    )
    row = dict(
        g=p["ground"],
        r=p["r1_wl"],
        t=p["theta"],
        form="J" if p["rho"] < 2 * p["h"] else "H",
    )
    for rt in (1e-6, 1e-9, 1e-12):
        o = S.iv_surfaces_direct(
            complex(*p["eps_t"]),
            K2,
            np.array([p["r1_wl"]]),
            np.array([p["theta"]]),
            rtol=rt,
            omega=OM,
        )
        row[f"{rt:g}"] = -math.log10(
            max(np.max(np.abs(np.array([o[k][0] for k in KEYS]) - R)), 1e-300)
            / np.max(np.abs(R))
        )
    out.append(row)
json.dump(
    {"file": momwire.__file__, "accel": S._acc.__file__, "rows": out},
    open(sys.argv[2], "w"),
)
