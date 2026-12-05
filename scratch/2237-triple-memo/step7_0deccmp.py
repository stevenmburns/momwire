"""momwire#2237 risk 7, step 0: the decomposition table (step7_0dec.sh),
each keyed run against the same deck's switch-off fill without sheets."""

import json
import sys

import numpy as np

D = sys.argv[1]
R = {
    r["tag"]: r
    for r in map(json.loads, open(f"{D}/results.jsonl"))
    if r["tag"] != "DONE"
}
print("| deck | key | route | dZin/Zin vs nosheet | max dZ/max Z | far ACA/dense |")
print("|---|---|---|---|---|---|")
for tag, r in R.items():
    deck, mode = tag.rsplit("_", 1)
    if mode == "nosheet":
        continue
    o = R[f"{deck}_nosheet"]
    zo, z = np.load(f"{D}/{deck}_nosheet.npy"), np.load(f"{D}/{tag}.npy")
    a = np.array([complex(v) for v in r["zin"]])
    b = np.array([complex(v) for v in o["zin"]])
    ro = r["routes"]
    print(
        f"| {deck} | 2^-{mode[1:]} | {'exact rho' if mode[0] == 'k' else 'keyed rho'} | "
        f"{np.max(np.abs(a - b) / np.abs(b)):.2e} | {np.max(np.abs(z - zo)) / np.max(np.abs(zo)):.2e} | "
        f"{ro.get('far_aca_blocks', 0)}/{ro.get('far_dense_blocks', 0)} (off {o['routes'].get('far_aca_blocks', 0)}/{o['routes'].get('far_dense_blocks', 0)}) |"
    )
