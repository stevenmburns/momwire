import json
import sys

r = json.load(open(sys.argv[1]))
M = [int(m) for m in sys.argv[2].split(",")]
for deck, d in r.items():
    z = {sp: [complex(*v) for v in zs] for sp, zs in d["z"].items()}
    ro, ra = z["off"][-1], z["all"][-1]
    print(
        f"== {deck}: off x{M[-1]} {ro:.4f}, all x{M[-1]} {ra:.4f}, |off-all| fine {abs(ro - ra) / abs(ra):.2e}"
    )
    for sp in z:
        print(
            f"  {sp:4s} vs off-fine "
            + " ".join(f"x{m}:{abs(v - ro) / abs(ro):.2e}" for m, v in zip(M, z[sp]))
            + " | vs all-fine "
            + " ".join(f"x{m}:{abs(v - ra) / abs(ra):.2e}" for m, v in zip(M, z[sp]))
        )
