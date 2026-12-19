import json
import sys

r = json.load(open(sys.argv[1]))
M = [int(m) for m in sys.argv[2].split(",")]
ref_i = M.index(int(sys.argv[3]))
for deck, d in r.items():
    z = {sp: [complex(*v) for v in zs] for sp, zs in d["z"].items()}
    ro, ra = z["off"][ref_i], z["all"][ref_i]
    print(
        f"== {deck} ref x{M[ref_i]}: off {ro:.3f} all {ra:.3f} |off-all|/|all| {abs(ro - ra) / abs(ra):.2e}"
    )
    for sp in z:
        print(
            f"  {sp:4s} | off(x1)-cut... vs off-ref "
            + " ".join(
                f"x{m}:{abs(v - ro) / abs(ro):.2e}" for m, v in zip(M[:ref_i], z[sp])
            )
            + " | vs all-ref "
            + " ".join(
                f"x{m}:{abs(v - ra) / abs(ra):.2e}" for m, v in zip(M[:ref_i], z[sp])
            )
        )
    print(
        "  off-vs-all at each rung: "
        + " ".join(
            f"x{m}:{abs(a - b) / abs(b):.2e}" for m, a, b in zip(M, z["off"], z["all"])
        )
    )
    print(
        "  feed-vs-all (the site alone): "
        + " ".join(
            f"x{m}:{abs(a - b) / abs(b):.2e}" for m, a, b in zip(M, z["feed"], z["all"])
        )
    )
