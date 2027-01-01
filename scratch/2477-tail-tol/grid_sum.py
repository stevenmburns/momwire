import json
import sys
import statistics as st

R = [json.loads(l) for l in open(sys.argv[1])]
B = [r for r in R if "/base/" in r["file"]]
N = [r for r in R if "/new/" in r["file"]]
print(len(B), len(N))
for th in (1, 4):
    b, n = [[r for r in X if r["threads"] == th] for X in (B, N)]
    for s in ("grid", "eval_us"):
        for k in b[0][s]:
            x, y = [[r[s][k] for r in X] for X in (b, n)]
            pr = [q / p for p, q in zip(x, y)]
            print(
                th,
                s,
                k,
                "base %.4g new %.4g ratio of medians %.3f min/min %.3f paired %.3f-%.3f"
                % (
                    st.median(x),
                    st.median(y),
                    st.median(y) / st.median(x),
                    min(y) / min(x),
                    min(pr),
                    max(pr),
                ),
            )
