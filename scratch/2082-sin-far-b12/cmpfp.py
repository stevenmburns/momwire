import json
import sys

a = {r["case"]: r for r in map(json.loads, open(sys.argv[1]))}
b = {r["case"]: r for r in map(json.loads, open(sys.argv[2]))}
diff = 0
for k in a:
    ra, rb = a[k], b.get(k)
    if rb is None:
        print("MISSING", k)
        diff += 1
        continue
    ka = (ra.get("z"), ra.get("zin"), ra.get("error"))
    kb = (rb.get("z"), rb.get("zin"), rb.get("error"))
    if ka != kb:
        diff += 1
        print("DIFF", k, ka, kb, ra.get("zin0"), rb.get("zin0"))
print(f"{len(a)} cases, {diff} differ")
