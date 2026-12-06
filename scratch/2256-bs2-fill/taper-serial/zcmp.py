import collections
import sys


def load(p):
    out = {}
    cfg = None
    for line in open(p):
        line = line.rstrip()
        if line.startswith("=="):
            cfg = tuple(line.split()[1:])
            continue
        if line.startswith("#") or line == "done" or not line:
            continue
        f = line.split()
        out[(cfg, f[0], f[1])] = " ".join(f[2:])
    return out


a, b = load(sys.argv[1]), load(sys.argv[2])
arr = [k for k in a if "J=" in a[k]]
print(f"{len(a)} entries base, {len(b)} head, {len(arr)} with arrays")
diff = [k for k in a if a[k] != b.get(k)]
print("base vs head differ:", len(diff), diff[:5])
for name, d in (("base", a), ("head", b)):
    byt = collections.defaultdict(set)
    for (cfg, deck, fr), v in d.items():
        byt[(cfg[0], cfg[2], deck, fr)].add(v)
    vt = sum(len(s) > 1 for s in byt.values())
    byc = collections.defaultdict(set)
    for (cfg, deck, fr), v in d.items():
        byc[(cfg[0], cfg[1], deck, fr)].add(v.split()[0] if v else v)
    vc = sum(len(s) > 1 for s in byc.values())
    print(
        f"{name}: (variant,chunk,deck,freq) keys whose hashes vary with threads: {vt}/{len(byt)}; J varying with chunk: {vc}/{len(byc)}"
    )
