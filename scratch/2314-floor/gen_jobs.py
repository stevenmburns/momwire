"""momwire#2314 Amendment 2: the D0 / O-pair / O-radial job list, one per line."""

BASE = (0.5, 1 / 16, 1 / 32, 0.02, 1 / 64, 1 / 128)
KS = (8, 5, 4, 3, 2.5)


def ds(a):
    out = sorted({*BASE, *(k * a for k in KS)}, reverse=True)
    return [d for d in out if d > 2.25 * a]


jobs = [
    "python d0.py --f 7 --out out/d0_7.json > out/d0_7.log 2>&1",
    "python d0.py --f 21 --out out/d0_21.json > out/d0_21.log 2>&1",
]
for a in (0.00025, 0.001, 0.004, 0.01, 0.02):
    for delta in (0.0125, 0.05):
        fs = (7, 21) if (a, delta) in ((0.001, 0.05), (0.01, 0.05)) else (7,)
        for f in fs:
            n = f"op_{a}_{delta}_{f}"
            dl = " ".join(f"{d:.10g}" for d in ds(a))
            jobs.append(
                f"python oracle_pair.py --a {a} --delta {delta} --f {f} --d {dl} "
                f"--out out/{n}.json > out/{n}.log 2>&1"
            )
for a in (0.00025, 0.001):
    for delta in (0.0125, 0.05):
        n = f"or_{a}_{delta}_7"
        dl = " ".join(f"{d:.10g}" for d in BASE)
        jobs.append(
            f"python oracle.py --a {a} --delta {delta} --f 7 --d {dl} "
            f"--out out/{n}.json > out/{n}.log 2>&1"
        )
print("\n".join(jobs))
