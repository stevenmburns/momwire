"""momwire#2314 Amendment 3: the F / O-pair-extra job list."""

KS = (16, 12, 10, 8, 5, 4, 3, 2.5)
jobs = []
for a in (0.001, 0.004, 0.01):
    dl = " ".join(f"{k * a:.10g}" for k in (0.5 / a, *KS))
    n = f"of_{a}_0.05_7"
    jobs.append(
        f"python oracle_free.py --a {a} --delta 0.05 --f 7 --d {dl} "
        f"--out out/{n}.json > out/{n}.log 2>&1"
    )
for a in (0.004, 0.01, 0.02):
    dl = " ".join(f"{k * a:.10g}" for k in (0.5 / a, 12, 10))
    n = f"opx_{a}_0.05_7"
    jobs.append(
        f"python oracle_pair.py --a {a} --delta 0.05 --f 7 --d {dl} "
        f"--out out/{n}.json > out/{n}.log 2>&1"
    )
print("\n".join(jobs))
