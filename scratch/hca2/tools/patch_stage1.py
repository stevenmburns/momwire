p="/home/smburns/mw-hca2/scratch/hca2/stage1.py"
s=open(p).read()
old="""        rmax = 31.0 if fam == "above" else np.hypot(SEA_RHO, 2.0)
        r = 1e-3 if fam == "above" else 5e-4"""
new="""        rmax = 31.0 if fam == "above" else np.hypot(SEA_RHO, 2.0)
        r = 1e-3 if fam == "above" else 5e-4
        # hca2-1209: SMALL_K=k builds only the k dyadic shells BELOW 1 mm
        # (R1 in [1e-3 2^-k, 1e-3)), exact doublings onto the main table's
        if fam == "above" and os.environ.get("SMALL_K"):
            r = 1e-3 * 2.0 ** -int(os.environ["SMALL_K"])
            rmax = 1e-3 / 1.0001"""
assert old in s; s=s.replace(old,new)
old='with open(f"runs/table-{soil}-{fam}-{TOL:g}.bin", "wb") as fh:'
new='with open(f"runs/table-{soil}-{fam}-{TOL:g}{os.environ.get(\'TABLE_SUFFIX\', \'\')}.bin", "wb") as fh:'
assert old in s; s=s.replace(old,new)
old='''    if fam == "above":
        rmx, smx = 20.0, 23.0'''
new='''    if fam == "above" and os.environ.get("SMALL_K"):
        lo = 1e-3 * 2.0 ** -int(os.environ["SMALL_K"])
        r1 = np.exp(rng.uniform(np.log(lo), np.log(1e-3), n))
        th = rng.uniform(0, np.pi / 2, n)
        return r1 * np.cos(th), r1 * np.sin(th)
    if fam == "above":
        rmx, smx = 20.0, 23.0'''
assert old in s; s=s.replace(old,new)
open(p,"w").write(s)
print("ok")
