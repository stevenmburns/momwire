p="/home/smburns/mw-hca2/scratch/hca2/stage1.py"
s=open(p).read()
old="N_EVAL = 0\n"
new='''N_EVAL = 0
# hca2-1209: FORCE_J_R1=x evaluates every above node with R1 < x on the
# Bessel (fig-13) contour, the Hankel form's small-R1 cancellation measured
# against the fresh reference (REF-M) at 1e-6 there; the Zin move it makes is
# the sensitivity of the decks to that error.
if os.environ.get("FORCE_J_R1") and fam == "above":
    _orig_batch = S._six_integrals_batch
    _xj = float(os.environ["FORCE_J_R1"])
    def _batch_j(eps_t, k2, rho, h, rtol=1e-9, form=None, cancel_flag=0):
        rho = np.asarray(rho, float); h = np.asarray(h, float)
        out = _orig_batch(eps_t, k2, rho, h, rtol, form, cancel_flag)
        m = (np.hypot(rho, h) < _xj) & (rho >= 2 * h) & (h > 0)
        if m.any():
            out[m] = _orig_batch(eps_t, k2, rho[m], h[m], rtol, "J", cancel_flag)
        return out
    S._six_integrals_batch = _batch_j
'''
assert old in s
s=s.replace(old,new,1)
# os must be imported before this point
s=s.replace("import json\nimport sys\n","import json\nimport os\nimport sys\n",1)
open(p,"w").write(s)
print("ok")
