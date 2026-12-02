"""Per-table residual after the best single complex factor (a ~ alpha*b)."""
import sys, numpy as np
sys.argv=[sys.argv[0]]+sys.argv[1:]
exec(open(sys.argv[0].replace("fit_scalar.py","compare_tables.py")).read().split("za,ta=parse")[0])
_,ta=parse(sys.argv[1]); _,tb=parse(sys.argv[2])
for (ka,ra),(kb,rb) in zip(ta,tb):
    a=np.array([r[1] for r in ra]).ravel(); b=np.array([r[1] for r in rb]).ravel()
    al=np.vdot(b,a)/np.vdot(b,b); res=np.linalg.norm(a-al*b)/np.linalg.norm(a)
    print(f"{ka} z0={ra[0][0][2]:+.3g} |alpha|={abs(al):.4f} arg={np.degrees(np.angle(al)):+.2f} resid={res:.2e}")
