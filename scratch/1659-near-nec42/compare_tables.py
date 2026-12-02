"""Compare NEAR field tables and input impedance between two NEC printouts."""
import sys, re, cmath, math
import numpy as np
def parse(path):
    lines=open(path, errors="replace").read().splitlines()
    tables=[]; z=None; i=0
    while i<len(lines):
        l=lines[i]
        if "ANTENNA INPUT PARAMETERS" in l and z is None:
            for j in range(i+1,i+8):
                f=re.findall(r"-?\d\.\d+E[+-]\d\d", lines[j])
                if len(f)>=9 and lines[j].split()[0].isdigit():
                    z=complex(float(f[4]),float(f[5])); break
        if "NEAR ELECTRIC FIELDS" in l or "NEAR MAGNETIC FIELDS" in l:
            kind="E" if "ELECTRIC" in l else "H"; rows=[]
            j=i+1
            while j<len(lines) and not re.match(r"^\s+-?\d\.\d{4}E[+-]\d\d\s", lines[j]): j+=1
            while j<len(lines) and re.match(r"^\s+-?\d\.\d{4}E[+-]\d\d\s", lines[j]):
                f=[float(x) for x in lines[j].split()]
                p=f[:3]; v=[f[3+2*c]*cmath.exp(1j*math.radians(f[4+2*c])) for c in range(3)]
                rows.append((p,v)); j+=1
            tables.append((kind,rows)); i=j; continue
        i+=1
    return z,tables
za,ta=parse(sys.argv[1]); zb,tb=parse(sys.argv[2])
print(f"Z a={za}  b={zb}  rel={abs(za-zb)/abs(zb) if za and zb else None:.3g}" if za and zb else f"Z {za} {zb}")
assert len(ta)==len(tb),(len(ta),len(tb))
for (ka,ra),(kb,rb) in zip(ta,tb):
    pa=np.array([r[0] for r in ra]); pb=np.array([r[0] for r in rb])
    assert np.allclose(pa,pb,atol=1e-3,rtol=1e-4)
    va=np.array([r[1] for r in ra]); vb=np.array([r[1] for r in rb])
    rel=np.linalg.norm(va-vb,axis=1)/np.linalg.norm(vb,axis=1)
    # ratio of vector magnitudes, the uniform-factor check
    mag=np.linalg.norm(va,axis=1)/np.linalg.norm(vb,axis=1)
    z0=pa[0][2]
    print(f"{ka} z0={z0:+.3g} n={len(rel):3d} x/R {pa[0][0]:.4g}..{pa[-1][0]:.4g} median={np.median(rel):.2e} max={rel.max():.2e} |a|/|b| med={np.median(mag):.4f}")
