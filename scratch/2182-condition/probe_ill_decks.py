"""momwire#2182: rcond and the advisory on invented ill-conditioned decks,
through the EZNEC entry (`_shell.render`) on bs2 and razor2p. Each solve's
rcond is read by wrapping `_lapack._warn_ill` (the one place an estimate
lands)."""

import sys
import warnings

from momwire import _lapack
from momwire.dropin.nec5 import _shell

HAIRPIN = """CM invented hairpin: two 10 m wires 2 mm apart, 2 mm bridge in 21 segments
CE
GW 1,21,0.,-5.,8.,0.,5.,8.,.001
GW 2,21,0.,5.,8.,.002,5.,8.,.001
GW 3,21,.002,5.,8.,.002,-5.,8.,.001
GE 0,-1
FR 0,1,0,0,14.9896229
GN -1
EX 4,1,11,0,1.,0.
XQ 0
EN
"""


def dipole(length, mhz, segs=11, radius=0.0005):
    h = length / 2
    return f"""CM invented dipole {length} m at {mhz} MHz
CE
GW 1,{segs},0.,{-h},0.,0.,{h},0.,{radius}
GE 0,-1
FR 0,1,0,0,{mhz}
GN -1
EX 4,1,{segs // 2 + 1},0,1.,0.
XQ 0
EN
"""


DECKS = {
    "hairpin": HAIRPIN,
    "dipole_halfwave": dipole(0.5, 299.793),
    "dipole_1m_1MHz": dipole(1.0, 1.0),
    "dipole_1m_100kHz": dipole(1.0, 0.1),
    "dipole_1m_10kHz": dipole(1.0, 0.01),
    "dipole_0p1m_10kHz": dipole(0.1, 0.01),
}

seen = []
real = _lapack._warn_ill


def spy(rcond, dtype, x, stacklevel=4):
    seen.append(float(rcond))
    return real(rcond, dtype, x, stacklevel=stacklevel + 1)


_lapack._warn_ill = spy

for name, text in DECKS.items():
    if len(sys.argv) > 1 and name not in sys.argv[1:]:
        continue
    for basis in ("bs2", "razor2p"):
        seen.clear()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = _shell.render(text, basis=basis)
        cats = sorted({w.category.__name__ for w in caught})
        z = [
            ln
            for ln in out.splitlines()
            if ln.strip().startswith(("1 ", "2 ", "3 ")) and "E+" in ln
        ][:1]
        err = "NEC ERROR" in out
        print(
            f"{name:20s} {basis:8s} rconds={[f'{r:.2e}' for r in seen]} warned={cats} err={err}"
        )
        for w in caught:
            if w.category.__name__ in ("IllConditioned", "LinAlgWarning"):
                print(
                    "    ",
                    w.category.__name__,
                    str(w.message)[:160],
                    "@",
                    w.filename.split("/")[-1],
                    w.lineno,
                )
                break
