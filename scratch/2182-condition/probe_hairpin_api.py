"""momwire#2182: the #1971 hairpin through the Python API (reduced kernel),
and the hairpin deck through other dialects/bases."""

import warnings

import numpy as np

from momwire import _lapack, razor
from momwire.razor import RazorSolver
from momwire.dropin.nec5 import _shell

from pathlib import Path

seen = []
real = _lapack._warn_ill


def spy(rcond, dtype, x, stacklevel=4):
    seen.append(float(rcond))
    return real(rcond, dtype, x, stacklevel=stacklevel + 1)


_lapack._warn_ill = spy
razor._RAZOR_CXX = False


def hairpin(x0=3.3):
    ws = [
        [[0, -5, 8], [0, 5, 8]],
        [[0, 5, 8], [0.002, 5, 8]],
        [[0.002, 5, 8], [0.002, -5, 8]],
    ]
    return [np.array(w, dtype=float) + [x0, 0.0, 0.0] for w in ws]


for ek in (False, True):
    for exk in (False, True):
        seen.clear()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                s = RazorSolver(
                    wires=hairpin(),
                    n_per_edge_per_wire=[[21], [21], [21]],
                    feeds=[(0, 5.238095238095238, 1 + 0j)],
                    wire_radius=0.001,
                    wavelength=20.0,
                    nec5_quadrature=True,
                    extended_kernel=ek,
                    exact_kernel=exk,
                )
                z = complex(1.0 / s.compute_port_solution().y[0, 0])
            except Exception as e:  # noqa: BLE001
                z = repr(e)[:100]
        print(
            f"razor api ek={ek} exact={exk} rconds={[f'{r:.2e}' for r in seen]} Z={z} warned={sorted({w.category.__name__ for w in caught})}"
        )

HP = (
    open(Path(__file__).with_name("probe_ill_decks.py"))
    .read()
    .split('HAIRPIN = """')[1]
    .split('"""')[0]
)
for dialect, basis in (("nec4", "sinusoidal"), ("nec4", "bs2"), ("nec5", "sg")):
    seen.clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            out = _shell.render(HP, basis=basis, dialect=dialect)
        except Exception as e:  # noqa: BLE001
            out = repr(e)
    print(
        f"deck {dialect} {basis} rconds={[f'{r:.2e}' for r in seen]} warned={sorted({w.category.__name__ for w in caught})} err={'NEC ERROR' in out}"
    )
