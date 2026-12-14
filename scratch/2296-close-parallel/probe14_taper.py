"""momwire#2296: the taper ladder's moved bspline cells against their own
quadrature limit. At each deck's coarsest rung, the rule-off fill at
n_qp_pair = 8 (the old golden), 32, 64 and 128, and the rule-on fill at the
default order (the new golden)."""

import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import capture_taper_nec5_lane as cap  # noqa: E402

from momwire import BSplineSolver  # noqa: E402
from momwire import _bspline_close_pairs as cp  # noqa: E402

warnings.simplefilter("ignore")


def z(name, n_per_sec, degree, ek, **kw):
    g = cap.GEOMS[name]
    wires, radii, junctions = cap.wires_of(g["sections"])
    fed = g["fed"] - 1
    sec_len = float(((wires[fed][1] - wires[fed][0]) ** 2).sum() ** 0.5)
    s = BSplineSolver(
        wires=wires,
        n_per_edge_per_wire=[[n_per_sec]] * len(wires),
        wire_radius=radii,
        wavelength=cap.WL,
        feed_wire_index=fed,
        feed_arclength=sec_len / 2.0,
        degree=degree,
        extended_kernel=ek,
        junctions=junctions,
        **kw,
    )
    return complex(s.compute_impedance()[0])


for name, degree, ek in (
    ("thin", 2, False),
    ("step2", 2, True),
    ("ward", 1, True),
    ("fat", 1, False),
):
    n = cap.LADDER_PER_SEC[name][0]
    cp.ENABLED = False
    off = {q: z(name, n, degree, ek, n_qp_pair=q) for q in (8, 32, 64, 128)}
    cp.ENABLED = True
    on = z(name, n, degree, ek)
    lim = off[128]
    print(
        f"{name} bs{degree}{'-ek' if ek else ''} n/sec={n}: "
        + " ".join(f"off q={q} {abs(v - lim):.2e}" for q, v in off.items() if q != 128)
        + f" | on q=8 {abs(on - lim):.2e} | limit {lim:.6f}",
        flush=True,
    )
