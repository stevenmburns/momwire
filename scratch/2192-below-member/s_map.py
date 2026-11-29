"""Where is the a_below knob strong? S = |Z(a_below = stub) - Z(a_below =
radial)| on the SPREAD deck, momwire bs2 only (no oracle)."""

import decks
import engines

rows = []
for soil in ("A", "poor"):
    for a_s, n_stub, depth in [
        (0.006, 1, 0.15),
        (0.006, 6, 0.15),
        (0.01, 4, 0.1),
        (0.01, 8, 0.1),
        (0.02, 4, 0.1),
        (0.02, 2, 0.1),
    ]:
        a_r = a_s / 8
        t = decks.deck(a_v=a_s, a_s=a_s, a_r=a_r, n_stub=n_stub, depth=depth, soil=soil)
        zn = engines.z_momwire(t, a_below=a_s)
        zf = engines.z_momwire(t, a_below=a_r)
        print(
            f"soil={soil} a_s={a_s} n_stub={n_stub} depth={depth} h/a={depth / n_stub / a_s:.2f} "
            f"Z_node={zn:.4f} Z_far={zf:.4f} S={abs(zn - zf):.4f}",
            flush=True,
        )
