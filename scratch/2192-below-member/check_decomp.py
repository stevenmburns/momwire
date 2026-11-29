"""The per-radius decomposition at ONE below radius must reproduce the
whole-axis spelling (momwire#2192): force it on a deck whose below wires all
sit at a_below and compare Z."""

import numpy as np
import decks
import engines
from momwire import _crossing_fill as cf

orig_g, orig_r = cf.below_line_groups, cf.below_node_radii


def forced_groups(ctx, b_idx):
    return [(float(ctx.a_below), np.asarray(b_idx, dtype=np.int64))]


def forced_radii(ctx, ax):
    return np.full(np.asarray(ax["segof"]).shape, float(ctx.a_below))


for basis in ("bs2", "sg"):
    t = decks.deck(a_v=0.004, a_s=0.006, a_r=0.006)
    z0 = engines.z_momwire(t, basis=basis)
    cf.below_line_groups, cf.below_node_radii = forced_groups, forced_radii
    try:
        z1 = engines.z_momwire(t, basis=basis)
    finally:
        cf.below_line_groups, cf.below_node_radii = orig_g, orig_r
    print(basis, z0, z1, abs(z1 - z0) / abs(z0), flush=True)
