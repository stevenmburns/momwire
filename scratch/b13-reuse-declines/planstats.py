"""A deck's sinusoidal direct plan counts: pairs, classes, near pairs, and
the near blocks' rectangle pairs (`kernel_evals` less the classes).

    python planstats.py DECK [DIALECT]
"""

import os
import sys

os.environ["MOMWIRE_X_PAIR_REUSE"] = "1"
from momwire import _sin_pair_reuse as pr  # noqa: E402
from momwire import deck as dk  # noqa: E402

m = dk.parse(open(sys.argv[1]).read(), sys.argv[2] if len(sys.argv) > 2 else "nec2")
s = dk.build_solver(m, basis="sinusoidal").solver
geom = s._build_geometry()
s._assemble_Z(geom, s.k)
print("declined:", s.pair_reuse_declined)
for blk, (plan, _key) in [(b, v[::-1]) for b, v in s._sin_reuse_plans.items()]:
    if isinstance(plan, pr.Declined):
        print(blk, plan)
        continue
    near_rect = sum((b[1] - b[0]) * b[2].size for b in plan.near_blocks)
    P = plan.n_pairs
    print(
        blk,
        dict(
            pairs=P,
            classes=plan.n_classes,
            near=plan.n_near,
            near_rect=near_rect,
            cls_frac=round(plan.n_classes / P, 4),
            near_rect_frac=round(near_rect / P, 4),
        ),
    )

import numpy as np  # noqa: E402

for blk, (key, plan) in s._sin_reuse_plans.items():
    if isinstance(plan, pr.Declined):
        continue
    cls = np.asarray(plan.cls).ravel() >> plan.code_bits
    sizes = np.bincount(cls)
    P = cls.size
    near_cls = (
        np.asarray(plan.cls).ravel()[np.asarray(plan.near_flat)] >> plan.code_bits
    )
    far = np.ones(sizes.size, bool)
    far[np.unique(near_cls)] = False
    Pf = sizes[far].sum()
    s2 = float((sizes[far].astype(np.float64) ** 2).sum())
    print(
        blk,
        "far pairs",
        Pf,
        "far classes",
        far.sum(),
        "simpson K",
        round(Pf * Pf / s2),
        "K/P true",
        round(far.sum() / Pf, 4),
        "simpson K/P",
        round(Pf / s2 * Pf / Pf, 6) if False else round(Pf * Pf / s2 / Pf, 4),
    )
