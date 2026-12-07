"""The sinusoidal cost rule's estimate for a deck's direct plan, census
counts taken with the rule lifted (momwire#2047). python predict.py DECK"""

import os
import sys
import warnings

os.environ["MOMWIRE_X_PAIR_REUSE"] = "1"
warnings.simplefilter("ignore")
from momwire import _sin_pair_reuse as pr  # noqa: E402
from momwire import deck as dk  # noqa: E402
from momwire._accel import acc  # noqa: E402

acc.sin_pair_reuse_set_cost_rule(False)
s = dk.build_solver(
    dk.parse(open(sys.argv[1]).read(), "nec2"), basis="sinusoidal"
).solver
s._assemble_Z(s._build_geometry(), s.k)
_, plan = s._sin_reuse_plans["direct"]
P = plan.n_pairs
C = plan.n_classes - (1 if plan.n_near else 0)
R = sum((b[1] - b[0]) * b[2].size for b in plan.near_blocks)
B = len(plan.near_blocks)
served = (
    pr.COST_CLASS * C
    + pr.COST_NEAR_PAIR * R
    + pr.COST_NEAR_BLOCK * B
    + pr.COST_GATHER * P
)
print(sys.argv[1], dict(P=P, C=C, R=R, B=B), "served/declined", round(served / P, 3))
