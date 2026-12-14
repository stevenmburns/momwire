"""momwire#2296 round 2: the junction/hub pins the touching pairs move.
Rule off at q = 32 / 64 / 128 (ladder off) against the rule on at the
default order: does the moved pin land on the quadrature limit?"""

import sys
import warnings

sys.path.insert(0, "tests")
from momwire import _bspline_close_pairs as cp  # noqa: E402
from momwire.bspline import BSplineSolver  # noqa: E402
from test_momwire import _fandipole_two_band_sim  # noqa: E402
from test_sg_fan_rise_free_space_1344 import _free  # noqa: E402

warnings.simplefilter("ignore")


def fan_d1(**kw):
    return _fandipole_two_band_sim(
        20, 299_792_458.0 / 14.3e6, solver_cls=BSplineSolver, degree=1, **kw
    )


def fan_1344(**kw):
    return BSplineSolver(**_free(**kw))


def z(build, on, **kw):
    cp.ENABLED = on
    try:
        return complex(build(**kw).compute_impedance()[0])
    finally:
        cp.ENABLED = True


for name, build in (("tent fandipole", fan_d1), ("1344 fan rise (bs2)", fan_1344)):
    ref = z(build, False, n_qp_pair=128, pair_order_ladder=())
    print(f"{name}: ref(off,q128)={ref:.10f}", flush=True)
    for q in (8, 32, 64):
        zz = z(build, False, n_qp_pair=q, pair_order_ladder=())
        print(
            f"  off q={q:3d} {zz:.10f} rel {abs(zz - ref) / abs(ref):.3e}", flush=True
        )
    for lab, on in (("on  default", True), ("off default", False)):
        zz = z(build, on)
        print(f"  {lab} {zz:.10f} rel {abs(zz - ref) / abs(ref):.3e}", flush=True)
