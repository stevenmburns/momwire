"""momwire#2407: sector vs dense Y with the exact kernel on, on the decks of
tests/test_sector_exact_kernel_2407.py, counting which correction ran
(restricted on the route, unrestricted on the dense solve)."""

import collections
import sys

sys.path.insert(0, "tests")

import test_sector_exact_kernel_2407 as T  # noqa: E402

from momwire import BSplineSolver  # noqa: E402
from momwire import _mirror_symmetry as ms  # noqa: E402
from momwire import _substructure as ss  # noqa: E402

calls = collections.Counter()
orig = BSplineSolver._add_exact_kernel_correction


def spy(self, *a, restrict=None, **k):
    calls["restricted" if restrict is not None else "dense"] += 1
    return orig(self, *a, restrict=restrict, **k)


BSplineSolver._add_exact_kernel_correction = spy


def one(kw, **route):
    calls.clear()
    d = T._solver(kw, **route.pop("dense", {}))
    yd = T._y(d)
    cd = dict(calls)
    calls.clear()
    s = T._solver(kw, **route)
    ys = T._y(s)
    return s, T._rel(ys, yd), cd, dict(calls)


for deck in T.DECKS:
    for ek in ("auto", True):
        s, rel, cd, cs = one(T.DECKS[deck](exact_kernel=ek), rotational_symmetry=True)
        print(
            f"{deck:15} ek={ek!s:5} Y rel={rel:.2e} dense calls={cd} "
            f"sector calls={cs} spread={s._rotational_copy_spread:.1e}"
        )
ms.MIRRORS = "off"
ss.SUBSTRUCTURE = "off"
for g, th in (
    ("sommerfeld", False),
    ("buried", False),
    ("sommerfeld", True),
    ("buried", True),
):
    kw = T._headed(g, th) | {"exact_kernel": True}
    s, rel, _cd, cs = one(kw, partial_rotational_symmetry=True)
    m = s._rotational_map
    reading = "mirror" if m.group is not None else "split" if m.split else "harmonic"
    print(
        f"partial {g:10} thick={th!s:5} reading={reading} Y rel={rel:.2e} sector calls={cs}"
    )
