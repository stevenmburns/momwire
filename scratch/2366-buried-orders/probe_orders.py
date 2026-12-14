"""momwire#2366: bs2's buried pair order and ladder, swept, with #2296's
close-pair rule on.

    python probe_orders.py OUT.jsonl DECK SETTING [SETTING ...]

DECK is a path to a .nec (rendered through the production NEC-5 seam,
`momwire.dropin.nec5._shell.render`, Python route) or one of the built
decks below (`py:crossing`, `py:hub4`, `py:screen12`, `py:slant_m3` ...),
solved with `BSplineSolver(**kw).compute_port_solution()`.

A SETTING is `label=BASE:LADDER`, LADDER a `/`-separated list of
`ratio@order` rungs (empty for none), e.g. `today=128:0.1@32/1.5@16/2@8/4@4`
or `flat256=256:`.

The setting reaches the fill the way the shipped record does: the module
globals `bspline.BURIED_N_QP_PAIR` / `BURIED_PAIR_ORDER_LADDER`, which
`BSplineSolver.n_qp_pair` / `pair_order_ladder` read at resolution time. No
explicit kwarg is passed. Every solve records the solver's resolved
`n_qp_pair` and `pair_order_ladder`, and the row is refused unless they are
the setting's, so a deck that is not buried (or a route that bypasses the
property) cannot report a number for a setting it never ran.

Each row: the port impedance matrix inv(Y) (or Z_in for one port) at full
precision, as JSON [re, im] pairs, and the wall time.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

from momwire import _bspline_close_pairs as cp  # noqa: E402
from momwire import bspline as bs  # noqa: E402
from momwire.dropin.nec5 import _serve, _shell  # noqa: E402


def parse_setting(s):
    label, spec = s.split("=", 1)
    base, lad = spec.split(":", 1)
    ladder = tuple(
        (float(r), int(n)) for r, n in (x.split("@") for x in lad.split("/") if x)
    )
    return label, int(base), ladder


def built(name):
    from test_crossing_serve_524 import crossing_deck, hub_deck
    from test_field_galerkin_914 import screen_deck

    return {
        "py:crossing": lambda: crossing_deck(1),
        "py:hub4": lambda: hub_deck(n_radials=4),
        "py:screen12": lambda: screen_deck(12),
    }[name]()


SEEN = []
_CP_ACCEL = (cp._HAVE_ACCEL, cp._HAVE_ACCEL_IMAGE)


def run(deck):
    SEEN.clear()
    if deck.startswith("py:"):
        s = bs.BSplineSolver(**built(deck))
        sol = s.compute_port_solution()
        SEEN.append((s.n_qp_pair, tuple(s.pair_order_ladder), sol.y))
    else:
        text = _shell.read_deck(Path(deck))
        out = _shell.render(text, basis="bs2", dialect="nec5")
        if "INPUT PARAMETERS" not in out:
            raise RuntimeError(f"{deck}: not served\n{out[-800:]}")
    return SEEN


_real = _serve._port_solution


def _spy(solver, shared):
    sol = _real(solver, shared)
    SEEN.append((solver.n_qp_pair, tuple(solver.pair_order_ladder), sol.y))
    return sol


_serve._port_solution = _spy


def main():
    warnings.simplefilter("ignore")
    out, deck, *settings = sys.argv[1:]
    from threadpoolctl import threadpool_limits

    for s in settings:
        label, base, ladder = parse_setting(s)
        bs.BURIED_N_QP_PAIR = base
        bs.BURIED_PAIR_ORDER_LADDER = ladder
        # the C++ close-pair terms table Gauss orders to 128; a reference
        # above that takes the numpy twin (the same arithmetic, any order)
        cp._HAVE_ACCEL_IMAGE = _CP_ACCEL[1] and base <= 128
        cp._HAVE_ACCEL = _CP_ACCEL[0] and base <= 128
        want_ladder = tuple((r, n) for r, n in ladder if n < base)
        t0 = time.perf_counter()
        with threadpool_limits(limits=1):
            seen = run(deck)
        dt = time.perf_counter() - t0
        assert seen, f"{deck}: no port solution captured"
        zs = []
        for q, lad, y in seen:
            if q != base or tuple(lad) != want_ladder:
                raise RuntimeError(
                    f"{deck} {label}: solver resolved n_qp_pair={q} ladder={lad}, "
                    f"wanted {base} {want_ladder} (not buried, or the route bypassed it)"
                )
            Zp = np.linalg.inv(np.atleast_2d(np.asarray(y, dtype=complex)))
            zs.append([[float(v.real), float(v.imag)] for v in Zp.ravel()])
        row = dict(
            deck=Path(deck).name,
            label=label,
            base=base,
            ladder=[list(x) for x in want_ladder],
            Z=zs,
            wall=dt,
        )
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(
            f"{Path(deck).name:42s} {label:12s} {complex(*zs[0][0]):.10f} {dt:7.1f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
