"""The crossing table's per-thread depth sums (`xcheb::DepthCache`, the
momwire#2344 follow-up): `Table::lookup` keeps each box's depth-contracted
sums h(a, b) for the t[2] it last read, so the rows of a horizontal buried
wire -- one depth z', one t[2] in a box -- contract only the (rho, z) part.
`contract` is cut at its own inner loop for it, so the matrix is the whole
contraction's to the bit.

The gate, and why it is not green by construction: the cross terms with the
cache on (at one and at four threads) against the cache off
(`crossing_cheb_set_depth_cache(False)`, which contracts every row whole,
the shipped `contract`), byte for byte; and the on runs prove the cache RAN,
by the rows it served from held sums (`depth_hits`), and the off run that it
did not. A deck whose rows never repeat a depth would pass the byte check
with the cache idle, which is why the hits are held too.

The deck is invented: a 4 m vertical over six horizontal radials 0.15 m deep.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from momwire._accel import acc

pytestmark = [
    pytest.mark.reach(8),
    pytest.mark.skipif(
        acc is None or not hasattr(acc, "crossing_cheb_set_depth_cache"),
        reason="needs the crossing_cheb core with its depth-sum cache",
    ),
    pytest.mark.filterwarnings("ignore"),
]

SPLIT = Path(__file__).resolve().parents[1] / "scripts" / "core_split"


def _deck() -> str:
    lines = ["CM depth cache (invented): 4 m vertical over 6 radials 0.15 m deep", "CE"]
    lines.append("GW 1 20 0 0 0.15 0 0 4.0 0.0127")
    lines.append("GW 2 2 0 0 0 0 0 0.15 0.001")
    lines.append("GW 3 2 0 0 0 0 0 -0.15 0.001")
    for i in range(6):
        a = 2.0 * np.pi * i / 6.0
        x, y = 4.0 * np.cos(a), 4.0 * np.sin(a)
        lines.append(f"GW {4 + i} 12 0 0 -0.15 {x:.6f} {y:.6f} -0.15 0.001")
    lines += [
        "GE -1",
        "FR 0 1 0 0 14.0",
        "GN 2 0 0 0 13 0.005",
        "EX 0 1 1 0 1 0",
        "XQ",
        "EN",
    ]
    return "\n".join(lines) + "\n"


def test_the_cache_is_the_whole_contraction_to_the_bit(monkeypatch):
    sys.path.insert(0, str(SPLIT))
    import printout_compare as pc

    from momwire import RazorSolver

    seen = {}
    orig = RazorSolver._crossing_cheb_terms

    def spy(self, geom, k, Z, z_of):
        seen.update(solver=self, geom=geom, k=k, n=Z.shape[0])
        return orig(self, geom, k, Z, z_of)

    monkeypatch.setattr(RazorSolver, "_crossing_cheb_terms", spy)
    monkeypatch.setenv("MOMWIRE_X_CROSSING_CHEB", "1")
    # under the size scope: the hook lets this small deck take the table
    prev_pairs = acc.crossing_cheb_set_min_node_pairs(1)
    prev_cache = acc.crossing_cheb_set_depth_cache(True)
    try:
        pc.python_printout(_deck())
        assert "solver" in seen, "the fill never reached the table route"
        s, geom = seen["solver"], seen["geom"]

        def terms(threads: str, cache: bool):
            monkeypatch.setenv("MOMWIRE_THREADS", threads)
            acc.crossing_cheb_set_depth_cache(cache)
            acc.crossing_cheb_counts(True)
            Z = np.zeros((seen["n"], seen["n"]), dtype=complex, order="F")
            why = acc.razor_crossing_cheb(
                s._cxx_kwargs,
                float(seen["k"]),
                Z,
                np.ascontiguousarray(geom["seg_p0"], dtype=np.float64),
                np.ascontiguousarray(geom["wing_seg"], dtype=np.int64),
                True,
            )
            assert why == "", why
            return Z, acc.crossing_cheb_counts(True)

        ref, c_off = terms("4", False)
        on1, c_on1 = terms("1", True)
        on4, c_on4 = terms("4", True)
    finally:
        acc.crossing_cheb_set_depth_cache(prev_cache)
        acc.crossing_cheb_set_min_node_pairs(prev_pairs)

    assert c_off["table_rows"] > 0
    assert c_off["depth_hits"] == 0 and c_off["depth_misses"] == 0
    for c in (c_on1, c_on4):
        assert c["table_rows"] == c_off["table_rows"]
        assert c["depth_hits"] + c["depth_misses"] == c["table_rows"]
        # the radials' rows share one depth: most rows read held sums
        assert c["depth_hits"] > c["depth_misses"], c
    assert np.count_nonzero(ref) > 0
    assert on1.tobytes() == ref.tobytes()
    assert on4.tobytes() == ref.tobytes()
