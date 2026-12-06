"""The point-matched tensors' per-row observer radius — momwire#1905 item 2.

`sinusoidal_field_tensor` and its `_refl`, `_ek` and `_ek_refl` twins take
`a_rows`, one observer radius per row, beside the scalar `a`. A deck with
mixed per-wire radii is then one kernel call, where it was one call per
constant-radius run of observer rows (`_radius_runs`) and a concatenate of
the parts.

Gates:

  * each kernel with `a_rows` equals the run-split calls at the scalar
    radius, stitched, BYTE FOR BYTE (the kernels read the radius only as its
    square, per row);
  * the solver's mixed-radius fill on the two-pass band (free space, PEC and
    the reflection-coefficient ground, both kernels) equals the run-split
    route (`_HAVE_A_ROWS = False`) byte for byte, and a spy counts one call
    per band where the runs made several;
  * the binding refuses an `a_rows` of the wrong length.
"""

from __future__ import annotations

import numpy as np
import pytest

from momwire import sinusoidal as sn
from momwire.sinusoidal import SinusoidalSolver

pytestmark = pytest.mark.skipif(
    not sn._HAVE_A_ROWS, reason="the accelerator does not take a_rows"
)

KERNELS = ("plain", "refl", "ek", "ek_refl")


def _tensor_args(M=37, N=29, seed=5):
    rng = np.random.default_rng(seed)
    obs_c = rng.uniform(-3.0, 3.0, (M, 3))
    obs_t = rng.normal(size=(M, 3))
    obs_t /= np.linalg.norm(obs_t, axis=1)[:, None]
    src_c = rng.uniform(-3.0, 3.0, (N, 3))
    src_t = rng.normal(size=(N, 3))
    src_t /= np.linalg.norm(src_t, axis=1)[:, None]
    seg_h = rng.uniform(0.05, 0.3, N)
    # Three wires' worth of observer radii, in runs as a deck has them.
    a_rows = np.repeat([1e-3, 4e-3, 2.5e-3], [11, 14, M - 25]).astype(np.float64)
    gx, gw = np.polynomial.legendre.leggauss(8)
    refl = tuple(rng.uniform(-1.0, 1.0, (M, N)) for _ in range(5))
    ek = (
        rng.uniform(5e-4, 4e-3, N),
        rng.integers(0, 3, N).astype(np.int8),
        rng.integers(0, 3, N).astype(np.int8),
    )
    return obs_c, obs_t, src_c, src_t, seg_h, a_rows, gx, gw, refl, ek


def _call(kind, rows, a, args, **kw):
    obs_c, obs_t, src_c, src_t, seg_h, _, gx, gw, refl, ek = args
    k, eta = 2 * np.pi / 7.0, 376.73
    head = (
        np.ascontiguousarray(obs_c[rows]),
        np.ascontiguousarray(obs_t[rows]),
        src_c,
        src_t,
        seg_h,
        float(a),
        k,
        eta,
        gx,
        gw,
    )
    tabs = tuple(np.ascontiguousarray(t[rows]) for t in refl)
    eps = complex(13.0, -2.0)
    if kind == "plain":
        return sn._acc.sinusoidal_field_tensor(*head, 0, **kw)
    if kind == "refl":
        return sn._acc.sinusoidal_field_tensor_refl(*head, *tabs, eps, 0, **kw)
    if kind == "ek":
        return sn._acc.sinusoidal_field_tensor_ek(*head, *ek, 0, **kw)
    return sn._acc.sinusoidal_field_tensor_ek_refl(*head, *ek, *tabs, eps, 0, **kw)


@pytest.mark.parametrize("kind", KERNELS)
def test_a_rows_is_the_run_split_calls_to_the_bit(kind):
    args = _tensor_args()
    a_rows = args[5]
    one = _call(kind, slice(None), 0.0, args, a_rows=a_rows)
    bounds = np.flatnonzero(np.diff(a_rows)) + 1
    starts = np.concatenate(([0], bounds))
    stops = np.concatenate((bounds, [a_rows.size]))
    parts = [
        _call(kind, slice(s, e), float(a_rows[s]), args)
        for s, e in zip(starts, stops, strict=True)
    ]
    assert len(parts) == 3
    for i in range(3):
        ref = np.concatenate([p[i] for p in parts], axis=0)
        assert one[i].tobytes() == ref.tobytes()


@pytest.mark.parametrize("kind", KERNELS)
def test_a_rows_of_one_radius_is_the_scalar_call(kind):
    args = _tensor_args()
    M = args[0].shape[0]
    one = _call(kind, slice(None), 0.0, args, a_rows=np.full(M, 2e-3))
    ref = _call(kind, slice(None), 2e-3, args)
    for i in range(3):
        assert one[i].tobytes() == ref[i].tobytes()


@pytest.mark.parametrize("kind", KERNELS)
def test_the_binding_refuses_a_wrong_length(kind):
    args = _tensor_args()
    with pytest.raises(RuntimeError, match="a_rows"):
        _call(kind, slice(None), 0.0, args, a_rows=np.ones(3))


def _stepped(ground, ek):
    """Three parallel dipoles at three radii (three observer-row runs)."""
    wires = [np.array([(-4.0, 1.2 * j, 6.0), (4.0, 1.2 * j, 6.0)]) for j in range(3)]
    kw = dict(
        wires=wires,
        n_per_edge_per_wire=[[21], [17], [25]],
        feeds=[(0, 10.0, 1 + 0j)],
        wavelength=20.0,
        wire_radius=[1e-3, 4e-3, 2e-3],
        extended_kernel=ek,
    )
    if ground == "pec":
        kw.update(ground_z=0.0)
    elif ground == "refl-coef":
        kw.update(ground_z=0.0, ground_eps=(13.0, 0.005), ground_model="refl-coef")
    return kw


TENSORS = (
    "sinusoidal_field_tensor",
    "sinusoidal_field_tensor_refl",
    "sinusoidal_field_tensor_ek",
    "sinusoidal_field_tensor_ek_refl",
)


@pytest.mark.parametrize("ground", ["free", "pec", "refl-coef"])
@pytest.mark.parametrize("ek", [False, True])
def test_the_two_pass_fill_is_one_call_per_band(ground, ek, monkeypatch):
    acc = sn._acc
    seen = {"calls": 0, "a_rows": 0}

    class Spy:
        def __getattr__(self, name):
            f = getattr(acc, name)
            if name not in TENSORS:
                return f

            def spy(*a, **kw):
                seen["calls"] += 1
                seen["a_rows"] += "a_rows" in kw
                return f(*a, **kw)

            return spy

    def fill(per_row):
        seen.update(calls=0, a_rows=0)
        with monkeypatch.context() as m:
            m.setattr(sn, "_acc", Spy())
            # The two-pass band: the fused fill would take free space and
            # PEC itself, with its own per-row radius (momwire#2069).
            m.setattr(sn, "_FILL_ROWS_ACCEL", False)
            m.setattr(sn, "_HAVE_A_ROWS", per_row)
            s = SinusoidalSolver(**_stepped(ground, ek))
            G, _ = s._assemble_Z(s._build_geometry(), s.k)
        return G, dict(seen)

    G1, one = fill(True)
    G0, runs = fill(False)
    assert G1.tobytes() == G0.tobytes()
    assert one["calls"] >= 1 and one["a_rows"] == one["calls"]
    assert runs["a_rows"] == 0
    # Three radii: the run split made three calls where a_rows makes one.
    assert runs["calls"] == 3 * one["calls"]
