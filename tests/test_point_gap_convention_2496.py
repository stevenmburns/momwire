"""A point-gap feed on thick wire warns a named advisory (momwire#2496).

Decision (Steve, 12-30): option 2, a named advisory. Warn on a point-gap feed
where the gap-convention drift matters on thick wire, and name the finite-gap
remedy. Nothing is changed or refused, and no answer moves.

What is held:

- the rule's numbers: the coefficient is 4 w eps0 a free, 8 for a base feed
  on a perfect ground, 4 w eps a buried; the effect on the issue's two cases
  is 8 % (a = 1 cm) and 0.8 % (a = 1 mm), on either side of the 2 % bar;
- `PointGapConvention` is a momwire UserWarning, importable without scipy's
  linear algebra or any solver;
- the Python API (bs2, razor2p, sinusoidal, sinusoidal-Galerkin): the issue's
  invented thick dipole warns once, with the same bits as the undecorated
  solve; a thin one is silent; a sweep warns once, naming its worst
  frequency;
- the launchers' seams (the NEC-5 slot, the NEC-4.2 slot): the thick dipole
  warns, a thin one and a drawn 9-source gap are silent; a base-fed monopole
  on a perfect ground reads the coefficient 8 and a buried dipole the soil's
  permittivity, each in a case that the free-space 4 would leave silent;
- a stepping FR warns once per deck; the launcher shows it on stderr only in
  the advisories mode, and the printout is the same bytes either way.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest

from momwire import _point_gap
from momwire._point_gap import BAR, EPS0, Gap, PointGapConvention

LAM = 299792458.0 / 300e6  # 300 MHz
OMEGA = 2.0 * math.pi * 300e6


def _caught(fn):
    """``(result, [PointGapConvention texts])`` of `fn()`."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        out = fn()
    return out, [str(w.message) for w in seen if w.category is PointGapConvention]


# --------------------------------------------------------------------------
# The rule
# --------------------------------------------------------------------------


def test_the_class_is_a_momwire_user_warning_importable_on_its_own():
    """scipy's linear algebra does not come with it (unlike
    `NumericallySingular`, whose base is scipy's, it needs no lazy build): a
    consumer (antennaknobs' recorder keeps momwire's advisories by module)
    can name it as cheaply as `import momwire`."""
    assert issubclass(PointGapConvention, UserWarning)
    assert PointGapConvention.__module__ == "momwire._point_gap"
    code = (
        "import sys; from momwire._point_gap import PointGapConvention; "
        "print([m for m in ('scipy.linalg',) if m in sys.modules])"
    )
    run = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert run.stdout.strip() == "[]"


@pytest.mark.parametrize(
    ("height", "seg", "ground", "kind", "coef"),
    [
        (None, 0.005, None, "free", 4.0),
        (0.3, 0.005, None, "free", 4.0),
        (0.0, 0.005, "pec", "base", 8.0),  # a NEC-5 node gap on the plane
        (0.0025, 0.005, "pec", "base", 8.0),  # a NEC-2 base segment's centre
        (0.0075, 0.005, "pec", "free", 4.0),  # the second segment up
        (2.0, 0.005, "pec", "free", 4.0),
        (0.0, 0.005, complex(13, -2), "free", 4.0),  # on a finite ground
        (-0.5, 0.005, complex(10, -0.06), "buried", 4.0 * abs(complex(10, -0.06))),
    ],
)
def test_the_coefficient_follows_where_the_gap_sits(height, seg, ground, kind, coef):
    got_kind, eps_r = _point_gap.situation(height, seg, ground)
    assert got_kind == kind
    gap = Gap("g", 0.001, 100.0, got_kind, eps_r)
    assert _point_gap.coefficient(gap) == pytest.approx(coef)


def test_the_bar_sits_between_the_issues_two_dipoles():
    """|Z| 120 ohm at 300 MHz: a = 1 cm moves Z by 8 % per e-fold (the
    issue measured 9.6 % between bs2 and NEC-5), a = 1 mm by 0.8 %."""
    thick = _point_gap.effect(Gap("t", 0.01, 120.0, "free"), OMEGA)
    thin = _point_gap.effect(Gap("t", 0.001, 120.0, "free"), OMEGA)
    assert thick == pytest.approx(120.0 * 4 * OMEGA * EPS0 * 0.01)
    assert thick == pytest.approx(0.080, abs=0.001)
    assert thin == pytest.approx(0.0080, abs=0.0001)
    assert thin < BAR / 2 and thick > 3 * BAR
    assert _point_gap.worst([Gap("t", 0.001, 120.0, "free")], OMEGA) is None
    value, gap, n = _point_gap.worst(
        [Gap("thin", 0.001, 120.0, "free"), Gap("thick", 0.01, 120.0, "free")],
        OMEGA,
    )
    assert (gap.label, n) == ("thick", 1)


# --------------------------------------------------------------------------
# The Python API
# --------------------------------------------------------------------------


def _families():
    from momwire import (
        BSplineSolver,
        RazorSolver,
        SinusoidalGalerkinSolver,
        SinusoidalSolver,
    )

    # The thin-wire kernels collapse at segments under a radius
    # (`GapMeshFloor`), so each family runs the kernel that holds there.
    return [
        pytest.param(BSplineSolver, {"exact_kernel": True}, id="bs2"),
        pytest.param(RazorSolver, {"exact_kernel": True}, id="razor2p"),
        pytest.param(SinusoidalSolver, {"extended_kernel": True}, id="sinusoidal"),
        pytest.param(SinusoidalGalerkinSolver, {"extended_kernel": True}, id="sg"),
    ]


def _dipole(cls, radius, nsegs=99, **kw):
    """The issue's invented dipole: 0.5 m, centre fed, 300 MHz."""
    return cls(
        wires=[np.array([[0.0, 0.0, -0.25], [0.0, 0.0, 0.25]])],
        wavelength=LAM,
        wire_radius=radius,
        nsegs=nsegs,
        **kw,
    )


@pytest.mark.parametrize(("cls", "kw"), _families())
def test_the_thick_dipole_warns_once_and_the_answer_does_not_move(cls, kw, monkeypatch):
    solver = _dipole(cls, 0.01, **kw)
    (z, _coeffs), texts = _caught(solver.compute_impedance)
    (text,) = texts
    assert text.startswith("point-gap feed on thick wire: source 0 ")
    assert "radius 10 mm" in text and "300 MHz" in text
    assert "4 w eps0 a" in text
    assert "gap convention" in text and "does not converge" in text
    assert "finite drawn gap" in text and "momwire#2496" in text
    pct = float(text.split("moves Z by about ")[1].split(" %")[0])
    expected = abs(complex(z)) * 4 * OMEGA * EPS0 * 0.01
    assert pct == pytest.approx(100 * expected, rel=0.05)
    # Once per solver.
    _, again = _caught(solver.compute_impedance)
    assert again == []
    # With the check made a no-op, a fresh solver: the same bits.
    monkeypatch.setattr(_point_gap, "advise_solver", lambda *a, **k: None)
    (plain, _), silent = _caught(_dipole(cls, 0.01, **kw).compute_impedance)
    assert silent == []
    assert complex(plain) == complex(z)


@pytest.mark.parametrize(("cls", "kw"), _families())
def test_a_thin_dipole_is_silent(cls, kw):
    (z, _), texts = _caught(_dipole(cls, 0.001, **kw).compute_impedance)
    assert texts == []
    assert abs(complex(z)) * 4 * OMEGA * EPS0 * 0.001 < BAR


def test_a_sweep_warns_once_at_its_worst_frequency():
    from momwire import BSplineSolver

    solver = _dipole(BSplineSolver, 0.01, exact_kernel=True)
    k = 2 * math.pi * np.array([250e6, 300e6, 350e6]) / 299792458.0
    z, texts = _caught(lambda: solver.compute_impedance_swept(k))
    (text,) = texts
    effects = [
        abs(complex(v)) * 4 * EPS0 * 0.01 * kk * 299792458.0 for v, kk in zip(z, k)
    ]
    worst = [250, 300, 350][int(np.argmax(effects))]
    assert f"at {worst} MHz" in text


@pytest.mark.parametrize(
    ("cls", "kw", "swept"),
    [
        pytest.param(*_families()[0].values, False, id="bs2"),
        pytest.param(*_families()[0].values, True, id="bs2-swept"),
        pytest.param(*_families()[1].values, False, id="razor2p"),
        pytest.param(*_families()[1].values, True, id="razor2p-swept"),
    ],
)
def test_the_check_adds_no_frame_to_the_solves_warnings(cls, kw, swept):
    """The advisory is read at each method's return, not by a wrapper: a
    wrapper is a frame, and the warnings these methods raise with a
    `stacklevel` aimed at the caller (as `stacklevel=3` from a helper the
    method calls) would report the wrapper's file instead of the user's."""
    solver = _dipole(cls, 0.01, **kw)
    real = solver._build_geometry

    def probe(*args, **kwargs):
        # probe <- the solve method <- this test
        warnings.warn("frame probe", UserWarning, stacklevel=3)
        return real(*args, **kwargs)

    solver._build_geometry = probe
    k = np.array([2 * math.pi / LAM])
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        if swept:
            solver.compute_impedance_swept(k)
        else:
            solver.compute_impedance()
    probes = [w for w in seen if str(w.message) == "frame probe"]
    # The probe the method calls itself lands here; one a nested helper
    # calls lands in that helper's caller, never in `_point_gap`.
    files = {w.filename for w in probes}
    assert __file__ in files
    assert not any(f.endswith("_point_gap.py") for f in files)
    assert any(w.category is PointGapConvention for w in seen)


def test_an_empty_sweep_reads_nothing():
    from momwire import BSplineSolver

    solver = _dipole(BSplineSolver, 0.01, exact_kernel=True)
    z, texts = _caught(lambda: solver.compute_impedance_swept(np.array([])))
    assert texts == [] and z.size == 0


# --------------------------------------------------------------------------
# The launchers' seams
# --------------------------------------------------------------------------


def _straight(radius, n=99, freq="0 1 0 0 300.0 0"):
    return f"""CM invented straight dipole (momwire#2496)
CE
GW 1 {n} 0 0 -0.25 0 0 0.25 {radius}
GE 0
FR {freq}
EX 0 1 {n // 2 + 1} 0 1.0 0
XQ
EN
"""


def _drawn_gap(radius=0.01, n=297, k=9):
    """A fixed 1.515 cm gap: k sources of 1/k V on adjacent segments."""
    first = n // 2 + 1 - k // 2
    ex = "\n".join(f"EX 0 1 {first + i} 0 {1.0 / k!r} 0" for i in range(k))
    return f"""CM invented dipole, a drawn gap of {k} segments (momwire#2496)
CE
GW 1 {n} 0 0 -0.25 0 0 0.25 {radius}
GE 0
FR 0 1 0 0 300.0 0
{ex}
XQ
EN
"""


def _monopole(radius, n=25):
    return f"""CM invented base-fed monopole on a perfect ground (momwire#2496)
CE
GW 1 {n} 0 0 0 0 0 0.25 {radius}
GE 1
GN 1
FR 0 1 0 0 300.0 0
EX 0 1 1 0 1.0 0
XQ
EN
"""


def _buried(radius, n=33):
    return f"""CM invented buried dipole (momwire#2496)
CE
GW 1 {n} 0 -0.25 -0.5 0 0.25 -0.5 {radius}
GE -1
GN 2 0 0 0 10.0 0.001
FR 0 1 0 0 300.0 0
EX 0 1 {n // 2 + 1} 0 1.0 0
XQ
EN
"""


def _render(text, basis, dialect):
    from momwire.dropin.nec5 import _shell

    return _caught(lambda: _shell.render(text, basis=basis, dialect=dialect))


SEAMS = [
    pytest.param("bs2", "nec5", id="nec5-bs2"),
    pytest.param("razor2p", "nec5", id="nec5-razor2p"),
    pytest.param("sg", "nec5", id="nec5-sg"),
    pytest.param("bs2", "nec4", id="nec42-bs2"),
    pytest.param("sinusoidal", "nec4", id="nec42-sinusoidal"),
]


@pytest.mark.parametrize(("basis", "dialect"), SEAMS)
def test_the_seam_warns_on_the_thick_dipole_alone(basis, dialect):
    printout, texts = _render(_straight(0.01), basis, dialect)
    (text,) = texts
    assert text.startswith("point-gap feed on thick wire: the source on ")
    assert "momwire#2496" in text
    assert "ANTENNA INPUT PARAMETERS" in printout
    _, thin = _render(_straight(0.001), basis, dialect)
    assert thin == []


@pytest.mark.parametrize(("basis", "dialect"), SEAMS[:1] + SEAMS[3:4])
def test_a_drawn_gap_is_silent(basis, dialect):
    """Nine sources of 1/9 V across 1.515 cm of the 1 cm dipole: each reads
    a ninth of the gap's Z, about 0.9 % each, under the bar."""
    printout, texts = _render(_drawn_gap(), basis, dialect)
    assert texts == []
    assert "ANTENNA INPUT PARAMETERS" in printout


@pytest.mark.parametrize("dialect", ["nec5", "nec4"])
def test_a_base_feed_on_a_perfect_ground_reads_the_image(dialect):
    """At a = 4 mm the monopole's ~2.8 % is 8 w eps0 a; at 4 it would be
    1.4 %, under the bar. 2 mm stays silent."""
    if dialect == "nec5":
        text = _monopole(0.004).replace("EX 0 1 1 0", "EX 0 1 -1 0")
    else:
        text = _monopole(0.004)
    _, texts = _render(text, "bs2", dialect)
    (msg,) = texts
    assert "8 w eps0 a" in msg and "base feed on a perfect ground" in msg
    _, thin = _render(text.replace(" 0.004\n", " 0.002\n"), "bs2", dialect)
    assert thin == []


@pytest.mark.parametrize("basis", ["bs2", "sg"])
def test_a_buried_feed_reads_the_soils_permittivity(basis):
    """eps_r 10: a 1 mm buried dipole's ~5.7 % would read 0.6 % in free
    space's 4 w eps0 a."""
    _, texts = _render(_buried(0.001), basis, "nec4")
    (msg,) = texts
    assert "It is buried" in msg and "|eps_r| 10" in msg
    assert "40 w eps0 a" in msg


@pytest.mark.parametrize("dialect", ["nec5", "nec4"])
def test_a_stepping_fr_warns_once_per_deck(dialect):
    printout, texts = _render(
        _straight(0.01, freq="0 3 0 0 280.0 20.0"), "bs2", dialect
    )
    assert len(texts) == 1
    assert printout.count("ANTENNA INPUT PARAMETERS") == 3


@pytest.mark.integration
def test_the_launcher_shows_it_on_stderr_only_when_asked(tmp_path):
    """A subprocess, as `test_numerically_singular_2473` does: pytest's own
    recorder would take the warning before the launcher's display could."""
    from momwire.dropin.nec5 import _shell

    src = tmp_path / "thick.nec"
    src.write_text(_straight(0.01))
    lines, printouts = {}, {}
    for mode in ("deck", "off"):
        dst = tmp_path / f"thick-{mode}.out"
        code = (
            "import sys; from momwire.dropin.nec5 import _shell; "
            f"sys.exit(_shell.main([{str(src)!r}, {str(dst)!r}], basis='bs2'))"
        )
        env = {**os.environ, _shell.ADVISORIES_ENV: mode}
        run = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, env=env
        )
        assert run.returncode == 0, run.stderr
        lines[mode] = [
            ln for ln in run.stderr.splitlines() if ln.startswith("PointGapConvention")
        ]
        printouts[mode] = dst.read_bytes()
    (line,) = lines["deck"]
    assert line.startswith("PointGapConvention: point-gap feed on thick wire")
    assert lines["off"] == []
    assert printouts["deck"] == printouts["off"]
    assert b"point-gap" not in printouts["deck"]
