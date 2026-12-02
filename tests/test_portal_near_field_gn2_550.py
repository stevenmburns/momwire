"""The nec2 portal's near field over the Sommerfeld ground (momwire#550).

``GN 2`` + ``NE`` used to refuse at the parser: "the near field of a
Sommerfeld half-space is not an image".  The evaluator that answers it —
``direct + C₂·image + remainder``, the remainder from
:mod:`momwire._field_point` — existed since momwire#545, but only the NEC-5
seam composed it.  momwire#1336 moved the composition into
:mod:`momwire._near_readout`, and the portal now asks it the same question.

The gate is the NEC-5 seam itself: the same physical dipole, written once in
each dialect, solved by each door, must print the same near field.  The two
decks cannot be the same MESH — nec2 feeds a segment centre, NEC-5 a node —
so the comparison is made per ampere of feed current (each door's own
``ANTENNA INPUT PARAMETERS`` current), which takes the feed-gap modelling out
and leaves the current distribution and the composition.  Measured on
Skylake 2026-10-04 against a table-scale bar:

    nec2 / NEC-5 segments   worst |E| / scale   worst live phase
          21 / 20              2.12e-3             0.20 deg
          41 / 40              1.27e-3             0.12 deg
          81 / 80              7.94e-4             0.08 deg

converging with the mesh, so what is left is discretisation, not the
composition.  The same deck over ``GN 1`` reads 4.6 % of scale away, which is
what says the finite ground is really being composed rather than aliased to
the PEC image.  The frequencies are chosen so both doors solve at one
wavelength: NEC-5's ``c`` is 299.8 MHz·m (``eznec._serve.SPEED_OF_LIGHT_MHZ_M``)
and the portal's is the SI one.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from momwire.deck import DeckError, parse
from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec5 import _serve
from momwire.dropin.nec2c import _portal

# The table-scale bar and the phase bar, each ~2.4x the 21/20 measurement.
WORST_MAGNITUDE = 5.0e-3
WORST_PHASE_DEG = 0.5

F5 = 14.0
F2 = F5 * 299.792458 / _serve.SPEED_OF_LIGHT_MHZ_M
NE2 = "NE 0 5 1 4 -4. 0. 1. 2. 0. 2."
NE5 = "NE 0,5,1,4,-4.,0.,1.,2.,0.,2."
WIRE = "GW 1 {n} -5. 0. 6. 5. 0. 6. .001"


def _nec2(n=21, ground="GN 2 0 0 0 13. .005", wire=WIRE, ge="GE 1", ne=NE2):
    return (
        "CE elevated dipole over a Sommerfeld ground\n"
        f"{wire.format(n=n)}\n{ge}\n{ground}\n"
        f"EX 0 1 {(n + 1) // 2} 0 1. 0.\nFR 0 1 0 0 {F2!r} 0\n{ne}\n"
    )


def _nec5(n=20):
    return (
        "CM elevated dipole\nCE\n"
        f"GW 1,{n},-5.,0.,6.,5.,0.,6.,.001\nGE 1,-1\nFR 0,1,0,0,{F5!r}\n"
        "GN 0,0,0,0,13.,.005\n"
        f"EX 4,1,{n // 2},0,1.,0.\nPQ 0\n{NE5}\nEN\n"
    )


def _portal_table(text):
    """``(feed current, rows)`` from the portal's printout; rows are
    ``x y z |Ex| ph |Ey| ph |Ez| ph``."""
    out, _err = _portal.render_deck(text)
    printed = "\n".join(out)
    assert "ERROR" not in printed, printed
    current, rows = None, []
    lines = iter(out)
    for line in lines:
        if "ANTENNA INPUT PARAMETERS" in line:
            for row in lines:
                tokens = row.split()
                if len(tokens) == 11 and tokens[0].isdigit():
                    current = complex(float(tokens[4]), float(tokens[5]))
                    break
        if "NEAR ELECTRIC FIELDS" in line:
            for row in lines:
                if "Compute Time" in row:
                    break
                tokens = row.split()
                if len(tokens) != 9:
                    continue
                try:
                    rows.append([float(t) for t in tokens])
                except ValueError:
                    continue
    return current, np.array(rows)


def _portal_refusal(text):
    out, _err = _portal.render_deck(text)
    printed = "\n".join(out)
    assert "NEAR ELECTRIC FIELDS" not in printed
    return printed


def test_gn2_near_field_is_the_nec5_seams_for_the_same_dipole():
    """The capability: an nec2 deck with ``GN 2`` and ``NE`` prints a near
    field, and it is the NEC-5 seam's answer for the same structure."""
    i2, rows2 = _portal_table(_nec2())
    data = _serve.serve(parse_nec5(_nec5()))
    i5 = data.sources[0].current
    rows5 = np.array(
        [
            list(r.point)
            + [x for pair in zip(r.magnitudes, r.phases_deg) for x in pair]
            for r in data.near_fields[0].rows
        ]
    )
    assert rows2.shape == rows5.shape == (20, 9)
    np.testing.assert_allclose(rows2[:, :3], rows5[:, :3])

    mag2 = rows2[:, [3, 5, 7]] / abs(i2)
    mag5 = rows5[:, [3, 5, 7]] / abs(i5)
    scale = mag5.max()
    assert np.abs(mag2 - mag5).max() / scale < WORST_MAGNITUDE

    live = mag5 > 1e-4 * scale
    phase2 = rows2[:, [4, 6, 8]] - np.degrees(np.angle(i2))
    phase5 = rows5[:, [4, 6, 8]] - np.degrees(np.angle(i5))
    wrapped = (phase2 - phase5 + 180.0) % 360.0 - 180.0
    assert np.abs(wrapped[live]).max() < WORST_PHASE_DEG

    # ...and the finite ground is really composed: the PEC image alone (the
    # same deck over GN 1) reads several percent of scale away.
    _i1, rows1 = _portal_table(_nec2(ground="GN 1"))
    assert (
        np.abs(rows1[:, [3, 5, 7]] - rows2[:, [3, 5, 7]]).max()
        / rows2[:, [3, 5, 7]].max()
        > 0.02
    )


def test_gn0_near_field_refuses_by_name_at_the_parser():
    """``GN 0`` is the reflection-coefficient ground: a far-field
    construction with no near-field measurement behind it."""
    with pytest.raises(DeckError) as exc:
        parse(_nec2(ground="GN 0 0 0 0 13. .005"))
    assert str(exc.value) == (
        "NE over the GN 0 reflection-coefficient ground is not supported by "
        "this engine (a reflection coefficient is a far-field construction); "
        "GN 2, the Sommerfeld ground, serves the near field"
    )


def _complex(rows):
    """``(n, 3)`` complex E from ``x y z |Ex| ph |Ey| ph |Ez| ph`` rows."""
    return rows[:, [3, 5, 7]] * np.exp(1j * np.radians(rows[:, [4, 6, 8]]))


def test_the_field_is_continuous_into_the_soil():
    """A grid point in the soil is served since momwire#1659, by the NEC-5
    seam's buried composition (#1653): the transmitted field of the dipole
    above. Read 10 um either side of z = 0 at three points: tangential E
    matches, and the normal D = eps*E_z matches, eps the soil's complex
    permittivity at the deck's frequency. Measured worst 1.4e-4 (tangential)
    and 3.2e-5 (normal D), relative to |E| above: the printout's own
    resolution, whose 0.01 degree phase is 1.7e-4."""
    ne = "NE 0 3 1 2 -3. 1. 1.E-5 3. 0. -2.E-5"
    _i, rows = _portal_table(_nec2(ne=ne))
    # z prints to 0.1 mm, so the soil row reads as -0.0000
    assert rows.shape == (6, 9) and np.all(np.signbit(rows[3:, 2]))
    e = _complex(rows)
    above, below = e[:3], e[3:]
    omega = 2.0 * np.pi * F2 * 1e6
    eps = 13.0 - 1j * 0.005 / (omega * 8.854187817e-12)
    scale = np.linalg.norm(above, axis=1)
    tangential = np.linalg.norm(above[:, :2] - below[:, :2], axis=1) / scale
    normal = np.abs(above[:, 2] - eps * below[:, 2]) / scale
    assert tangential.max() < 5e-4 and normal.max() < 5e-4, (tangential, normal)


def test_a_grid_point_on_a_ground_contact_refuses_by_name():
    """A monopole standing on the ground: the field AT its base is singular
    over a finite ground, so that one cell refuses rather than printing a
    number set by the sampling constant."""
    text = (
        "CE monopole on a Sommerfeld ground\n"
        "GW 1 10 0. 0. 0. 0. 0. 5. .001\nGE 1\nGN 2 0 0 0 13. .005\n"
        "EX 0 1 1 0 1. 0.\nFR 0 1 0 0 14. 0\nNE 0 1 1 1 0. 0. 0. 0. 0. 0.\n"
    )
    printed = _portal_refusal(text)
    assert "where wire 1 stands on the finite ground" in printed


def test_a_buried_deck_reads_the_nec42_slots_table(monkeypatch):
    """A buried dipole's near field, above the ground and in the soil, served
    since momwire#1659: the same composition the NEC-4.2 slot reads, over the
    same portal solve (both doors' bs2), so the tables agree to the digits
    both print (measured 0 here, and on every table of the #1653 d1 deck).

    The launcher's basis and layout are per-process globals that another
    test's `configure_engine` leaves set; this one pins the defaults."""
    from momwire.dropin.nec5 import _nec4

    monkeypatch.setattr(_portal, "_active_basis", _portal._BASES["bs2"])
    monkeypatch.setattr(_portal, "_active_basis_name", "bs2")
    monkeypatch.setattr(_portal, "_active_layout", "nec2c")
    rows = {}
    for z in ("1.", "-.2"):
        ne = f"NE 0 4 1 1 .5 .3 {z} 2. 0. 0."
        text = _nec2(wire="GW 1 {n} -5. 0. -.5 5. 0. -.5 .001", ge="GE -1", ne=ne)
        _i, portal = _portal_table(text)
        printed = _nec4.render(text + "EN\n", basis="bs2")
        assert "NEC ERROR" not in printed, printed[-400:]
        slot = np.array(
            [
                [float(t) for t in line.split()]
                for line in printed.splitlines()
                if re.match(r"\s+-?\d\.\d{4}E[+-]\d\d\s", line)
                and len(line.split()) == 9
            ]
        )
        assert portal.shape == slot.shape == (4, 9)
        np.testing.assert_allclose(portal[:, :3], slot[:, :3])
        a, b = _complex(portal), _complex(slot)
        rel = np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)
        rows[z] = rel.max()
    assert max(rows.values()) < 1e-4, rows
