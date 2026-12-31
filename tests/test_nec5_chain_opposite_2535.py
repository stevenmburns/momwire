"""Collinear cards drawn in opposite directions chain too (momwire#2535).

momwire#2507 joined two cards only where one's end 2 meets the next one's
end 1. A dipole drawn as two halves both running out from the centre meets
end 1 to end 1, stayed a C0 junction, and read +0.355 omega eps0 a off the
one-card spelling (1 cm, N 36). `_serve._chain_collinear` now joins the two
whichever way each is drawn, so some runs go against their card, and the
deck's convention (each card's current and port sign along its own end 1 ->
end 2) is put back on the way out:

- the element current is minus the piece's (`_Mesh.reversed_elements`), the
  elements counted from the other end; the charge density needs no sign;
- the port sign is the card's, not the piece end's (`_site_for`).

A single port cannot show a wrong port sign in Zin (V and I turn together),
so the spellings here carry several ports, loads, TL and NT ends on cards of
mixed sense, and are compared in every printed quantity, unrounded.
"""

from __future__ import annotations

import itertools
import os
import warnings

import numpy as np
import pytest
from test_nec5_chain_collinear_2507 import (
    EPS0,
    OMEGA,
    TAIL,
    _chains,
    _deck,
    _mesh,
    test_the_cxx_seam_chains_as_python_does as _cxx_seam,
    test_the_executable_prints_python_s_bytes as _exe_bytes,
)

from momwire import RazorSolver
from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec5 import _serve
from momwire.dropin.nec5._shell import close_deck


class _Line:
    """One straight wire of ``n`` elements from ``p`` to ``q``, written as
    cards cut at the nodes ``cuts``: card ``k`` drawn along the line
    (``senses[k]`` +1) or against it (-1), and written in ``order``."""

    def __init__(self, p, q, n, cuts=(), senses=None, order=None, a=0.01, tag=1):
        p, q = np.array(p, float), np.array(q, float)
        at = [0, *cuts, n]
        senses = senses or [1] * (len(at) - 1)
        order = order or range(len(at) - 1)
        self.n, self.a = n, a
        self.cards = [
            (
                tag + i,
                at[k],
                at[k + 1],
                p + (q - p) * (at[k] / n),
                p + (q - p) * (at[k + 1] / n),
                senses[k],
            )
            for i, k in enumerate(order)
        ]

    @property
    def gw(self):
        text = ""
        for tag, a, b, x, y, sense in self.cards:
            ends = (*x, *y) if sense > 0 else (*y, *x)
            text += f"GW {tag} {b - a} " + " ".join(f"{v:.17g}" for v in ends)
            text += f" {self.a}\n"
        return text

    def at(self, k, after=True):
        """``(tag, node, sense)`` naming the line's node ``k``; at a joint,
        through the card after it or before it."""
        named = None
        for tag, a, b, _x, _y, sense in self.cards:
            if a <= k <= b:
                here = (tag, (k - a if sense > 0 else b - k) or -1, sense)
                if a < k < b:
                    return here
                if named is None or (k == a) == after:
                    named = here
        return named

    def ex(self, k, v, after=True):
        """1 V along the LINE is -1 V along a card drawn against it."""
        tag, node, sense = self.at(k, after)
        v = complex(v) * sense
        return f"EX 0 {tag} {node} 0 {v.real} {v.imag}\n"

    def ld(self, k, r, x):
        tag, node, _ = self.at(k)
        where = f"{node} 2" if node > 0 else "1 1"
        return f"LD 4 {tag} {where} {r} {x}\n"

    def tl(self, k, other, j, z0, length):
        """One end turned round is a crossed line, which NEC spells with a
        negative Z0."""
        (t, n, s), (u, m, w) = self.at(k), other.at(j)
        return f"TL {t} {n} {u} {m} {z0 * s * w} {length} 0 0 0 0\n"

    def nt(self, k, other, j, y11, y12, y22):
        (t, n, s), (u, m, w) = self.at(k), other.at(j)
        y12 = y12 * s * w
        cells = [y11.real, y11.imag, y12.real, y12.imag, y22.real, y22.imag]
        return f"NT {t} {n} {u} {m} " + " ".join(map(str, cells)) + "\n"

    def elements(self):
        """Deck element -> ``(element along the line, sense)``."""
        for _tag, a, b, _x, _y, sense in self.cards:
            for e in range(a, b) if sense > 0 else range(b - 1, a - 1, -1):
                yield e, sense


_FIELDS = (
    "PQ 0 0 0 0\nRP 0 4 3 1000 10 0 25 80 0 0\n"
    "NE 0 2 1 2 0.3 0.1 0.35 0.2 0 0.2\nNH 0 2 1 2 0.3 0.1 0.35 0.2 0 0.2\n"
)


def _serve_deck(text, basis="bs2"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _serve.serve(parse_nec5(close_deck(text)), basis=basis)


def _polar(magnitudes, degrees):
    return np.asarray(magnitudes) * np.exp(1j * np.radians(np.asarray(degrees)))


def _readings(data, line, ports):
    """Everything the printout holds, along the LINE: ``ports`` are the
    sources' ``(node, after)``. The line's cards come first in the deck."""
    order = list(line.elements())
    along = np.zeros((2, line.n), complex)
    for (e, sense), i, q in zip(order, data.currents, data.charges, strict=False):
        along[:, e] = sense * complex(i.real, i.imag), _polar(q.magnitude, q.phase_deg)
    senses = [line.at(k, after)[2] for k, after in ports]
    sources = list(zip(senses, data.sources, strict=True))
    (rp,) = data.patterns
    e_field, h_field = data.near_fields
    return {
        "I": along[0],
        "charge": along[1],
        "Z": np.array([s.impedance for s in data.sources]),
        "V": np.array([q * s.voltage for q, s in sources]),
        "I in": np.array([q * s.current for q, s in sources]),
        "network Z": np.array([p.impedance for p in data.network_excitation]),
        "power": np.array([data.power.input_power, data.power.wire_loss]),
        "far": _polar(
            [(r.e_theta_magnitude, r.e_phi_magnitude) for r in rp.rows],
            [(r.e_theta_phase_deg, r.e_phi_phase_deg) for r in rp.rows],
        ),
        "near E": np.array([_polar(r.magnitudes, r.phases_deg) for r in e_field.rows]),
        "near H": np.array([_polar(r.magnitudes, r.phases_deg) for r in h_field.rows]),
    }


def _apart(a, b):
    """Each reading's largest difference over its largest entry."""
    return {
        k: float(np.abs(a[k] - b[k]).max() / np.abs(a[k]).max())
        for k in a
        if a[k].size and np.abs(a[k]).max() > 0
    }


_OTHER = _Line((0.13, 0, -0.2), (0.13, 0, 0.2), 10, tag=9)
_FREE = ((0.02, -0.01, -0.25), (0.02, -0.01, 0.25), 36, 0.01)
_FLAT = ((0, 0, 0.4), (0.3, 0.4, 0.4), 36, 0.01)
_MAST = ((0, 0, 0), (0, 0, 0.24), 36, 0.002)
_V = (1.0, 0.4 - 0.7j, -0.2 + 0.9j)


def _cards(case, line):
    """``(cards, tail, ports, other wires)`` of one case on one spelling."""
    if case == "three ports and loads":
        ports = (3, 19, 30)
        cards = "".join(line.ex(k, v) for k, v in zip(ports, _V, strict=True))
        return cards + line.ld(9, 50, 30) + line.ld(28, 0, -200), TAIL, ports, ""
    if case == "TL and NT":
        cards = (
            line.ex(19, 1.0)
            + line.tl(30, _OTHER, 5, 75.0, 0.17)
            + line.tl(12, _OTHER, 3, 110.0, 0.31)
        )
        return cards, TAIL, (19,), _OTHER.gw
    if case == "NT":
        y = (0.01 - 0.003j, -0.004 + 0.006j, 0.008 + 0.001j)
        return line.ex(19, 1.0) + line.nt(30, _OTHER, 5, *y), TAIL, (19,), _OTHER.gw
    if case == "wire loading":
        cards = "".join(f"LD 5 {c[0]} 0 0 2.0E+4\n" for c in line.cards)
        return line.ex(19, 1.0) + cards, TAIL, (19,), ""
    if case == "over GN 2":
        tail = "GE -1\nGN 2 0 0 0 13 0.005\nFR 0 1 0 0 300.0 0\n"
        return line.ex(19, 1.0) + line.ex(30, _V[1]), tail, (19, 30), ""
    assert case == "fed and loaded at the ground"
    tail = "GE 1\nGN 1\nFR 0 1 0 0 300.0 0\n"
    return line.ex(0, 1.0) + line.ex(19, _V[1]) + line.ld(9, 20, 35), tail, (0, 19), ""


_LINES = {"over GN 2": _FLAT, "fed and loaded at the ground": _MAST}
_CASES = (
    "three ports and loads",
    "TL and NT",
    "NT",
    "wire loading",
    "over GN 2",
    "fed and loaded at the ground",
)


def _spelled(case, cuts=(), senses=None, order=None):
    """``(line, deck, ports)``."""
    p, q, n, a = _LINES.get(case, _FREE)
    line = _Line(p, q, n, cuts, senses, order, a=a)
    cards, tail, ports, others = _cards(case, line)
    return line, _deck(line.gw + others, cards + _FIELDS, tail), ports


def _read(case, *spelling, basis="bs2"):
    line, text, ports = _spelled(case, *spelling)
    data = _serve_deck(text, basis)
    return _readings(data, line, [(k, True) for k in ports])


_MIXED = [
    ((18,), (-1, 1), None),  # end 1 to end 1
    ((18,), (1, -1), None),  # end 2 to end 2
    ((18,), (1, -1), (1, 0)),  # and the second half written first
    ((7, 25), (1, -1, 1), None),
    ((7, 25), (-1, -1, 1), None),
    ((7, 25), (-1, 1, -1), (2, 0, 1)),
]


@pytest.mark.parametrize("spelling", _MIXED, ids=lambda s: f"{s[1]}{s[2] or ''}")
@pytest.mark.parametrize("case", _CASES)
def test_cards_of_mixed_sense_read_as_cards_of_one_sense(case, spelling):
    """Every reading, on the line: the mixed spelling is the one-way chain of
    the same cards (momwire#2507) to round-off, and the one card. The one
    card is held looser on purpose: on thin wire the fill integrates two
    segments of one edge and of two edges by different rules, which agree to
    ~1e-9 and were 1e-9 apart on momwire#2507's chain already."""
    cuts, _senses, _order = spelling
    line, text, _ = _spelled(case, *spelling)
    assert _chains(text) and _mesh(text).reversed_elements
    mixed = _read(case, *spelling)
    apart = _apart(_read(case, cuts), mixed)
    assert max(apart.values()) < 1e-11, apart
    apart = _apart(_read(case), mixed)
    assert max(apart.values()) < 1e-7, apart


@pytest.mark.parametrize("basis", ["bs1", "hmatrix", "arrayblock"])
def test_the_other_node_gap_bases_agree_too(basis):
    for spelling in _MIXED:
        apart = _apart(
            _read("three ports and loads", spelling[0], basis=basis),
            _read("three ports and loads", *spelling, basis=basis),
        )
        assert max(apart.values()) < 1e-9, (spelling, apart)


def test_cards_of_unequal_segment_length_agree():
    """10 elements on 0.15 m and 22 on 0.35 m: no one-card twin, so the
    one-way chain is the reference."""

    def read(senses):
        line = _Line((0, 0, -0.25), (0, 0, 0.25), 32, (10,), senses)
        short, long = line.cards
        z = np.array([0, 0, -0.10])
        line.cards = [(*short[:4], z, short[5]), (*long[:3], z, *long[4:])]
        text = _deck(line.gw, line.ex(11, 1.0) + line.ex(6, _V[1]) + _FIELDS)
        assert len(_chains(text)) == 1
        return _readings(_serve_deck(text), line, [(11, True), (6, True)])

    one_way = read([1, 1])
    for senses in ([-1, 1], [1, -1], [-1, -1]):
        apart = _apart(one_way, read(senses))
        assert max(apart.values()) < 1e-11, (senses, apart)


def test_a_joint_port_named_through_both_cards_keeps_its_signs():
    """Four cards, a source on each side of the middle joint (one gap, two
    addresses, `_assign_columns`), and both cards chained on to a card
    further out: all 16 senses."""

    def read(senses):
        line = _Line(*_FREE[:3], (6, 18, 27), list(senses))
        cards = line.ex(18, 1.0, after=False) + line.ex(18, _V[1]) + line.ex(30, _V[2])
        text = _deck(line.gw, cards + _FIELDS)
        assert [len(labels) for labels, _ in _chains(text)] == [2, 2]
        ports = [(18, False), (18, True), (30, True)]
        return _readings(_serve_deck(text), line, ports)

    one_way = read((1, 1, 1, 1))
    for senses in itertools.product((1, -1), repeat=4):
        apart = _apart(one_way, read(senses))
        assert max(apart.values()) < 1e-11, (senses, apart)


def _dipole(senses, n=36, a=0.01):
    """The issue's dipole, fed one segment past its centre."""
    line = _Line((0, 0, -0.25), (0, 0, 0.25), n, (n // 2,) if senses else (), senses)
    line.a = a
    return _deck(line.gw, line.ex(n // 2 + 1, 1.0))


@pytest.mark.parametrize("a", [0.003, 0.01])
@pytest.mark.parametrize("n", [36, 108])
def test_the_issue_s_dipole_reads_the_one_card_dipole(n, a):
    """S2 - S1, in omega eps0 a: 0.355j before at 1 cm, N 36."""
    one = _serve_deck(_dipole(None, n, a)).sources[0].impedance
    for senses in ((-1, 1), (1, -1)):
        two = _serve_deck(_dipole(senses, n, a)).sources[0].impedance
        assert abs(1 / two - 1 / one) / (OMEGA * EPS0 * a) < 1e-5


def test_the_split_comes_back_without_the_opposite_joints(monkeypatch):
    """Tripwire: with only the joints of two like ends left out (main before
    momwire#2535), the mixed spellings are 0.355 omega eps0 a off again and
    the one-way spelling is not."""
    link = _serve._chain_link

    def one_way_only(*args):
        (_p, p_end), (_q, q_end) = args[-2:]
        return p_end != q_end and link(*args)

    monkeypatch.setattr(_serve, "_chain_link", one_way_only)
    one = _serve_deck(_dipole(None)).sources[0].impedance

    def off(senses):
        two = _serve_deck(_dipole(senses)).sources[0].impedance
        return (1 / two - 1 / one) / (OMEGA * EPS0 * 0.01)

    assert abs(off((1, 1))) < 1e-5
    for senses in ((-1, 1), (1, -1)):
        assert 0.35 < off(senses).imag < 0.36 and abs(off(senses).real) < 1e-3


def test_the_mesh_of_end_1_to_end_1():
    """Card 1 runs down from the centre, card 2 up, fed at card 2's node 1.
    The chain runs the way card 1, the lower-numbered piece, does, so card
    2's first element is the reversed one; its node 1 is where the chain
    starts, and the port sign there is card 2's: 2,1 is the start of the
    piece past the gap."""
    mesh = _mesh(_dipole((-1, 1)))
    chain, rest = mesh.pieces
    # card 2's cut half is walked first: the chain enters card 1 at its end 1
    assert (chain.labels, chain.edge_elements) == ((2, 1), [1, 18])
    assert (chain.first_node, chain.last_node) == (1, 18)
    assert chain.points[:, 2].tolist() == [0.25 / 18, 0.0, -0.25]
    assert rest.labels == (2,)
    assert mesh.element_of == (
        [(0, e) for e in range(1, 19)] + [(0, 0)] + [(1, e) for e in range(17)]
    )
    assert mesh.reversed_elements == {18}
    (site,) = mesh.sites
    assert (site.piece, site.end, site.sign) == (1, "start", 1.0)


def test_a_port_at_the_end_of_a_reversed_run_has_the_card_s_sign():
    """End 2 to end 2, a source inside each card. Card 2 runs against the
    chain; its half past the port is a piece of its own, its half before is
    in the chain, and the port is named by the half it starts, sign +1."""
    text = _deck(
        "GW 1 9 0 0 -0.25 0 0 0 0.01\nGW 2 9 0 0 0.25 0 0 0 0.01\n",
        "EX 0 1 4 0 1.0 0\nEX 0 2 4 0 1.0 0\n",
    )
    mesh = _mesh(text)
    assert _chains(text) == [((1, 2), [5, 5])]
    assert mesh.element_of[13:] == [(1, 9), (1, 8), (1, 7), (1, 6), (1, 5)]
    assert mesh.reversed_elements == set(range(13, 18))
    one, two = mesh.sites
    assert (one.piece, one.end, one.sign) == (1, "start", 1.0)
    # the chain's END, where the card starts: +1, not the piece end's -1
    assert (two.piece, two.end, two.sign) == (1, "end", 1.0)


def test_a_grounded_port_on_a_reversed_card_has_the_card_s_sign():
    """A contact gap's current runs along the piece, so a base feed named
    through a card the chain runs against has sign -1."""
    wires = "GW 1 9 0 0 0.12 0 0 0.24 0.002\nGW 2 9 0 0 0.12 0 0 0 0.002\n"
    text = _deck(wires, "EX 0 2 9 0 1.0 0\n", "GE 1\nGN 1\nFR 0 1 0 0 300.0 0\n")
    assert _chains(text) == [((2, 1), [9, 9])]
    (site,) = _mesh(text).sites
    assert (site.contact, site.end, site.sign) == (True, "start", -1.0)


_UP = "GW 1 9 0 0 0 0 0 0.25 0.01\n"
_DOWN = "GW 2 9 0 0 0 0 0 -0.25 0.01\n"
_IN = "GW 1 9 0 0 0.25 0 0 0 0.01\nGW 2 9 0 0 -0.25 0 0 0 0.01\n"
_EX = "EX 0 1 1 0 1.0 0\n"
_KEPT = {
    "port on card 1's end 1": (_UP + _DOWN, "EX 0 1 -1 0 1.0 0\n", TAIL),
    "port on card 2's end 1": (_UP + _DOWN, "EX 0 2 -1 0 1.0 0\n", TAIL),
    "port on card 1's end 2": (_IN, "EX 0 1 9 0 1.0 0\n", TAIL),
    "port on card 2's end 2": (_IN, "EX 0 2 9 0 1.0 0\n", TAIL),
    "load on the joint": (_UP + _DOWN, _EX + "LD 4 2 1 1 50 0\n", TAIL),
    "TL end on the joint": (
        _IN + "GW 3 3 1 0 0 1 0 0.1 0.01\n",
        "EX 0 3 2 0 1.0 0\nTL 1 9 3 2 50 0.5 0 0 0 0\n",
        TAIL,
    ),
    "bent": (_UP + "GW 2 9 0 0 0 0 0.05 -0.25 0.01\n", _EX, TAIL),
    "doubling back": (_UP + "GW 2 7 0 0 0 0 0 0.25 0.01\n", _EX, TAIL),
    "radius step": (_UP + "GW 2 9 0 0 0 0 0 -0.25 0.008\n", _EX, TAIL),
    "three ends": (_UP + _DOWN + "GW 3 5 0 0 0 0.1 0 0 0.01\n", _EX, TAIL),
    "conductivity on one card": (_UP + _DOWN, _EX + "LD 5 1 0 0 5.8e7\n", TAIL),
    "a repeated tag": (_UP + _DOWN.replace("GW 2", "GW 1"), _EX, TAIL),
    "the joint in a finite ground": (
        "GW 1 9 0 0 0 0 0 1 0.01\nGW 2 9 0 0 0 0 0 -1 0.01\n",
        _EX,
        "GE -1\nGN 2 0 0 0 13 0.005\nFR 0 1 0 0 30.0 0\n",
    ),
    "a card ending on a crossing node": (
        "GW 1 4 0 0 -0.1 0 0 -0.5 0.01\nGW 2 2 0 0 -0.1 0 0 0 0.01\n"
        "GW 3 9 0 0 0 0 0 1 0.01\n",
        "EX 0 3 1 0 1.0 0\n",
        "GE -1\nGN 2 0 0 0 13 0.005\nFR 0 1 0 0 30.0 0\n",
    ),
}


@pytest.mark.parametrize("case", sorted(_KEPT))
def test_these_opposite_joints_stay_junctions(case):
    """Each breaks one part of the condition; the same wires without it
    chain."""
    assert _chains(_deck(*_KEPT[case])) == []
    assert _chains(_deck(_UP + _DOWN, _EX)) == [((2, 1), [9, 1])]
    assert _chains(_deck(_IN, _EX)) == [((1, 2), [8, 9])]


def test_the_delta_gap_bases_keep_opposite_joints():
    assert _chains(_dipole((-1, 1)), RazorSolver) == []


_CXX_DECKS = {
    **{
        f"{case} {senses}{order or ''}": _spelled(case, cuts, senses, order)[1]
        for case in _CASES
        for cuts, senses, order in _MIXED[1::2]
    },
    "end 1 to end 1": _dipole((-1, 1)),
    "end 2 to end 2": _dipole((1, -1)),
    **{case: _deck(*_KEPT[case]) for case in sorted(_KEPT)},
}


@pytest.mark.parametrize("case", sorted(_CXX_DECKS))
def test_the_cxx_seam_chains_as_python_does(case, monkeypatch):
    """momwire#2507's comparison on these decks; the mesh record holds
    `reversed_elements` and each site's sign."""
    monkeypatch.setitem(_cxx_seam.__globals__["_CXX_DECKS"], case, _CXX_DECKS[case])
    _cxx_seam(case)


@pytest.mark.skipif(
    not (
        os.environ.get("MOMWIRE_RAZOR2P_STANDALONE_EXE")
        and os.environ.get("MOMWIRE_STANDALONE_BASIS") == "bs2"
    ),
    reason="no nec5-bs2 standalone executable named",
)
@pytest.mark.parametrize("case", sorted(_CXX_DECKS))
def test_the_executable_prints_python_s_bytes(case, tmp_path, monkeypatch):
    monkeypatch.setitem(_exe_bytes.__globals__["_CXX_DECKS"], case, _CXX_DECKS[case])
    _exe_bytes(case, tmp_path)
