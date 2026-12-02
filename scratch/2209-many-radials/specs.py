"""Every deck the plan's (b) and (c) units read, by name, so that the NEC-5
half (laptop) and the momwire half (Haswell) solve byte-identical text and
join on its sha256."""

from __future__ import annotations

import hashlib

import decks

A_N = 1.0e-2
B_NS = (2, 4, 8)
B_SOILS = ("poor", "A")
B_FAR = {"16th": A_N / 16, "4x": 4 * A_N}
B_REFINE = (1, 2)
SWEEP_FAR = {"16th": A_N / 16, "4th": A_N / 4, "4x": 4 * A_N}
C_NS = (8, 16, 24, 32)
R_NS = (1, 2, 4, 8)
R_SOILS = ("poor", "A")
R_FAR = {"16th": A_N / 16, "4th": A_N / 4}
R_REFINE = (1, 2)
C_REFINE = (1, 2, 4)


def b_deck(n, soil, a_far, refine=1):
    """B1's family: fat graded radials (h/a 2.5 at every node), mast `a_far`.
    The buried pieces sit a hair under a_n so both decks of a pair are
    two-radius (#1140's control trick)."""
    return decks.radial_field(
        n,
        hub_h=1.0,
        r_cross=1.5,
        depth=0.3,
        a_mast=a_far,
        h_mast=5.0,
        h_top=0.0,
        seg_mast=20,
        a_above=A_N,
        a_below=A_N * (1 - 1e-9),
        seg_above=7,
        seg_below=2,
        soil=soil,
        refine=refine,
        grade=True,
        grade_len=0.1,
        grade_n=4,
        label=f"B1 mast {a_far:.6g}",
    )


def r_deck(n, soil, a_rad, refine=1):
    """B2's family (Amendment 3): #1140's step rod, n copies on a 1.5 m ring
    (n = 8: neighbours 1.15 m apart), rod 0 fed. Both decks of a pair keep
    the rises a hair under a_node, so both are two-radius."""
    return decks.rod_field(n, a_rad=a_rad, soil=soil, refine=refine, label="B2")


def c_deck(n, refine=1):
    return decks.radial_field(n, refine=refine, label="C")


def c2_deck(n, refine=1):
    return decks.radial_field(n, refine=refine, bend=True, label="C2")


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def all_decks():
    """{name: text} for every deck (b) and (c) solve."""
    out = {}
    for n in B_NS:
        for soil in B_SOILS:
            for m in B_REFINE:
                out[f"B n={n} soil={soil} far=control m={m}"] = b_deck(n, soil, A_N, m)
                for key, a in B_FAR.items():
                    out[f"B n={n} soil={soil} far={key} m={m}"] = b_deck(n, soil, a, m)
    for key, a in SWEEP_FAR.items():
        out.setdefault(f"B n=4 soil=poor far={key} m=1", b_deck(4, "poor", a, 1))
    for n in R_NS:
        for soil in R_SOILS:
            for m in R_REFINE:
                out[f"R n={n} soil={soil} far=control m={m}"] = r_deck(n, soil, A_N, m)
                for key, a in R_FAR.items():
                    out[f"R n={n} soil={soil} far={key} m={m}"] = r_deck(n, soil, a, m)
    for n in C_NS:
        for m in C_REFINE:
            out[f"C n={n} m={m}"] = c_deck(n, m)
            out[f"C2 n={n} m={m}"] = c2_deck(n, m)
    return out
