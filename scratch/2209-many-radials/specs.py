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


G_NS = (4, 8, 16)
G_SLOPES = (1.0, 2.0, 3.0, 5.0)
G_REFINE = (1, 2, 4)


def g_deck(n, slope_deg, refine=1):
    """G1's family (the coordinator's audit shape, invented): a 10 m 1 mm
    vertical on a hub 0.2 m up, `n` 1 mm radials reaching the soil at 3 m and
    running straight on to 0.1 m deep at a buried slope of `slope_deg`; soil
    13 / 0.005, 7.1 MHz. One radius: only the grazing floor is in question."""
    import math

    return decks.radial_field(
        n,
        r_cross=3.0,
        r_tip=3.0 + 0.1 / math.tan(math.radians(slope_deg)),
        a_mast=0.001,
        a_top=0.001,
        h_mast=10.0,
        h_top=0.0,
        seg_mast=40,
        seg_above=12,
        seg_below=8,
        soil="A",
        freq=7.1,
        refine=refine,
        label=f"G1 slope {slope_deg:g} deg",
    )


H_NS = (4, 8, 16, 32)
H_SLOPES = (1.0, 1.5, 1.8, 3.0, 5.0)
H_REFINE = (1, 2, 4)


def h_deck(n, slope_deg, refine=1):
    """B's family (Amendment 5, invented): `g_deck` with the ABOVE-ground leg
    at the same slope as the buried one — the hub at 3 tan(slope) m, so both
    legs leave the crossing node at `slope_deg`."""
    import math

    t = math.tan(math.radians(slope_deg))
    return decks.radial_field(
        n,
        hub_h=3.0 * t,
        r_cross=3.0,
        r_tip=3.0 + 0.1 / t,
        a_mast=0.001,
        a_top=0.001,
        h_mast=10.0,
        h_top=0.0,
        seg_mast=40,
        seg_above=12,
        seg_below=8,
        soil="A",
        freq=7.1,
        refine=refine,
        label=f"H slope {slope_deg:g} deg both legs",
    )


L_NS = (8, 16, 32)
L_SEGB = (10, 20, 33)
L_SLOPES = (1.8, 5.0)


def l_deck(n, slope_deg, seg_below, refine=1):
    """Amendment 6's look-alike (invented): a 0.28 m feed wire (5.5 mm) on a
    hub, a 9.8 m radiator (24 mm) on it, `n` 0.83 mm radials crossing the
    surface at 4.77 m with BOTH legs at `slope_deg` (hub at 4.77 tan(slope)),
    buried on to 0.15 m deep, 11 segments on the above leg and `seg_below`
    on the buried one; soil 13 / 0.005, 7 MHz, source on the feed wire's
    middle knot."""
    import math

    r = 4.77
    t = math.tan(math.radians(slope_deg))
    return decks.radial_field(
        n,
        hub_h=r * t,
        r_cross=r,
        r_tip=r + 0.15 / t,
        depth=0.15,
        a_mast=0.0055,
        h_mast=0.28,
        seg_mast=2,
        a_top=0.024,
        h_top=9.8,
        seg_top=40,
        a_above=0.00083,
        a_below=0.00083,
        seg_above=11,
        seg_below=seg_below,
        soil="A",
        freq=7.0,
        refine=refine,
        label=f"L slope {slope_deg:g} segb {seg_below}",
    )


def lc_deck(n, slope_deg, seg_below, refine=1, ground=True):
    """`l_deck` with a 51 pF series capacitor on the feed wire's first
    segment (LD 0), the source on that segment's top knot; `ground=False`
    drops the GN card (free space, same wires above and below z = 0)."""
    text = l_deck(n, slope_deg, seg_below, refine)
    lines = text.splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith("EX"))
    lines.insert(i, f"LD 0,1,{refine},{refine},0,0,5.1e-11")
    if not ground:
        lines = [ln for ln in lines if not ln.startswith("GN")]
    return "\n".join(lines) + "\n"


def l_names():
    out = {}
    for n in L_NS:
        for sb in L_SEGB:
            for sl in L_SLOPES:
                out[f"L n={n} slope={sl:g} segb={sb} m=1"] = (n, sl, sb, 1)
    for sb in (10, 33):
        for sl in L_SLOPES:
            out[f"L n=32 slope={sl:g} segb={sb} m=2"] = (32, sl, sb, 2)
    return out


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
    for name, a in l_names().items():
        out[name] = l_deck(*a)
    for sb in (10, 33):
        out[f"LC n=32 slope=1.8 segb={sb} m=1"] = lc_deck(32, 1.8, sb)
        out[f"LCfree n=32 slope=1.8 segb={sb} m=1"] = lc_deck(32, 1.8, sb, ground=False)
    for n in H_NS:
        for sl in H_SLOPES:
            for m in H_REFINE:
                out[f"H n={n} slope={sl:g} m={m}"] = h_deck(n, sl, m)
    for n in G_NS:
        for sl in G_SLOPES:
            for m in G_REFINE:
                out[f"G n={n} slope={sl:g} m={m}"] = g_deck(n, sl, m)
    for n in C_NS:
        for m in C_REFINE:
            out[f"C n={n} m={m}"] = c_deck(n, m)
            out[f"C2 n={n} m={m}"] = c2_deck(n, m)
    return out
