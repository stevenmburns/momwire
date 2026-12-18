"""Invented decks for the other loading paths (junction, grounded end,
buried, crossing). Writes decks_paths/<name>.nec. Load card LD 3 (R' ohm/m)
on the named wires; R' = 0 means no load card (the unloaded control)."""

from __future__ import annotations

import pathlib

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "decks_paths"


def _card(gw, ld, gn, fr, ex, ge="GE 0,-1"):
    return (
        "CM razor2p load weighting: loading paths\nCE\n"
        + "\n".join(gw + [ge] + ld + [gn, fr, ex, "XQ", "EN"])
        + "\n"
    )


def ld3(tags, rp):
    return [f"LD 3,{t},0,0,{rp!r},0.,0." for t in tags] if rp else []


FS = "FR 0,1,0,0,299.7925"


def j2(n, rp):
    # two-wire junction: an L (dipole arm + an arm bent up 45 deg), both
    # loaded, fed one segment from the junction so the junction tent carries
    # the drive current
    gw = [
        f"GW 1,{n},0.,-.25,0.,0.,0.,0.,.0005",
        f"GW 2,{n},0.,0.,0.,0.,.1768,.1768,.0005",
    ]
    return _card(gw, ld3((1, 2), rp), "GN -1", FS, f"EX 4,1,{n - 1},0,1.,0.")


def j3(n, rp):
    # three-wire junction: a T (dipole + a stub up from the centre), all
    # loaded, fed one segment from the junction on wire 1
    gw = [
        f"GW 1,{n},0.,-.25,0.,0.,0.,0.,.0005",
        f"GW 2,{n},0.,0.,0.,0.,.25,0.,.0005",
        f"GW 3,{n},0.,0.,0.,0.,0.,.2,.0005",
    ]
    return _card(gw, ld3((1, 2, 3), rp), "GN -1", FS, f"EX 4,1,{n - 1},0,1.,0.")


def gnd(n, rp):
    # grounded end: a 0.25 m vertical on perfect ground, loaded, fed at
    # segment 2 so the grounded tent beside it carries the drive current
    gw = [f"GW 1,{n},0.,0.,0.,0.,0.,.25,.0005"]
    return _card(gw, ld3((1,), rp), "GN 1", FS, "EX 4,1,2,0,1.,0.", ge="GE 1")


SOIL = "GN 2,0,0,0,13.,.005"
F14 = "FR 0,1,0,0,14."


def rod(n, rp):
    # a 5 m vertical (n segments) on a 1 m rod into soil (n//5 segments),
    # meeting at the interface; the ROD is loaded (buried member)
    m = max(n // 5, 2)
    gw = [
        f"GW 1,{n},0.,0.,0.,0.,0.,5.,.003",
        f"GW 2,{m},0.,0.,0.,0.,0.,-1.,.003",
    ]
    return _card(gw, ld3((2,), rp), SOIL, F14, "EX 4,1,2,0,1.,0.", ge="GE -1")


def rad(n, rp):
    # 5 m vertical on the interface node, a short stub down to -0.15 m, four
    # 4 m radials at -0.15 m; the RADIALS are loaded (all-below wires)
    m = max(n * 4 // 5, 2)
    gw = [f"GW 1,{n},0.,0.,0.,0.,0.,5.,.003", "GW 2,1,0.,0.,0.,0.,0.,-.15,.003"]
    for i, (x, y) in enumerate(((4, 0), (0, 4), (-4, 0), (0, -4))):
        gw.append(f"GW {3 + i},{m},0.,0.,-.15,{x}.,{y}.,-.15,.0015")
    return _card(gw, ld3((3, 4, 5, 6), rp), SOIL, F14, "EX 4,1,2,0,1.,0.", ge="GE -1")


def crs(n, rp):
    # the crossing tent loaded: rod and vertical both loaded, so the tent
    # spanning the interface knot has a loaded wing on each side
    m = max(n // 5, 2)
    gw = [
        f"GW 1,{n},0.,0.,0.,0.,0.,5.,.003",
        f"GW 2,{m},0.,0.,0.,0.,0.,-1.,.003",
    ]
    return _card(gw, ld3((1, 2), rp), SOIL, F14, "EX 4,1,2,0,1.,0.", ge="GE -1")


FAMILIES = {
    "j2": (j2, (11, 21, 41), (0, 1e4, 1e5)),
    "j3": (j3, (11, 21, 41), (0, 1e4, 1e5)),
    "gnd": (gnd, (11, 21, 41), (0, 1e4, 1e5)),
    "rod": (rod, (20, 40, 80), (0, 3e3, 3e4)),
    "rad": (rad, (20, 40, 80), (0, 1e3, 1e4)),
    "crs": (crs, (20, 40, 80), (0, 1e3, 1e4)),
}


def main():
    OUT.mkdir(exist_ok=True)
    k = 0
    for fam, (fn, ns, rps) in FAMILIES.items():
        for n in ns:
            for rp in rps:
                (OUT / f"{fam}_{n}_{rp:g}.nec").write_text(fn(n, rp))
                k += 1
    # the junction decks again at 81 and 161 segments (decks_j81/)
    j81 = HERE / "decks_j81"
    j81.mkdir(exist_ok=True)
    for fam in ("j2", "j3"):
        for n in (81, 161):
            for rp in (0, 1e4, 1e5):
                (j81 / f"{fam}_{n}_{rp:g}.nec").write_text(FAMILIES[fam][0](n, rp))
                k += 1
    print(k, "decks")


if __name__ == "__main__":
    main()
