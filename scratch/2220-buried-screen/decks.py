"""Invented decks for momwire#2220: d2's geometry with one thing varied.

d2 = tests/fixtures/near_buried_1653/d2_elev_screen.nec42.nec (a 10 m
vertical from z = zbot, open bottom end, 8 detached 5 m radials at z = depth,
Sommerfeld soil 13 / 5 mS/m, 7 MHz, a = 1 mm). NE/NH cards dropped: they do
not change the solve, and Z is the quantity under study.

    python decks.py OUTDIR      writes OUTDIR/<name>/model.nec for every case
"""

import math
import sys
from pathlib import Path


def deck(
    nvert=15,
    feed=1,
    nrad=10,
    ground="soil",  # soil | free
    screen=True,
    zbot=1.0,
    depth=-0.15,
    eps=13.0,
    sig=0.005,
    height=10.0,
    rlen=5.0,
    title="d2 variant",
):
    lines = [f"CM {title}", "CE"]
    lines.append(f"GW 1 {nvert} 0.0 0.0 {zbot} 0.0 0.0 {zbot + height} 0.001")
    if screen:
        for i in range(8):
            phi = i * math.pi / 4
            x, y = rlen * math.cos(phi), rlen * math.sin(phi)
            lines.append(
                f"GW {i + 2} {nrad} 0.0 0.0 {depth} {x:.9f} {y:.9f} {depth} 0.001"
            )
    if ground == "soil":
        lines.append("GE -1")
        lines.append(f"GN 2 0 0 0 {eps} {sig} NOFILE")
    else:
        lines.append("GE 0")
    lines.append(f"EX 0 1 {feed} 0 1.0 0.0")
    lines.append("FR 0 1 0 0 7.0 0")
    lines.append("XQ")
    lines.append("EN")
    return "\n".join(lines) + "\n"


def deck5(nvert=30, node=1, nrad=10, ground="soil", screen=True, title="d2 nec5"):
    """NEC-5 dialect: EX 0 1 n names NODE n (the far end of segment n), so
    nvert = 30 j with node j puts a knot gap 0.333 m from the open end."""
    lines = [f"CM {title}", "CE"]
    lines.append(f"GW 1 {nvert} 0.0 0.0 1.0 0.0 0.0 11.0 0.001")
    if screen:
        for i in range(8):
            phi = i * math.pi / 4
            x, y = 5.0 * math.cos(phi), 5.0 * math.sin(phi)
            lines.append(f"GW {i + 2} {nrad} 0.0 0.0 -0.15 {x:.9f} {y:.9f} -0.15 0.001")
    if ground == "soil":
        lines += ["GE -1 0", "GN 0 0 0 0 13 0.005 1.0 0.0 NOFILE"]
    else:
        lines += ["GE 0 0"]
    lines += [f"EX 0 1 {node} 0 1.0 0.0", "FR 0 1 0 0 7.0 0", "XQ", "EN"]
    return "\n".join(lines) + "\n"


def split5(screen, ground, title):
    """M8: the x1 mesh with the vertical CUT at the 0.333 m feed: one 0.333 m
    segment below it, 14 above, a node gap at the junction (NEC-5 dialect)."""
    lines = [
        f"CM {title}",
        "CE",
        "GW 1 1 0.0 0.0 1.0 0.0 0.0 1.333333333 0.001",
        "GW 10 14 0.0 0.0 1.333333333 0.0 0.0 11.0 0.001",
    ]
    if screen:
        for i in range(8):
            phi = i * math.pi / 4
            lines.append(
                f"GW {i + 2} 10 0.0 0.0 -0.15 {5 * math.cos(phi):.9f} {5 * math.sin(phi):.9f} -0.15 0.001"
            )
    lines += ["GE -1 0", "GN 0 0 0 0 13 0.005 1.0 0.0 NOFILE"] if ground else ["GE 0 0"]
    lines += ["EX 0 1 1 0 1.0 0.0", "FR 0 1 0 0 7.0 0", "XQ", "EN"]
    return "\n".join(lines) + "\n"


def cases5():
    c = {}
    # M6: d2's own NEC-5 dialect feed (node 1 = 0.667 m from the open end), x j
    for j in (1, 3, 5, 9):
        c[f"m6_j{j}"] = deck5(
            nvert=15 * j,
            node=j,
            nrad=10 * j,
            title=f"d2 NEC-5 dialect, knot feed 0.667 m, N={15 * j}",
        )
    # M8: the cut spelled at the x1 mesh
    c["m8_split"] = split5(
        True,
        True,
        "m8_split: vertical cut at the 0.333 m feed (1 + 14 segments), node gap",
    )
    c["m8free_split"] = split5(
        False, False, "m8free_split: the same, vertical alone in free space"
    )
    for j in (1, 2, 3, 5):
        c[f"k5_j{j}"] = deck5(
            nvert=30 * j, node=j, nrad=20 * j, title=f"d2 knot feed 0.333 m, N={30 * j}"
        )
        c[f"k5free_j{j}"] = deck5(
            nvert=30 * j,
            node=j,
            screen=False,
            ground="free",
            title=f"vertical free knot feed, N={30 * j}",
        )
    return c


def cases():
    c = {}
    # M0 / M1: the issue's deck (Z-only copy)
    c["d2_base"] = deck(title="d2 base (Z only)")
    # M2: environment, one at a time
    c["m2_noscreen_soil"] = deck(screen=False, title="d2 no screen, soil")
    c["m2_screen_free"] = deck(ground="free", title="d2 screen kept, free space")
    c["m2_noscreen_free"] = deck(
        screen=False, ground="free", title="vertical alone, free space"
    )
    c["m2_lowsoil"] = deck(eps=2.0, sig=1e-4, title="d2, soil 2 / 0.1 mS/m")
    # M3: feed moved to the vertical's centre segment
    c["m3_feed_centre"] = deck(feed=8, title="d2, feed in segment 8 (centre)")
    c["m3_feed_centre_free"] = deck(
        feed=8, screen=False, ground="free", title="vertical alone, free, centre feed"
    )
    # M7: N = 30 j meshes; run_mw.py moves the feed onto the 0.333 m knot
    for j in (1, 2, 3, 5):
        c[f"m7_j{j}"] = deck(
            nvert=30 * j,
            feed=1,
            nrad=20 * j,
            title=f"m7_j{j} N={30 * j}, feed moved to the 0.333 m knot by run_mw",
        )
        c[f"m7free_j{j}"] = deck(
            nvert=30 * j,
            feed=1,
            screen=False,
            ground="free",
            title=f"m7free_j{j} N={30 * j}, feed moved to the 0.333 m knot by run_mw",
        )
    # M4: fixed physical feed (0.333 m from the open end), mesh x k
    for k in (15, 27):
        c[f"m4free_k{k}"] = deck(
            nvert=15 * k,
            feed=(k + 1) // 2,
            screen=False,
            ground="free",
            title=f"vertical alone free x{k}",
        )
    c["m4_k15"] = deck(nvert=225, feed=8, nrad=150, title="d2 x15")
    for k in (1, 3, 5, 9):
        c[f"m4_k{k}"] = deck(
            nvert=15 * k, feed=(k + 1) // 2, nrad=10 * k, title=f"d2 x{k}"
        )
        c[f"m4free_k{k}"] = deck(
            nvert=15 * k,
            feed=(k + 1) // 2,
            screen=False,
            ground="free",
            title=f"vertical alone free x{k}",
        )
    return c


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for name, text in cases().items():
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "model.nec").write_text(text)
    for name, text in cases5().items():
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "model5.nec").write_text(text)
    print(len(cases()) + len(cases5()), "decks")
