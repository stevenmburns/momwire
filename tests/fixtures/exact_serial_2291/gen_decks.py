"""The invented decks of momwire#2291, free space: Yagi elements of tubing
stepping 1.25, 1.0, 0.875 and 0.75 in toward the tips, about 1 in segments,
so every section is shorter than 3a and each element is one coaxial line with
radius steps (the bs2 exact kernel's cross job). Each tip's length is not a
whole number of inches, so its pairs' keys fall off the 1 in lattice.

    python tests/fixtures/exact_serial_2291/gen_decks.py

writes the decks beside this file. Coordinates are written in full
precision: the inner sections then share one lattice to the last bit, as a
deck written in inches and scaled would.
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent
INCH = 0.0254
DIAS = (1.25, 1.0, 0.875, 0.75)  # centre section first, then outward


def deck(name, inner, tips, xs, nfreq, f0, df, comment, driven=1):
    """`inner`: the lengths (in) of the centre section and of each side's
    1.0 and 0.875 in sections; `tips`: each element's tip length (in);
    `xs`: the elements' positions (in); the centre feed on element
    `driven`."""
    lines = [f"CM {comment}", "CE"]
    tag = 0
    feed = None
    for e, (x, tip) in enumerate(zip(xs, tips, strict=True)):
        lens = [*inner, tip]
        half = lens[0] / 2
        secs = [(-half, half, DIAS[0])]
        right, left = half, -half
        for length, dia in zip(lens[1:], DIAS[1:], strict=True):
            secs += [(right, right + length, dia), (left - length, left, dia)]
            right += length
            left -= length
        for y0, y1, dia in sorted(secs):
            tag += 1
            ns = max(1, round(y1 - y0))
            if dia == DIAS[0] and e == driven:
                ns += 1 - ns % 2  # odd: a segment at the centre
                feed = (tag, ns // 2 + 1)
            vals = [x * INCH, y0 * INCH, 0.0, x * INCH, y1 * INCH, 0.0, dia / 2 * INCH]
            lines.append(f"GW {tag} {ns} " + " ".join(repr(v) for v in vals))
    lines += [
        "GE 0",
        f"EX 0 {feed[0]} {feed[1]} 0 1 0",
        f"FR 0 {nfreq} 0 0 {f0} {df}",
        "XQ",
        "EN",
    ]
    (HERE / name).write_text("\n".join(lines) + "\n")


# the timing deck: about 400 segments a line, 15 frequencies
deck(
    "stepped_yagi.nec",
    inner=(73.0, 54.0, 45.0),
    tips=(70.3, 63.7, 58.9, 55.15),
    xs=(0.0, 90.0, 195.0, 315.0),
    nfreq=15,
    f0=14.0,
    df=0.025,
    comment="momwire#2291 invented: 4-element Yagi, stepped tubes 1.25/1.0/0.875/0.75 in, ~1 in segments",
)
# the tests' deck: the same shape at 1/8 scale, 3 frequencies
deck(
    "stepped_yagi_small.nec",
    inner=(9.0, 6.0, 5.0),
    tips=(4.3, 3.7, 3.15, 2.85),
    xs=(0.0, 12.0, 26.0, 42.0),
    nfreq=3,
    f0=140.0,
    df=5.0,
    comment="momwire#2291 invented: small stepped-tube 4-element Yagi for the byte-identity tests",
)
# one element of long sections (65 to 81 segments): its section pairs reach
# BaseRows' Toeplitz floor (64 x 64 pairs), so the C++ base's off-edge runs
# take Toeplitz blocks; one frequency
deck(
    "stepped_element.nec",
    inner=(81.0, 70.0, 66.0),
    tips=(65.3,),
    xs=(0.0,),
    nfreq=1,
    f0=14.1,
    df=0.0,
    comment="momwire#2291 invented: one stepped-tube element, long sections, for the base's Toeplitz tasks",
    driven=0,
)
