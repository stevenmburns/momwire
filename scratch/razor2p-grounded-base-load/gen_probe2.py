"""Second probe family for momwire#2440 (invented decks, GN 1 / GE 1):
other grounded-wire shapes.  Usage: gen_probe2.py <out dir>"""

from __future__ import annotations

import pathlib
import sys

F = "299.7925"


def deck(gw, ld, ex):
    return (
        "CM momwire#2440 grounded-base load probe, shapes (invented)\nCE\n"
        + "\n".join(
            gw + ["GE 1"] + ld + ["GN 1", f"FR 0,1,0,0,{F}"] + ex + ["XQ", "EN"]
        )
        + "\n"
    )


def main() -> None:
    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    ld3 = "LD 3,{t},0,0,1.e5,0.,0."
    ld34 = "LD 3,{t},0,0,1.e4,0.,0."
    ld5 = "LD 5,{t},0,0,1000.,0."
    for n in (11, 21, 41):
        # slant: grounded wire tilted 30 degrees off vertical
        gw = [f"GW 1,{n},0.,0.,0.,.125,0.,.21650635094610965,.0005"]
        for nm, ld in (("u", []), ("W3", [ld3.format(t=1)]), ("W5", [ld5.format(t=1)])):
            out.joinpath(f"slant_n{n}_{nm}.nec").write_text(
                deck(gw, ld, [f"EX 4,1,{n // 3},0,1.,0."])
            )
        # top-down: the wire runs from the top to the ground (end 2 grounded)
        gw = [f"GW 1,{n},0.,0.,.25,0.,0.,0.,.0005"]
        for nm, ld in (
            ("u", []),
            ("W3", [ld3.format(t=1)]),
            ("W34", [ld34.format(t=1)]),
        ):
            out.joinpath(f"down_n{n}_{nm}.nec").write_text(
                deck(gw, ld, [f"EX 4,1,{n - 2},0,1.,0."])
            )
            out.joinpath(f"downB_n{n}_{nm}.nec").write_text(
                deck(gw, ld, ["EX 4,1,0,0,1.,0."] if False else [f"EX 4,1,{n},0,1.,0."])
            )
        # inverted L: grounded vertical (loaded) + horizontal top wire (loaded)
        m = max(2, n // 2)
        gw = [
            f"GW 1,{n},0.,0.,0.,0.,0.,.2,.0005",
            f"GW 2,{m},0.,0.,.2,.15,0.,.2,.0005",
        ]
        for nm, ld in (
            ("u", []),
            ("V3", [ld3.format(t=1)]),
            ("VH3", [ld3.format(t=1), ld34.format(t=2)]),
            ("H3", [ld34.format(t=2)]),
        ):
            out.joinpath(f"invl_n{n}_{nm}.nec").write_text(
                deck(gw, ld, ["EX 4,1,-1,0,1.,0."])
            )
            out.joinpath(f"invlM_n{n}_{nm}.nec").write_text(
                deck(gw, ld, [f"EX 4,1,{n // 2},0,1.,0."])
            )
        # two grounded verticals 0.1 m apart, both loaded, the first fed
        gw = [
            f"GW 1,{n},0.,0.,0.,0.,0.,.25,.0005",
            f"GW 2,{n},.1,0.,0.,.1,0.,.25,.0005",
        ]
        for nm, ld in (
            ("u", []),
            ("both3", [ld3.format(t=1), ld3.format(t=2)]),
            ("par3", [ld3.format(t=2)]),
            ("lumpg", ["LD 4,2,-1,0,50.,-300."]),
        ):
            out.joinpath(f"pair_n{n}_{nm}.nec").write_text(
                deck(gw, ld, ["EX 4,1,-1,0,1.,0."])
            )
        # base wire loaded AND a lumped load at the ground node
        h = 0.25 / n
        gw = [
            f"GW 1,1,0.,0.,0.,0.,0.,{h!r},.0005",
            f"GW 2,{n - 1},0.,0.,{h!r},0.,0.,.25,.0005",
        ]
        out.joinpath(f"mix_n{n}_B3Lg.nec").write_text(
            deck(
                gw,
                [ld3.format(t=1), "LD 4,1,-1,0,300.,200."],
                [f"EX 4,2,{n // 2},0,1.,0."],
            )
        )
        out.joinpath(f"mix_n{n}_u.nec").write_text(
            deck(gw, [], [f"EX 4,2,{n // 2},0,1.,0."])
        )
        # conductivity sweep on the whole vertical, base-fed
        gw = [f"GW 1,{n},0.,0.,0.,0.,0.,.25,.0005"]
        for s in ("10.", "1.e5", "1.e7"):
            out.joinpath(f"sig_n{n}_{s.replace('.', 'p')}.nec").write_text(
                deck(gw, [f"LD 5,1,0,0,{s},0."], ["EX 4,1,-1,0,1.,0."])
            )
        out.joinpath(f"sig_n{n}_u.nec").write_text(deck(gw, [], ["EX 4,1,-1,0,1.,0."]))


if __name__ == "__main__":
    main()
