"""momwire#2222: every kind of input the old refusal caught, at z_end = 0
against the same deck 0.1 mm deeper (CLAUDE.md, "A narrowed refusal").

Each row: the deck's variation, the door and basis, Z at 0 and at -0.1 mm (or
the refusal's first words). A served row should agree to ~1e-4; a row that
is not meant to be served should refuse by name at BOTH depths or name the
geometry at 0.
"""

import re
import warnings

from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec2c._portal import run_deck
from momwire.dropin.nec5 import _nec4, _serve

RISER = "GW 2 3 5. 0. -0.3 5. 0. {z} 0.001"
BASE = [
    "CE kinds",
    "GW 1 21 -5. 0. -0.3 5. 0. -0.3 0.001",
    RISER,
    "GE -1",
    "{gn}",
    "FR 0 1 0 0 7.1 0.",
    "{extra}",
    "{ex}",
    "XQ 0",
    "EN",
]
SOIL = "GN 2 0 0 0 13.0 0.005"

VARIANTS = {
    # (dialect, gn, ex, extra)
    "feed mid radial": ("nec5", SOIL, "EX 0 1 11 0 1. 0.", ""),
    "feed riser node 2": ("nec5", SOIL, "EX 0 2 2 0 1. 0.", ""),
    "feed AT the free end": ("nec5", SOIL, "EX 0 2 3 0 1. 0.", ""),
    "load on riser": ("nec5", SOIL, "EX 0 1 11 0 1. 0.", "LD 0 2 2 2 10. 0. 0."),
    "PEC ground": ("nec5", "GN 1", "EX 0 1 11 0 1. 0.", ""),
    "refl-coef ground": ("nec5", "GN 0 0 0 0 13.0 0.005", "EX 0 1 11 0 1. 0."),
    "nec2 feed riser seg 3": ("nec2", SOIL, "EX 0 2 3 0 1. 0.", ""),
    "nec2 feed mid radial": ("nec2", SOIL, "EX 0 1 11 0 1. 0.", ""),
    "nec2 PEC ground": ("nec2", "GN 1", "EX 0 1 11 0 1. 0.", ""),
}


def text(variant, z):
    _dialect, gn, ex, *extra = VARIANTS[variant]
    lines = [
        ln.format(z=z, gn=gn, ex=ex, extra=extra[0] if extra else "") for ln in BASE
    ]
    return "\n".join(ln for ln in lines if ln) + "\n"


def _err(out):
    bad = [ln for ln in out.splitlines() if "ERROR" in ln]
    return bad[0].strip()[:150] if bad else None


_NUM = re.compile(r"[-+]?\d\.\d+E[-+]\d+")


def _z(out):
    lines = out.splitlines()
    for i, ln in enumerate(lines):
        if "ANTENNA INPUT PARAMETERS" in ln:
            for row in lines[i + 1 : i + 8]:
                nums = _NUM.findall(row)
                if len(nums) >= 9 and row.split()[0].isdigit():
                    return complex(float(nums[4]), float(nums[5]))
    return None


def answer(door, basis, deck):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if door == "nec5":
            try:
                run = _serve.serve(parse_nec5(deck), basis=basis)
            except Exception as exc:  # noqa: BLE001 - a refusal is a row
                return f"{type(exc).__name__}: {str(exc)[:140]}"
            return run.sources[0].impedance
        if door == "nec42":
            out = _nec4.render(deck, basis=basis)
        else:
            out, _ = run_deck(deck)
        return _err(out) or _z(out)


def fmt(v):
    return f"{v.real:10.4f} {v.imag:+10.4f}" if isinstance(v, complex) else v


def main():
    for variant, (dialect, *_rest) in VARIANTS.items():
        doors = (
            [("nec5", "bs2"), ("nec5", "razor2p"), ("nec5", "sg")]
            if dialect == "nec5"
            else [("nec42", "bs2"), ("nec42", "sinusoidal"), ("nec2c", "bs2")]
        )
        for door, basis in doors:
            at0 = answer(door, basis, text(variant, "0."))
            deep = answer(door, basis, text(variant, "-0.0001"))
            agree = ""
            if isinstance(at0, complex) and isinstance(deep, complex):
                agree = f"  rel {abs(at0 - deep) / abs(deep):.1e}"
            print(f"{variant:22s} {door:5s} {basis:10s} 0: {fmt(at0)}")
            print(f"{'':22s} {'':5s} {'':10s} -0.1mm: {fmt(deep)}{agree}")


if __name__ == "__main__":
    main()
