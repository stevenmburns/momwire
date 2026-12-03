"""momwire#2222 gates: continuity through z_end = 0 and the black-box table.

Run from this directory with the branch's venv:
    python gates.py continuity      # decks A, B, C x 5 z_end x bs2, razor2p
    python gates.py doors           # every door at z_end = 0 and -0.1 mm

`nec5_table.txt` holds the licensed NEC-5's R, X per deck and z_end (Linux
nec5cl, a fresh temp directory and a short deck name per run).
"""

import sys
import re
import warnings
from pathlib import Path

from decks import DECKS, ZS, deck

from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec2c._portal import run_deck
from momwire.dropin.nec5 import _nec4, _serve

HERE = Path(__file__).resolve().parent
TAG = {-1e-3: "m1mm", -1e-4: "m01mm", 0.0: "zero", 1e-4: "p01mm", 1e-3: "p1mm"}


def nec5_table():
    out = {}
    for line in (HERE / "nec5_table.txt").read_text().splitlines():
        name, r, x = line.split()
        out[name] = complex(float(r), float(x))
    return out


def serve(text, basis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _serve.serve(parse_nec5(text), basis=basis).sources[0].impedance


def serve_or_refusal(text, basis):
    try:
        return serve(text, basis)
    except _serve.ServeRefusal as exc:
        return f"refused: {str(exc)[:90]}"


def continuity():
    ref = nec5_table()
    for name in DECKS:
        for basis in ("bs2", "razor2p"):
            z = {zz: serve_or_refusal(deck(name, zz), basis) for zz in ZS}
            if any(isinstance(v, str) for v in z.values()):
                print(f"deck {name} {basis}")
                for zz in ZS:
                    print(f"  z_end {zz * 1e3:+5.1f} mm  {z[zz]}")
                continue
            z0 = z[0.0]
            n5 = ref[f"{name}_zero"]
            below = [z[-1e-4], z[-1e-3]]
            spread = [z[x] for x in ZS if x != 0.0]
            lo_r, hi_r = min(v.real for v in spread), max(v.real for v in spread)
            lo_x, hi_x = min(v.imag for v in spread), max(v.imag for v in spread)
            inside = lo_r <= z0.real <= hi_r and lo_x <= z0.imag <= hi_x
            print(f"deck {name} {basis}")
            for zz in ZS:
                v = z[zz]
                n = ref[f"{name}_{TAG[zz]}"]
                print(
                    f"  z_end {zz * 1e3:+5.1f} mm  ours {v.real:10.4f} {v.imag:+10.4f}"
                    f"   NEC-5 {n.real:9.3f} {n.imag:+9.3f}"
                    f"   |d|/|Z| {abs(v - n) / abs(n):.2e}"
                )
            print(
                f"  |Z(0)-Z(-0.1mm)|/|Z| {abs(z0 - below[0]) / abs(z0):.2e}"
                f"  |Z(0)-Z(-1mm)|/|Z| {abs(z0 - below[1]) / abs(z0):.2e}"
                f"  inside +-spread: {inside}"
                f"  vs NEC-5 at 0: {abs(z0 - n5) / abs(n5):.2e}"
                f"  (at -1mm: {abs(z[-1e-3] - ref[f'{name}_m1mm']) / abs(ref[f'{name}_m1mm']):.2e})"
            )


def _first_error(out):
    err = [ln for ln in out.splitlines() if "ERROR" in ln]
    return err[0][:160] if err else None


_NUM = re.compile(r"[-+]?\d\.\d+E[-+]\d+")


def _printed_z(out):
    lines = out.splitlines()
    for i, ln in enumerate(lines):
        if "ANTENNA INPUT PARAMETERS" in ln:
            for row in lines[i + 1 : i + 8]:
                nums = _NUM.findall(row)
                if len(nums) >= 9 and row.split()[0].isdigit():
                    return complex(float(nums[4]), float(nums[5]))
    return None


def doors():
    for name in DECKS:
        for zz in (-1e-4, 0.0):
            text = deck(name, zz)
            print(f"deck {name} z_end {zz * 1e3:+.1f} mm")
            for basis in ("bs2", "razor2p", "sg", "bs1"):
                try:
                    v = serve(text, basis)
                    print(f"  nec5 {basis:10s} {v.real:10.4f} {v.imag:+10.4f}")
                except Exception as exc:  # noqa: BLE001 - a refusal is a row
                    print(f"  nec5 {basis:10s} {type(exc).__name__}: {str(exc)[:120]}")
            for basis in ("bs2", "sinusoidal", "sg"):
                out = _nec4.render(text, basis=basis)
                err = _first_error(out)
                print(f"  nec42 {basis:9s} {err or _printed_z(out)}")
            out, _err = run_deck(text)
            err = _first_error(out)
            print(f"  nec2c bs2       {err or _printed_z(out)}")


if __name__ == "__main__":
    {"continuity": continuity, "doors": doors}[sys.argv[1]]()
