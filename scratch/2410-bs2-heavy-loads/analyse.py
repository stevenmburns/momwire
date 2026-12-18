"""momwire#2410: merge the momwire and nec2c answers and print the README's
tables (markdown on stdout).  Run after probe1, probe2 and run_nec2c.py."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def z(p: list[float]) -> complex:
    return complex(p[0], p[1])


def fmt(c: complex) -> str:
    return f"{c.real:.1f}{c.imag:+.1f}j"


def rel(a: complex, b: complex) -> float:
    return abs(a - b) / abs(b)


def ladder(nec: dict[str, list[float]]) -> None:
    rows = json.loads((HERE / "ladder_ours.json").read_text())
    cases = list(dict.fromkeys(r["case"] for r in rows))
    for case in cases:
        print(f"\n### {case}\n")
        print(
            "| N | nec2c | sinusoidal | bs2 | bs1 | bs2 vs nec2c | sin vs nec2c | bs1 vs nec2c | nec5-bs2 | nec5-razor2p | razor2p vs bs2 (nec5) |"
        )
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        prev = None
        for n in sorted({r["n"] for r in rows if r["case"] == case}):
            a = {
                r["basis"]: complex(r["re"], r["im"])
                for r in rows
                if r["case"] == case and r["n"] == n
            }
            ref = z(nec[f"ladder_{case}_{n}"])
            print(
                f"| {n} | {fmt(ref)} | {fmt(a['sinusoidal'])} | {fmt(a['bs2'])} | {fmt(a['bs1'])} "
                f"| {100 * rel(a['bs2'], ref):.2f} % | {100 * rel(a['sinusoidal'], ref):.3f} % "
                f"| {100 * rel(a['bs1'], ref):.2f} % | {fmt(a['nec5-bs2'])} | {fmt(a['nec5-razor2p'])} "
                f"| {100 * rel(a['nec5-razor2p'], a['nec5-bs2']):.1f} % |"
            )
            prev = ref
        del prev


def sweep(nec: dict[str, list[float]]) -> None:
    rows = json.loads((HERE / "sweep_ours.json").read_text())
    print("\n### sweep\n")
    print(
        "| N | R' ohm/m | R_seg ohm | R_seg/abs(Zself) | R'L/abs(Zdrive,unloaded) | nec2c | sinusoidal | bs2 | bs2 vs sin | sin vs nec2c |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for n in sorted({r["n"] for r in rows}):
        base = next(r for r in rows if r["n"] == n and r["rprime"] == 0.0)
        zun = abs(z(base["sinusoidal"]))
        for r in [r for r in rows if r["n"] == n]:
            rp = r["rprime"]
            ref = z(nec[f"sweep_{n}_{rp:g}"])
            s, b = z(r["sinusoidal"]), z(r["bs2"])
            zs = abs(z(r["zself"]))
            print(
                f"| {n} | {rp:g} | {r['rseg']:.3g} | {r['rseg'] / zs:.3g} | {rp * 0.5 / zun:.3g} "
                f"| {fmt(ref)} | {fmt(s)} | {fmt(b)} | {100 * rel(b, s):.2f} % | {100 * rel(s, ref):.3f} % |"
            )


def collapse() -> None:
    rows = json.loads((HERE / "collapse.json").read_text())
    ns = sorted({r["n"] for r in rows})
    print("\n### collapse: bs2 vs sinusoidal, by x = R_seg / abs(Zself)\n")
    print("| x | " + " | ".join(f"N={n} (R' ohm/m)" for n in ns) + " |")
    print("|---|" + "---|" * len(ns))
    for x in sorted({r["x"] for r in rows}):
        cells = []
        for n in ns:
            r = next(r for r in rows if r["n"] == n and r["x"] == x)
            cells.append(
                f"{100 * rel(z(r['bs2']), z(r['sinusoidal'])):.2f} % ({r['rprime']:.3g})"
            )
        print(f"| {x:g} | " + " | ".join(cells) + " |")


def deep(nec: dict[str, list[float]]) -> None:
    rows = json.loads((HERE / "deep.json").read_text())
    rows.append({"n": 1281, **json.loads((HERE / "deeper.json").read_text())}) if (
        HERE / "deeper.json"
    ).exists() else None
    print("\n### deep ladder, ld3_r (real part of drive Z, ohm)\n")
    print("| N | nec2c | sinusoidal | bs2 | bs2 vs sinusoidal |")
    print("|---|---|---|---|---|")
    for r in rows:
        key = f"deep_ld3_r_{r['n']}"
        ref = fmt(z(nec[key])) if key in nec else "-"
        s, b = z(r["sinusoidal"]), z(r["bs2"])
        print(
            f"| {r['n']} | {ref} | {fmt(s)} | {fmt(b)} | {100 * (b.real - s.real) / s.real:+.1f} % (Re) |"
        )


def main() -> None:
    nec = json.loads((HERE / "nec2c_answers.json").read_text())
    ladder(nec)
    sweep(nec)
    collapse()
    deep(nec)


if __name__ == "__main__":
    main()
