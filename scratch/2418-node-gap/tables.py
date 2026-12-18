"""Markdown tables for the momwire#2418 README, from results.jsonl and oracle_nec5.tsv."""

import json
import math

EPS0 = 8.8541878128e-12
OMEGA = 2 * math.pi * 299.7925e6
SQ13 = math.sqrt(13.0)


def load():
    rows = [json.loads(line) for line in open("results.jsonl")]
    orc = {}
    for line in open("oracle_nec5.tsv").read().splitlines()[1:]:
        name, r, x = line.split("\t")
        z = complex(float(r), float(x))
        if name.startswith("hom"):
            z /= SQ13  # free space at sqrt(13) f, rescaled to the medium
        orc[name] = z
    return rows, orc


def pick(rows, solver, medium, spelling, a=0.5, **extra):
    out = {}
    for r in rows:
        if (r["solver"], r["medium"], r["spelling"], r["a_mm"]) == (
            solver,
            medium,
            spelling,
            a,
        ) and r["extra"] == extra:
            out[r["n"]] = complex(r["R"], r["X"])
    return out


def zs(z):
    return "—" if z is None else f"{z.real:.2f}{z.imag:+.2f}j"


def wea(medium, a_mm):
    eps = EPS0 * (1.0 if medium == "fs" else 13.0)
    return OMEGA * eps * a_mm * 1e-3


def table(head, body):
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for b in body:
        print("| " + " | ".join(b) + " |")
    print()


def main():
    rows, orc = load()
    ns = [5, 10, 20, 40, 80, 160, 320, 640, 1280]

    print("### T1 buried split ladder, Z (ohm)\n")
    cols = [pick(rows, s, "bur", "split") for s in ("bs2", "bs1", "razor2p")]
    table(
        ["n/half", "h/a", "NEC-5", "bs2", "bs1", "razor2p"],
        [
            [str(n), f"{500 / n:.2f}", zs(orc.get(f"bur_a0.5_n{n}"))]
            + [zs(c.get(n)) for c in cols]
            for n in ns
        ],
    )

    print("### T2 the same as admittance: G and B (mS)\n")

    def gb(z):
        if z is None:
            return "—"
        y = 1 / z
        return f"{y.real * 1e3:.4f} / {y.imag * 1e3:+.4f}"

    table(
        ["n/half", "h/a", "NEC-5 G / B", "bs2 G / B", "bs1 G / B", "razor2p G / B"],
        [
            [str(n), f"{500 / n:.2f}", gb(orc.get(f"bur_a0.5_n{n}"))]
            + [gb(c.get(n)) for c in cols]
            for n in ns
        ],
    )

    print("### T3 B added per halving of the mesh, in units of 4 ln2 w eps a\n")
    unit = 4 * math.log(2) * wea("hom", 0.5)
    series = {
        "NEC-5 buried": {
            n: orc[f"bur_a0.5_n{n}"] for n in ns if f"bur_a0.5_n{n}" in orc
        },
        "NEC-5 hom": {n: orc[f"hom_a0.5_n{n}"] for n in ns if f"hom_a0.5_n{n}" in orc},
        "bs2 buried": cols[0],
        "bs2 hom, exact kernel": pick(rows, "bs2", "hom", "split", exact_kernel=True),
        "bs2 hom, extended kernel": pick(
            rows, "bs2", "hom", "split", extended_kernel=True
        ),
        "bs1 buried": cols[1],
        "razor2p buried": cols[2],
        "bs2 one wire, buried": pick(rows, "bs2", "bur", "one"),
    }
    body = []
    for name, s in series.items():
        cells = []
        for n in ns[1:]:
            m = n // 2
            if name.startswith("bs2 one"):
                m = {10: 4}.get(n, m)
            if (
                n in s
                and m in s
                and n != 10
                or (n == 10 and m in s and n in s and not name.startswith("bs2 one"))
            ):
                cells.append(f"{((1 / s[n]).imag - (1 / s[m]).imag) / unit:.2f}")
            else:
                cells.append("—")
        body.append([name] + cells)
    table(["series"] + [f"{n // 2}→{n}" for n in ns[1:]], body)

    print(
        "### T4 the reduced kernel's excess susceptance, (B_reduced − B_exact) / (w eps a)\n"
    )
    body = []
    for solver, medium, a in (
        ("bs2", "hom", 0.25),
        ("bs2", "hom", 0.5),
        ("bs2", "hom", 1.0),
        ("bs2", "hom", 2.0),
        ("bs2", "fs", 0.5),
        ("bs1", "hom", 0.5),
        ("razor2p", "hom", 0.5),
    ):
        red = pick(rows, solver, medium, "split", a)
        ex = pick(rows, solver, medium, "split", a, exact_kernel=True)
        for n in sorted(set(red) & set(ex)):
            exc = ((1 / red[n]).imag - (1 / ex[n]).imag) / wea(medium, a)
            body.append(
                [solver, medium, f"{a:g}", str(n), f"{250 / n / a:.2f}", f"{exc:.2f}"]
            )
    table(["basis", "medium", "a mm", "n/half", "h/a", "excess"], body)

    print(
        "### T5 media, bs2 split vs NEC-5 split (Z, ohm; hom rescaled by 1/sqrt 13)\n"
    )
    body = []
    for n in ns[:7]:
        r = [str(n), f"{500 / n:.2f}"]
        for m in ("fs", "bur", "burl", "hom"):
            r += [
                zs(orc.get(f"{m}_a0.5_n{n}")),
                zs(pick(rows, "bs2", m, "split").get(n)),
            ]
        body.append(r)
    table(
        ["n/half", "h/a"]
        + [f"{m} {e}" for m in ("fs", "bur", "burl", "hom") for e in ("NEC-5", "bs2")],
        body,
    )

    print("### T6 spellings, buried, bs2 (Z, ohm)\n")
    sp = {s: pick(rows, "bs2", "bur", s) for s in ("split", "one", "unfed")}
    body = [
        [
            str(n),
            zs(sp["split"].get(n if n != 4 else 5)),
            zs(sp["one"].get(n)),
            zs(sp["unfed"].get(n)),
        ]
        for n in (4, 10, 20, 40, 80, 160, 320)
    ]
    table(
        [
            "n/half (split at 4: n=5)",
            "split, node gap",
            "one wire, point gap",
            "one wire + unfed node at L/4",
        ],
        body,
    )

    print("### T7 radius at a fixed mesh, buried split (Z, ohm)\n")
    body = []
    for a in (0.25, 0.5, 1.0, 2.0):
        b2 = pick(rows, "bs2", "bur", "split", a)
        for n in (40, 160):
            body.append(
                [
                    f"{a:g}",
                    str(n),
                    f"{250 / n / a:.2f}",
                    zs(orc.get(f"bur_a{a:g}_n{n}")),
                    zs(b2.get(n)),
                ]
            )
    table(["a mm", "n/half", "h/a", "NEC-5", "bs2"], body)

    print(
        "### T8 where the excess lives: graded meshes, hom, 38 coarse segments a half (h/a 13)\n"
    )
    body = []
    for sp_ in (
        "graded:25:16",
        "graded:12.5:8",
        "graded:3.125:2",
        "graded:12.5:4",
        "graded:3.125:1",
    ):
        red = pick(rows, "bs2", "hom", sp_)[38]
        ex = pick(rows, "bs2", "hom", sp_, exact_kernel=True)[38]
        _, d, m = sp_.split(":")
        hn = float(d) / int(m)
        exc = ((1 / red).imag - (1 / ex).imag) / wea("hom", 0.5)
        body.append([d, m, f"{hn / 0.5:.2f}", zs(red), zs(ex), f"{exc:.2f}"])
    table(
        [
            "fine span mm",
            "segments in it",
            "fine h/a",
            "bs2 reduced",
            "bs2 exact",
            "excess / (w eps a)",
        ],
        body,
    )

    print("### T9 exact_kernel='auto' (what the deck seam binds for bs2)\n")
    body = []
    for m in ("bur", "hom"):
        au = pick(rows, "bs2", m, "split", exact_kernel="auto")
        df = pick(rows, "bs2", m, "split")
        for n in sorted(au):
            body.append(
                [
                    m,
                    str(n),
                    f"{500 / n:.2f}",
                    zs(df.get(n)),
                    zs(au[n]),
                    "yes" if abs(au[n] - df[n]) > 1e-9 else "no",
                ]
            )
    table(["medium", "n/half", "h/a", "default", "auto", "engaged"], body)


if __name__ == "__main__":
    main()
