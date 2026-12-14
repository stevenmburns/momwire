"""momwire#2296: the moved goldens' feed impedances, origin/main against the
branch, as a markdown table (scratch/2296-close-parallel/golden_moves.md)."""

import re
import subprocess

FLOAT = re.compile(r"[-+]?\d\.\d+E[-+]\d\d")
files = subprocess.run(
    [
        "git",
        "diff",
        "--name-only",
        "origin/main",
        "--",
        "tests/fixtures/golden_printouts",
        "tests/fixtures/stable_path_goldens",
    ],
    capture_output=True,
    text=True,
    check=True,
).stdout.split()
files = [f for f in files if f.endswith(".out")]


def feeds(text):
    out, lines = [], text.splitlines()
    for i, ln in enumerate(lines):
        if "ANTENNA INPUT PARAMETERS" in ln:
            j = i + 1
            while j < len(lines) and not FLOAT.search(lines[j]):
                j += 1
            while j < len(lines) and FLOAT.search(lines[j]):
                v = [float(x) for x in FLOAT.findall(lines[j])]
                if len(v) >= 6:
                    out.append(complex(v[4], v[5]))
                j += 1
    return out


LIMITS = {}
for log in ("probe9_r3.log", "probe9.log", "probe9_quad.log"):
    try:
        cur = None
        for ln in open(f"scratch/2296-close-parallel/{log}"):
            if ln.startswith("eznec"):
                cur = ln.strip().replace("/", "__").replace(".nec", "")
            elif cur and ln.startswith("  off q="):
                q = ln.split("q=")[1].split()[0]
                v = [float(x) for x in FLOAT.findall(ln)]
                LIMITS.setdefault(cur, {})[q] = complex(v[4], v[5])
    except FileNotFoundError:
        pass

rows = []
for f in sorted(files):
    old = subprocess.run(
        ["git", "show", f"origin/main:{f}"],
        capture_output=True,
        text=True,
        encoding="latin-1",
    ).stdout
    new = open(f, encoding="latin-1").read()
    zo, zn = feeds(old), feeds(new)
    if not zo or not zn:
        rows.append((f, "-", "-", "-", ""))
        continue
    worst = max(
        range(min(len(zo), len(zn))), key=lambda i: abs(zn[i] - zo[i]) / abs(zo[i])
    )
    a, b = zo[worst], zn[worst]
    stem = f.split("/")[-1].replace(".out", "")
    lim = LIMITS.get(stem, {})
    ltxt = ", ".join(
        f"q{q}: {z.real:.5g}{z.imag:+.5g}j" for q, z in sorted(lim.items())
    )
    rows.append(
        (
            f.replace("tests/fixtures/", ""),
            f"{a.real:.5g}{a.imag:+.5g}j",
            f"{b.real:.5g}{b.imag:+.5g}j",
            f"{abs(b - a) / abs(a):.1e}",
            ltxt,
        )
    )

print("# momwire#2296: golden feed-impedance moves\n")
print(
    "Feed Z as printed (5 figures) on origin/main and on fix/2296-bs2-close-parallel,"
)
print("the source row that moved most when a deck has several frequencies or")
print("sources. `|dZ|/|Z|` is from the printed digits, so 0.0e+00 means the move")
print("is below the fifth figure (other cells of the printout moved: currents,")
print("pattern, or a later frequency). Limit: the rule OFF at n_qp_pair = 32 / 64,")
print("ladder off, through the same renderer (probe9.py), where measured.\n")
print("| golden | origin/main | branch | \\|dZ\\|/\\|Z\\| | rule-off limit |")
print("|---|---|---|---|---|")
for r in rows:
    print("| " + " | ".join(r) + " |")
