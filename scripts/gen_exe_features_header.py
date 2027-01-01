"""Write `standalone/exe_features.h` from the feature registry.

The standalone executables (`standalone/momwire_razor2p.cpp`) decide which
`MOMWIRE_X_<NAME>` variables they run, refuse, ignore or name on line 2 from
seven tables that are the registry's (`momwire._features`) data, restated in
C++. The header is GENERATED from the registry, never edited, so a promotion
(a reach, a default) or a new alias edits `_features.py` alone and is carried
to the executables by re-running this script. `tests/test_exe_features_header.py`
holds the committed header equal to this script's output byte for byte, so a
registry edit without the regeneration fails there, not in a release.

The tables, each in the registry's order (EXE_FEATURES's is line 2's order):

- FEATURE_ALIASES   every feature's older variable spellings (`Feature.aliases`);
- REMOVED_ENV       `_features.REMOVED_ENV`, the variables folded into others;
- RETIRED_FEATURES  `_features.RETIRED`, the features whose flag is gone: the
                    variable accepted, the deleted path's request noted;
- EXE_FEATURES      every feature whose reach covers an executable's level,
                    with that reach and its `default`;
- EXE_FEATURE_BASES `_features.EXE_FEATURE_BASES`: a carried feature only one
                    basis's route runs, refused on the others at its level;
- EXE_IGNORED       a carried feature a basis reaches, may run, and whose
                    solver family does not honour it (`_features.honours`) or on
                    which it is inert (`Feature.inert`):
                    accepted unread and left off line 2;
- PRAGMA_FEATURES   the features a deck's pragma card may ask for
                    (`Feature.pragma`).

Usage (in an environment where momwire imports):

    python scripts/gen_exe_features_header.py           # rewrite the header
    python scripts/gen_exe_features_header.py --check   # exit 1 if it is stale
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from momwire import _features as F

ROOT = Path(__file__).resolve().parent.parent
HEADER = ROOT / "standalone" / "exe_features.h"
CMAKE = ROOT / "standalone" / "CMakeLists.txt"
EXE_MAIN = ROOT / "standalone" / "momwire_razor2p.cpp"

# Each BASIS an executable is built as, and the shallowest level it is built
# at: "bs2" names both B-spline executables, nec5's (the Windows level) and
# nec42's (deeper), and "bs1" / "bs3" the same two at their run-time degree
# (momwire#1782); "sinusoidal" names nec42's and nec2c's.
SHALLOWEST = {
    "razor2p": "exe-nec5-bs2-razor2p-windows",
    "bs2": "exe-nec5-bs2-razor2p-windows",
    "bs1": "exe-nec5-bs2-razor2p-windows",
    "bs3": "exe-nec5-bs2-razor2p-windows",
    "sinusoidal": "exe-nec42-sinusoidal",
}


def exe_bases() -> set[str]:
    """Every BASIS an executable is built with (CMakeLists.txt's
    MW_EXE_BASIS_NAME, and the main's default)."""
    names = set(re.findall(r'MW_EXE_BASIS_NAME="([a-z0-9-]+)"', CMAKE.read_text()))
    default = r'#define MW_EXE_BASIS_NAME "([a-z0-9-]+)"'
    names |= set(re.findall(default, EXE_MAIN.read_text()))
    # the degrees a B-spline executable answers at run time (`pick_basis`)
    choices = re.search(r'choices: (bs1, bs2, bs3)"', EXE_MAIN.read_text())
    return names | set(choices.group(1).split(", ") if choices else ())


def first_exe_level() -> int:
    return min(F._level(L.id) for L in F.LEVELS if L.id.startswith("exe-"))


def carried() -> list[str]:
    """EXE_FEATURES's names: each feature whose reach covers an executable."""
    first = first_exe_level()
    return [n for n, f in F.FEATURES.items() if f.reach >= first]


def ignored() -> list[tuple[str, str]]:
    """EXE_IGNORED's rows, (basis, name). A feature a basis cannot reach is
    refused there, and one EXE_FEATURE_BASES keeps to another basis is
    refused too: neither needs a row (a refusal never reaches line 2)."""
    bases = exe_bases()
    if bases != set(SHALLOWEST):
        raise SystemExit(
            f"SHALLOWEST names {sorted(SHALLOWEST)}, CMake builds {sorted(bases)}"
        )
    rows = []
    for basis, level_id in SHALLOWEST.items():
        level = F._level(level_id)
        solver = F.basis_solver(basis)
        for name in carried():
            if F.FEATURES[name].reach < level:
                continue
            if F.EXE_FEATURE_BASES.get(name, basis) != basis:
                continue
            if not F.honours(name, solver) or basis in F.FEATURES[name].inert:
                rows.append((basis, name))
    return rows


def _c(s: str) -> str:
    assert re.fullmatch(r"[A-Za-z0-9_.-]*", s), s
    return f'"{s}"'


def _text(s: str) -> str:
    """A C string of prose (a retired feature's `path`)."""
    assert re.fullmatch(r"[A-Za-z0-9_.,;() -]*", s), s
    return f'"{s}"'


def _table(decl: str, rows: list[str], what: str) -> list[str]:
    # A C++ array has at least one element, and the main's loops read every
    # row as a real one: an emptied table needs a sentinel there first.
    if not rows:
        raise SystemExit(
            f"{what} would be empty; give the main's loops a sentinel first"
        )
    return [f"{decl} = {{\n", *(f"    {r},\n" for r in rows), "};\n"]


def render() -> str:
    aliases = [
        f"{{{_c(a)}, {_c(f.name)}}}" for f in F.FEATURES.values() for a in f.aliases
    ]
    removed = [
        f"{{{_c(var)}, {_c(new)}, {_c(since)}}}"
        for var, (new, since) in F.REMOVED_ENV.items()
    ]
    retired = [
        f"{{{_c(r.name)}, {_c(r.env)}, {_c(r.release)}, {r.issue}, "
        f"{'true' if r.answer else 'false'}, {_text(r.path)}}}"
        for r in F.RETIRED.values()
    ]
    features = []
    for n in carried():
        f = F.FEATURES[n]
        features.append(f"{{{_c(n)}, {f.reach}, {'true' if f.default else 'false'}}}")
    bases = [f"{{{_c(n)}, {_c(b)}}}" for n, b in F.EXE_FEATURE_BASES.items()]
    for n, b in F.EXE_FEATURE_BASES.items():
        if n not in carried() or b not in SHALLOWEST:
            raise SystemExit(
                f"EXE_FEATURE_BASES: {n} -> {b} is not a carried feature on a built basis"
            )
    ignore = [f"{{{_c(b)}, {_c(n)}}}" for b, n in ignored()]
    pragma = [_c(n) for n, f in F.FEATURES.items() if f.pragma]
    if not pragma:
        raise SystemExit(
            "PRAGMA_FEATURES would be empty; give the main's loops a sentinel first"
        )
    out = [
        "// The executables' copy of the feature registry (`momwire._features`).\n",
        "// GENERATED by scripts/gen_exe_features_header.py from\n",
        "// src/momwire/_features.py -- do not edit; re-run the script after a registry\n",
        "// edit (tests/test_exe_features_header.py holds the two equal). Included once,\n",
        "// inside momwire_razor2p.cpp's unnamed namespace, which says how each is read.\n",
        "#pragma once\n",
        "\n",
        "// {older variable, feature}: `Feature.aliases`.\n",
        *_table("const char *const FEATURE_ALIASES[][2]", aliases, "FEATURE_ALIASES"),
        "\n",
        '// {variable, the one that replaces it, the release that removed it or ""\n',
        "// if none had it}: `_features.REMOVED_ENV`.\n",
        *_table("const char *const REMOVED_ENV[][3]", removed, "REMOVED_ENV"),
        "\n",
        "struct RetiredFeature {\n",
        "    const char *name;\n",
        "    const char *env;\n",
        "    const char *release;  // the release that retired it\n",
        "    int issue;\n",
        "    bool answer;       // what every caller now gets\n",
        "    const char *path;  // what the notice says is used instead\n",
        "};\n",
        "// `_features.RETIRED`: accepted, never run; asking for the deleted path\n",
        "// (the variable's value is not `answer`) prints `_features.RETIRED_NOTE`.\n",
        *_table("const RetiredFeature RETIRED_FEATURES[]", retired, "RETIRED_FEATURES"),
        "\n",
        "struct ExeFeature {\n",
        "    const char *name;\n",
        "    int reach;\n",
        "    bool default_on;  // the registry's `default`: on within reach unless set off\n",
        "};\n",
        f"// Every feature whose reach covers an executable (level {first_exe_level()} or\n",
        "// deeper), in the registry's order, which is line 2's.\n",
        *_table("const ExeFeature EXE_FEATURES[]", features, "EXE_FEATURES"),
        "\n",
        "// {feature, the one basis whose route runs it}: `_features.EXE_FEATURE_BASES`.\n",
        *_table("const char *const EXE_FEATURE_BASES[][2]", bases, "EXE_FEATURE_BASES"),
        "\n",
        "// {basis, feature}: carried, within the basis's reach, not kept to another\n",
        "// basis, and not honoured by its solver family (`_features.honours`) or\n",
        "// inert on it (`Feature.inert`).\n",
        *_table("const char *const EXE_IGNORED[][2]", ignore, "EXE_IGNORED"),
        "\n",
        "// `Feature.pragma`: what a deck's `CM momwire:` card may ask for.\n",
        f"const char *const PRAGMA_FEATURES[] = {{{', '.join(pragma)}}};\n",
    ]
    return "".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--check", action="store_true", help="exit 1 if the header is stale"
    )
    args = ap.parse_args(argv)
    text = render()
    if args.check:
        current = HEADER.read_text(encoding="utf-8") if HEADER.exists() else ""
        if current != text:
            print(
                f"{HEADER.relative_to(ROOT)} is stale: run {Path(__file__).name}",
                file=sys.stderr,
            )
            return 1
        return 0
    HEADER.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {HEADER.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
