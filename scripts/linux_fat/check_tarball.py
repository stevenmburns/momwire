"""Gate: what the Linux tarball holds (standalone.yml `linux-artifact`).

    python scripts/linux_fat/check_tarball.py TARBALL_OR_DIR

TARBALL_OR_DIR is momwire-nec5-linux-x86_64.tar.gz, or the folder it unpacks
to (named momwire-nec5-linux-x86_64). Since momwire#2228 the tarball ships
ONE fat program per engine, which picks avx2 or sse2 by CPU:

    momwire-nec5-razor2p-linux       momwire-nec5-bs2-linux
    momwire-nec42-sinusoidal-linux   momwire-nec42-linux

and, for the deprecation window, the names up to 0.101.1 (`<program>-avx2`,
`<program>-sse2`) as hard links to those programs (a program run under one
runs the variant its name names, standalone/exe_name.h). In the tarball a
hard link is a link member naming its program; unpacked, the same bytes.
Every program is executable; README.txt beside them; nothing else -- the
picking scripts in particular are gone. Exits 1 on any departure.
"""

from __future__ import annotations

import hashlib
import stat
import sys
import tarfile
from pathlib import Path

TOP = "momwire-nec5-linux-x86_64"
PROGRAMS = (
    "momwire-nec5-razor2p-linux",
    "momwire-nec5-bs2-linux",
    "momwire-nec42-sinusoidal-linux",
    "momwire-nec42-linux",
)


def expected_programs() -> dict[str, str]:
    """Each program's path in the tarball, mapped to the fat program it is."""
    want = {}
    for p in PROGRAMS:
        fat = f"{TOP}/{p}"
        want[fat] = fat
        for v in ("avx2", "sse2"):
            want[f"{fat}-{v}"] = fat
    return want


def tree_problems(names: list[str]) -> list[str]:
    """What is wrong with the member list (POSIX paths, files only)."""
    want = set(expected_programs()) | {f"{TOP}/README.txt"}
    have = set(names)
    problems = [f"missing {n}" for n in sorted(want - have)]
    problems += [f"unexpected {n}" for n in sorted(have - want)]
    return problems


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_dir(names: list[str], root: Path) -> list[str]:
    bad = []
    programs = expected_programs()
    for name, fat in sorted(programs.items()):
        p = root / name
        if not p.is_file() or not (root / fat).is_file():
            continue
        if not p.stat().st_mode & stat.S_IXUSR:
            bad.append(f"{name} is not executable")
        if name != fat and sha256(p) != sha256(root / fat):
            bad.append(f"{name} is not the bytes of {fat}")
    return bad


def tar_problems(members: list[tarfile.TarInfo]) -> list[str]:
    """Each program's three names: one regular executable file, and two hard
    links to it (whichever of the three tar met first is the file)."""
    bad = []
    by_name = {m.name: m for m in members}
    groups: dict[str, list[str]] = {}
    for name, fat in expected_programs().items():
        groups.setdefault(fat, []).append(name)
    for fat, names in sorted(groups.items()):
        ms = [by_name[n] for n in names if n in by_name]
        files = [m for m in ms if m.isfile()]
        if len(files) != 1:
            bad.append(f"{fat}: {len(files)} regular files among its names, not 1")
            continue
        (f,) = files
        if not f.mode & stat.S_IXUSR:
            bad.append(f"{f.name} is not executable")
        for m in ms:
            if m is not f and not (m.islnk() and m.linkname == f.name):
                bad.append(f"{m.name} is not a hard link to {f.name}")
    return bad


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    target = Path(argv[0])
    bad: list[str] = []
    if target.is_dir():
        if target.name != TOP:
            print(f"::error::{target} is not a folder named {TOP}")
            return 2
        names = [
            f"{TOP}/{p.relative_to(target).as_posix()}"
            for p in target.rglob("*")
            if p.is_file()
        ]
        bad = tree_problems(names) + check_dir(names, target.parent)
    else:
        with tarfile.open(target) as tar:
            members = [m for m in tar.getmembers() if not m.isdir()]
            names = [m.name for m in members]
            bad = tree_problems(names)
            bad += tar_problems(members)
    for problem in bad:
        print(f"::error::{problem}")
    for name in sorted(names):
        print(name)
    print(
        f"{len(expected_programs())} programs, {len(PROGRAMS)} fat executables and their old names"
    )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
