"""momwire-razor2p (standalone/, unit 4): the launcher's contract, at the edges.

The corpus gate (`scripts/core_split/exe_compare.py`) holds every deck's
printout to `momwire-nec5-razor2p`'s. These tests hold the rest of the
contract, where the executable must behave as the launcher does without a
deck to compare: the stdin form, `-version`, the argument errors, SimNEC's
streaming call, a deck asking for a `.GMO` file, the version check, and the
rule that CPython is loaded, never linked.

The executable needs a static OpenBLAS (`standalone/build_openblas.sh`) and a
CMake build, which no CI lane makes, so this module runs only when
MOMWIRE_RAZOR2P_EXE names a built executable whose momwire environment is
this one.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from _standalone_point_gap import advisories
from _standalone_version import assert_standalone_line

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
EXE = os.environ.get("MOMWIRE_RAZOR2P_EXE")

pytestmark = pytest.mark.skipif(
    not EXE, reason="MOMWIRE_RAZOR2P_EXE does not name a built momwire-razor2p"
)

DIPOLE = FIXTURES / "razor_printout_3a" / "node_gap_two_sources.nec"
EXAMPLE3 = FIXTURES / "4nec2_example3" / "EXAMPLE3.inp"


def _launcher() -> str:
    name = "momwire-nec5-razor2p" + (".exe" if sys.platform == "win32" else "")
    found = shutil.which("momwire-nec5-razor2p") or str(
        Path(sys.executable).parent / name
    )
    assert Path(found).exists(), found
    return found


def _run(argv, *, cwd, stdin=subprocess.DEVNULL, env=None, routes=None):
    env = dict(os.environ if env is None else env)
    if routes is not None:
        env["MW_EXE_ROUTE_LOG"] = str(routes)
    return subprocess.run(
        argv, cwd=cwd, stdin=stdin, env=env, capture_output=True, check=False
    )


def _both(argv_tail, tmp_path, *, stdin_text=None):
    """The executable's and the launcher's run of the same command line, each
    in its own copy of the working directory: (exe result, launcher result,
    exe dir, launcher dir)."""
    out = []
    for name, prog in (("exe", EXE), ("launcher", _launcher())):
        d = tmp_path / name
        d.mkdir()
        for f in (DIPOLE, EXAMPLE3):
            shutil.copy(f, d / f.name)
        # 4nec2 writes no EN. Since momwire#1698 the two-path form closes a
        # deck at end of file as the stdin form does; the copy with EN keeps
        # the .GMO case independent of that rule.
        (d / "EXAMPLE3_EN.nec").write_bytes(EXAMPLE3.read_bytes() + b"EN\n")
        stdin = subprocess.DEVNULL
        if stdin_text is not None:
            (d / "stdin.txt").write_text(stdin_text)
            stdin = open(d / "stdin.txt", "rb")  # noqa: SIM115 - closed below
        try:
            out.append(_run([prog, *argv_tail], cwd=d, stdin=stdin))
        finally:
            if stdin_text is not None:
                stdin.close()
    return out[0], out[1], tmp_path / "exe", tmp_path / "launcher"


def test_python_is_loaded_never_linked():
    if sys.platform != "linux":
        pytest.skip("ldd is the Linux check")
    ldd = subprocess.run(["ldd", EXE], capture_output=True, text=True, check=True)
    assert "libpython" not in ldd.stdout, ldd.stdout


def test_a_covered_deck_never_starts_python(tmp_path):
    routes = tmp_path / "routes"
    r = _run([EXE, str(DIPOLE), str(tmp_path / "x.out")], cwd=tmp_path, routes=routes)
    assert r.returncode == 0, r.stderr
    assert routes.read_text().split(" ", 1)[0].startswith("cxx"), routes.read_text()
    ref = _run([_launcher(), str(DIPOLE), str(tmp_path / "ref.out")], cwd=tmp_path)
    assert ref.returncode == 0
    assert (tmp_path / "x.out").read_bytes() == (tmp_path / "ref.out").read_bytes()


@pytest.mark.parametrize(("mode", "shown"), [("deck", 1), ("off", 0)])
def test_the_cxx_route_prints_the_point_gap_advisory(mode, shown, tmp_path):
    """momwire#2539: a thick dipole the C++ route answers advises as the
    launcher does, and once (the fallback's Python would say it itself)."""
    deck = tmp_path / "thick.nec"
    deck.write_text(
        "CM invented thick dipole (momwire#2539)\nCE\nGW 1 21 0 0 -.25 0 0 .25 .01\n"
        "GE 0\nFR 0 1 0 0 300.\nEX 0 1 11 0 1. 0.\nXQ\nEN\n"
    )
    env = dict(os.environ, MOMWIRE_ADVISORIES=mode)
    routes = tmp_path / "routes"
    exe = _run([EXE, "thick.nec", "x.out"], cwd=tmp_path, env=env, routes=routes)
    ref = _run([_launcher(), "thick.nec", "ref.out"], cwd=tmp_path, env=env)
    assert exe.returncode == ref.returncode == 0
    assert routes.read_text().startswith("cxx"), routes.read_text()
    assert advisories(exe.stderr) == advisories(ref.stderr)
    assert len(advisories(ref.stderr)) == shown
    assert (exe.stderr != b"") == bool(shown)


def test_a_deck_asking_for_a_gmo_file_writes_it_as_the_launcher_does(tmp_path):
    exe, ref, de, dl = _both(["EXAMPLE3_EN.nec", "EXAMPLE3.out"], tmp_path)
    assert exe.returncode == ref.returncode == 0
    assert (de / "EXAMPLE3.out").read_bytes() == (dl / "EXAMPLE3.out").read_bytes()
    assert (dl / "EXAMPLE3.GMO").exists()
    assert (de / "EXAMPLE3.GMO").read_bytes() == (dl / "EXAMPLE3.GMO").read_bytes()


def test_the_two_path_form_closes_a_deck_without_en_as_the_launcher_does(tmp_path):
    # momwire#1698: the licensed NEC-5 closes a deck at end of file.
    exe, ref, de, dl = _both([EXAMPLE3.name, "EXAMPLE3.out"], tmp_path)
    assert exe.returncode == ref.returncode == 0
    printout = (de / "EXAMPLE3.out").read_bytes()
    assert printout == (dl / "EXAMPLE3.out").read_bytes()
    assert b"NEC ERROR" not in printout


def test_the_stdin_form(tmp_path):
    exe, ref, de, dl = _both(
        [], tmp_path, stdin_text=f"{EXAMPLE3.name}\nEXAMPLE3.out\n"
    )
    assert exe.returncode == ref.returncode == 0
    assert (de / "EXAMPLE3.out").read_bytes() == (dl / "EXAMPLE3.out").read_bytes()
    assert (de / "EXAMPLE3.GMO").read_bytes() == (dl / "EXAMPLE3.GMO").read_bytes()


@pytest.mark.parametrize(
    "argv",
    [["only-one.nec"], ["a.nec", "b.out", "c"], ["-", "-"]],
    ids=["one argument", "three arguments", "streaming"],
)
def test_the_command_line_edges_answer_as_the_launcher(argv, tmp_path):
    exe, ref, _de, _dl = _both(argv, tmp_path)
    assert (exe.returncode, exe.stdout) == (ref.returncode, ref.stdout)
    if argv == ["-", "-"]:
        assert exe.stderr.strip() == ref.stderr.strip()


def test_the_version_line_marks_the_executable(tmp_path):
    """The launcher's line, NAME suffixed `-standalone-<variant>` (momwire#1831)."""
    exe, ref, _de, _dl = _both(["-version"], tmp_path)
    assert exe.returncode == ref.returncode == 0
    assert_standalone_line(exe.stdout, ref.stdout)


def test_another_release_beside_it_is_refused_in_the_printout(tmp_path):
    """A momwire environment whose installed release is not the executable's:
    every deck is refused, by name, in the printout; nothing is solved."""
    home = tmp_path / "env"
    if sys.platform == "win32":
        sp = home / "Lib" / "site-packages"
    else:
        sp = home / "lib" / f"python{sys.version_info[0]}.{sys.version_info[1]}"
        sp = sp / "site-packages"
    meta = sp / "momwire-0.0.1.dist-info"
    meta.mkdir(parents=True)
    (meta / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: momwire\nVersion: 0.0.1\n\n"
    )
    env = dict(os.environ, MOMWIRE_PYTHON_HOME=str(home))
    r = _run([EXE, str(DIPOLE), str(tmp_path / "x.out")], cwd=tmp_path, env=env)
    assert r.returncode == 0
    text = (tmp_path / "x.out").read_bytes().decode("latin-1")
    assert "the momwire installed beside it is 0.0.1" in text, text
    assert "NEC ERROR" in text


SOMM_DIPOLE = FIXTURES / "razor_printout_somm" / "gn0_served_dipole.nec"


def test_the_sommerfeld_grid_store_is_its_own_and_moves_no_byte(tmp_path):
    """The executable keeps its own store of the Sommerfeld masters (S4,
    Steve 10-15): a GN 0 deck run cold writes it under MOMWIRE_SOMM_CACHE_DIR
    /exe/<version and build>, a second run reads it, a damaged file is a miss
    that is refilled, and every printout is the launcher's, byte for byte.
    With MOMWIRE_SOMM_CACHE=0 nothing is written."""
    store = tmp_path / "store"
    env = dict(os.environ, MOMWIRE_SOMM_CACHE_DIR=str(store), MOMWIRE_SOMM_CACHE="1")
    ref = _run([_launcher(), str(SOMM_DIPOLE), str(tmp_path / "ref.out")], cwd=tmp_path)
    assert ref.returncode == 0, ref.stderr
    want = (tmp_path / "ref.out").read_bytes()

    def exe_run(name, extra=None):
        routes = tmp_path / f"{name}.routes"
        r = _run(
            [EXE, str(SOMM_DIPOLE), str(tmp_path / f"{name}.out")],
            cwd=tmp_path,
            env={**env, **(extra or {})},
            routes=routes,
        )
        assert r.returncode == 0, r.stderr
        assert routes.read_text().startswith("cxx"), routes.read_text()
        assert (tmp_path / f"{name}.out").read_bytes() == want, name

    exe_run("cold")
    grids = sorted((store / "exe").glob("*/*.grid"))
    assert grids, list(store.rglob("*"))
    stamps = [g.read_bytes() for g in grids]
    exe_run("warm")
    assert [g.read_bytes() for g in grids] == stamps
    grids[0].write_bytes(grids[0].read_bytes()[:-9] + b"\0" * 9)
    exe_run("damaged")
    assert grids[0].read_bytes() == stamps[0]

    off = tmp_path / "off"
    exe_run("off", {"MOMWIRE_SOMM_CACHE": "0", "MOMWIRE_SOMM_CACHE_DIR": str(off)})
    assert not off.exists()


@pytest.mark.parametrize("route", ["cxx", "fallback"])
def test_momwire_times_on_both_routes(route, tmp_path):
    """MOMWIRE_TIMES=1 on the C++ route and on the embedded Python's: the
    printout's timing lines measured, every other byte the untimed one's, and
    one `times:` line, the fallback's carrying the interpreter's load."""
    sys.path.insert(0, str(ROOT / "tests"))
    import times_check as tc

    deck = FIXTURES / "momwire_times" / "buried_radials.nec"
    shutil.copy(deck, tmp_path / deck.name)
    env = dict(os.environ)
    if route == "fallback":
        env["MW_EXE_FORCE_FALLBACK"] = "1"
    _run([EXE, deck.name, "off.out"], cwd=tmp_path, env=env)
    env["MOMWIRE_TIMES"] = "1"
    run = _run([EXE, deck.name, "on.out"], cwd=tmp_path, env=env)
    on = (tmp_path / "on.out").read_text(encoding="latin-1")
    assert tc.zero_timing(on) == (tmp_path / "off.out").read_text(encoding="latin-1")
    (line,) = tc.times_lines(run.stderr)
    assert line["route"] == route and line["runs"] == 1 and line["fill_ms"] > 0.0
    if route == "fallback":
        # CPython and momwire's import. Not compared with fill_ms: since
        # momwire#1494 scipy loads inside the solve, not at import, so the
        # fill can now outlast the load.
        assert line["load_ms"] > 0.0
    ((fill, factor),), (run_time,) = tc.printout_timing(on)
    assert fill + factor <= run_time + 1e-3
    assert tc.timed_extras(on)[1:] == (5, 1)


def test_the_fallback_ignores_the_pragmas_the_executable_does_not_carry(tmp_path):
    """A deck's pragma cards hold on both of the hybrid's routes alike: the
    C++ route runs `CM momwire: pair_reuse` and ignores
    `CM momwire: rotational_symmetry` (no executable carries it), and the
    embedded launcher, forced, is told to ignore it too
    (`_features.withhold_pragmas`), so the two printouts are one, line 2
    naming the one and noting the other."""
    body = DIPOLE.read_text(encoding="latin-1")
    deck = tmp_path / "pragma.nec"
    deck.write_text(
        "CM momwire: pair_reuse\nCM momwire: rotational_symmetry\n" + body,
        encoding="latin-1",
        newline="",
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("MOMWIRE_X_")}
    outs = {}
    for force in ("0", "1"):
        routes = tmp_path / f"routes{force}"
        out = tmp_path / f"{force}.out"
        r = _run(
            [EXE, str(deck), str(out)],
            cwd=tmp_path,
            env=dict(env, MW_EXE_FORCE_FALLBACK=force),
            routes=routes,
        )
        assert r.returncode == 0, r.stderr
        route = routes.read_text().split(" ", 1)[0]
        assert route.startswith("fallback" if force == "1" else "cxx"), route
        outs[force] = out.read_bytes()
    line2 = outs["0"].split(b"\n")[1].rstrip(b"\r")
    assert line2.endswith(b" +pair_reuse (pragma ignored: rotational_symmetry)"), line2
    assert outs["1"] == outs["0"]
