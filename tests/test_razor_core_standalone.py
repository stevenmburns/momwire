"""razor's core TUs build and run with no Python: the core/binding split's contract.

`_razor_core.cpp` and `_razor_t2_core.cpp` hold razor's kernels behind
`mw::view` signatures, and `_accel_razor.cpp` / `_accel_razor_t2.cpp` are only
their pybind11 bindings. The split is worth something only while the core
needs nothing from Python, and nothing in the extension build would notice
the day a core TU picked up a pybind11 include: setuptools hands every TU of
the extension the Python and pybind11 include paths.

So this test compiles the core TUs itself, with setup.py's own flags for the
loaded variant and the same compiler command setuptools uses, but WITHOUT
those include paths, and checks the dependency list besides. It then links
`scripts/core_split/razor_chain_driver.cpp` against them, runs a real razor
row window (committed in tests/fixtures, captured by
`scripts/core_split/capture_window.py --nsegs 12`) through
seg_moments -> assemble_t1 -> t2_rows in C++ alone, and requires every byte
of M0, M1, T1 and the Z rows to equal what the bound kernels return for the
same inputs. Same flags, same sources, so the same bits: a difference means
the extension's core objects and the standalone ones are not the same code.

Linux only: the flags are read from setup.py's Linux branch, and the macOS and
Windows lanes build the extension through their own toolchains.
"""

from __future__ import annotations

import ast
import concurrent.futures
import importlib.util
import os
import pathlib
import shlex
import subprocess
import sys
import sysconfig

import numpy as np
import pytest

from momwire._build_jobs import build_jobs

ROOT = pathlib.Path(__file__).resolve().parent.parent
PKG = ROOT / "src" / "momwire"
SPLIT = ROOT / "scripts" / "core_split"
FIXTURE = ROOT / "tests" / "fixtures" / "razor_window_n12.npz"


def _pragma_free(path: pathlib.Path) -> bool:
    """Whether a fixture deck carries no `CM momwire: <name>` card. The
    razor2p printout driver answers a deck as its text, with no feature
    asked: a deck's pragma is read by an executable's entry (`DeckPragmas`,
    standalone/momwire_razor2p.cpp) and by the launcher's, not by that
    driver, so its test holds a pragma deck
    (tests/fixtures/bs2_buried_cross_reuse_2237, momwire#2237) to the
    launcher through the executables' gates instead (exe_compare.py,
    tests/test_standalone_nopython.py). bs2's driver reads the cards as the
    executable does (`_deck_pragmas.h`), so bs2's test keeps every deck."""
    from momwire import _features

    text = path.read_bytes().decode("latin-1")
    return not _features.deck_pragmas(text)


# `_razor_solve_core.cpp` is the whole-solve prototype's driver of the other
# two, and `_razor_front_core.cpp` its front half (construction, geometry,
# the prepared tables, the port columns); both are compiled and linked here
# so that they, too, stay Python-free.
CORE_SOURCES = (
    "_razor_core.cpp",
    "_razor_t2_core.cpp",
    "_accel_razor_cplx.cpp",
    "_razor_solve_core.cpp",
    # momwire#1971: the fill-pair reuse the solve core calls.
    "_razor_pair_reuse_core.cpp",
    "_pair_reuse_core.cpp",
    "_razor_front_core.cpp",
    "_razor_buried_core.cpp",
    # The exact ring kernel (momwire#1479): razor's plan and correction, and
    # the point moments' Python-free twin of the extension's TU.
    "_razor_exact_core.cpp",
    "_exact_kernel_point_core.cpp",
    # momwire#1454: the k-series' twin, which the correction calls when
    # `exact_kernel_series` is on.
    "_exact_kernel_series_core.cpp",
    # momwire#2494: razor2p's bent-pair correction (`bend_exact_kernel`),
    # which the front's fill calls when the inputs ask for it.
    "_razor_bend_core.cpp",
    # The B-spline basis' exact kernel: the coaxial pair moments and their
    # row windows (momwire#1517 step 0), the extension's 1410 text.
    "_exact_kernel_coaxial_core.cpp",
    # The B-spline kernels (momwire#1517 step 0): the extension's bspline
    # TU's text over `_mw_nd.h`'s arrays.
    "_bspline_core.cpp",
    # The sinusoidal basis' point-matched field tensors (momwire#1607 B1):
    # the extension TU's text over `_mw_nd.h`'s arrays.
    "_sinusoidal_core.cpp",
    # The Sinusoidal-Galerkin far fills (momwire#1718 S1): the extension TU's
    # text over `_mw_nd.h`'s arrays, and the complex fill's sweep TU it calls.
    "_sinusoidal_galerkin_core.cpp",
    "_accel_sinusoidal_cplx.cpp",
    # The NEC-4 dialect's junction kernels and solve (momwire#1644), which
    # the front half and the fill call.
    "_sinusoidal_nec4_core.cpp",
    # The sinusoidal front half over the NEC-4.2 build (momwire#1607 B2),
    # linked into `sinusoidal_front_driver.cpp`.
    "_sinusoidal_front_core.cpp",
    # The sinusoidal free-space fill and port solve over it (momwire#1607
    # B3), linked into `sinusoidal_fill_driver.cpp`.
    "_sinusoidal_fill_core.cpp",
    # its `pair_reuse` (momwire#1911): the census, plans and fused reduction
    "_sin_pair_reuse_core.cpp",
    "_sinusoidal_transmitted_core.cpp",
    "_sinusoidal_crossing_core.cpp",
    # The NEC-4.2 run half and the sinusoidal basis' answers to it
    # (momwire#1607 B4a), linked into `nec4_sinusoidal_printout_driver.cpp`.
    "_nec4_run_core.cpp",
    "_sinusoidal_run_core.cpp",
    # The B-spline basis' answers to the same run half (momwire#1607 C1).
    "_bspline_nec4_run_core.cpp",
    # The NEC-5 deck reader (unit 2a): the executable's first step, card text
    # to the parsed deck, linked into `nec5_deck_driver.cpp` below.
    "_nec5_deck_core.cpp",
    # The nec2 / nec4 deck reader (momwire#1607 A1): the NEC-4.2-dialect
    # executables' first step, linked into `nec4_deck_driver.cpp` below.
    "_nec4_deck_core.cpp",
    # The NEC-4.2 seam front over it (momwire#1607 A2), linked into
    # `nec4_seam_driver.cpp`.
    "_nec4_seam_core.cpp",
    # The NEC-4.2 build over it (momwire#1607 A2b), linked into
    # `nec4_build_driver.cpp`.
    "_nec4_build_core.cpp",
    # The NEC-4.2 printout writer (momwire#1607 A3), linked into
    # `nec4_printout_driver.cpp`.
    "_nec4_printout_core.cpp",
    # The seam's structure half (unit 2b): the parsed deck to RazorSolver's
    # arguments, linked into `nec5_razor_driver.cpp` (deck text -> currents);
    # the engine-neutral seam and razor2p's engine over it.
    "_nec5_seam_core.cpp",
    "_nec5_razor_seam_core.cpp",
    # The run half and the printout writer (unit 3a): deck text to the
    # printout's bytes, linked into `nec5_razor_printout_driver.cpp`.
    "_nec5_printout_core.cpp",
    "_nec5_razor_printout_core.cpp",
    # Wire loading (LD 5 / 2 / 3): the vendored xsf's Bessel ratio.
    "_razor_wire_loading_core.cpp",
    # The composing Sommerfeld ground (GN 0 / GN 2): the six-integral
    # kernel, the grid, and the remainder's projection and moments.
    "_somm_kernel_core.cpp",
    "_somm_grid_core.cpp",
    # The teams' CPU counts (the affinity mask; momwire#1952).
    "_cpu_count_core.cpp",
    "_somm_proj_core.cpp",
    "_somm_below_proj_core.cpp",
    "_somm_below_grid_core.cpp",
    "_somm_below_fill_core.cpp",
    # The transmitted table and projection (momwire#1718 S12).
    "_somm_transmitted_core.cpp",
    "_near_interface_core.cpp",
    "_near_interface_eval.cpp",
    # The point-observer twin and the buried near-field readout over it
    # (momwire#1653).
    "_near_interface_point_core.cpp",
    "_near_buried_core.cpp",
    "_razor_crossing_core.cpp",
    # The near-field remainder over a finite ground (S4).
    "_somm_field_core.cpp",
    # The B-spline remainder block's kernel (momwire#1517 step 3).
    "_somm_remainder_core.cpp",
    "_somm_pairs_core.cpp",
    # The remainder's per-pair rule bs2 and razor2p share (momwire#2298).
    "_remainder_graded_core.cpp",
    "_somm_pairs_owned_core.cpp",
    # bs2's NEC-5 seam, front half, fill and run half (momwire#1517 step 1):
    # deck text to printout bytes for the B-spline basis, linked into
    # `nec5_bspline_printout_driver.cpp`.
    "_nec5_bspline_seam_core.cpp",
    "_bspline_front_core.cpp",
    "_bspline_fill_core.cpp",
    # `pair_reuse`'s census, which the fill reads (momwire#2063).
    "_bspline_pair_reuse_core.cpp",
    "_bspline_crossing_core.cpp",
    # `bend_exact_kernel`'s plan, moments and assembly (momwire#2497)
    "_bend_bs2_core.cpp",
    "_nec5_bspline_printout_core.cpp",
)
DECK = ROOT / "tests" / "fixtures" / "razor_front_deck.txt"

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="flags are read from setup.py's Linux branch"
)


def _linux_flags():
    """(compile args, link args, AVX2-only flags) from setup.py, without
    importing it: the `else:` branch of the win32/darwin/else chain."""
    tree = ast.parse((ROOT / "setup.py").read_text())
    compile_args = link_args = avx2_only = None
    for node in tree.body:
        if (
            isinstance(node, ast.If)
            and "win32" in ast.unparse(node.test)
            and isinstance(node.orelse[0], ast.If)
        ):
            for stmt in node.orelse[0].orelse:
                if isinstance(stmt, ast.Assign) and isinstance(
                    stmt.targets[0], ast.Name
                ):
                    if stmt.targets[0].id == "extra_compile_args":
                        compile_args = ast.literal_eval(stmt.value)
                    elif stmt.targets[0].id == "extra_link_args":
                        link_args = ast.literal_eval(stmt.value)
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "_AVX2_ONLY_FLAGS"
        ):
            avx2_only = ast.literal_eval(node.value)
    assert compile_args and link_args and avx2_only, "setup.py's Linux flags moved"
    return compile_args, link_args, avx2_only


def _capture_module():
    spec = importlib.util.spec_from_file_location(
        "core_split_capture_window", SPLIT / "capture_window.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def accel():
    from momwire import _accel

    if _accel.acc is None:
        pytest.skip("no compiled accelerator loaded")
    return _accel.acc


@pytest.fixture(scope="module")
def driver(accel, tmp_path_factory):
    """The chain driver, built from the core TUs alone with the loaded
    variant's flags; and the dependency files the compile wrote.

    The command is the extension build's, as setuptools spells it for a
    Pybind11Extension: CXX, Python's CFLAGS and CCSHARED, pybind11's two
    additions, then setup.py's flags. Only the include paths are missing.
    """
    compile_args, link_args, avx2_only = _linux_flags()
    if accel.__name__.endswith("_sse2"):
        compile_args = [a for a in compile_args if a not in avx2_only]
    cxx = shlex.split(os.environ.get("CXX", "g++"))
    base = [
        *cxx,
        *shlex.split(sysconfig.get_config_var("CFLAGS") or ""),
        *shlex.split(sysconfig.get_config_var("CCSHARED") or ""),
        "-fvisibility=hidden",
        "-g0",
        *compile_args,
        "-I",
        str(PKG),
        "-I",
        str(ROOT / "extern" / "xsf" / "include"),
    ]
    out = tmp_path_factory.mktemp("razor_core")
    drivers = (
        "razor_chain_driver",
        "razor_front_driver",
        "nec5_deck_driver",
        "nec4_deck_driver",
        "nec4_seam_driver",
        "nec4_build_driver",
        "nec4_printout_driver",
        "nec5_razor_driver",
        "nec5_razor_printout_driver",
        "nec5_bspline_printout_driver",
        "exact_kernel_coaxial_driver",
        "bspline_core_driver",
        "sinusoidal_core_driver",
        "sinusoidal_galerkin_far_driver",
        "sinusoidal_front_driver",
        "sinusoidal_fill_driver",
        "nec4_sinusoidal_printout_driver",
        "transmitted_core_driver",
    )
    sources = [PKG / s for s in CORE_SOURCES] + [SPLIT / f"{d}.cpp" for d in drivers]
    objects, deps, cmds = {}, [], []
    for src in sources:
        obj, dep = out / (src.stem + ".o"), out / (src.stem + ".d")
        cmds.append([*base, "-MD", "-MF", str(dep), "-c", str(src), "-o", str(obj)])
        objects[src.stem] = str(obj)
        deps.append(dep)
    # Concurrently, by setup.py's own rule (momwire#1703, `_build_jobs`):
    # MOMWIRE_BUILD_JOBS, else the physical cores capped by available memory.
    # All 61 at once peaked near 20 GB (an -O3 core TU is 330-380 MB) and
    # OOM-killed a 15 GB machine.
    jobs = build_jobs()
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        runs = list(
            pool.map(
                lambda cmd: subprocess.run(cmd, capture_output=True, text=True), cmds
            )
        )
    for cmd, run in zip(cmds, runs, strict=True):
        assert run.returncode == 0, f"{shlex.join(cmd)}\n{run.stderr}"
    core = [objects[pathlib.Path(s).stem] for s in CORE_SOURCES]
    exes = {}
    for d in drivers:
        exes[d] = out / d
        cmd = [*cxx, *core, objects[d], *link_args, "-ldl", "-o", str(exes[d])]
        run = subprocess.run(cmd, capture_output=True, text=True)
        assert run.returncode == 0, f"{shlex.join(cmd)}\n{run.stderr}"
    return exes, deps


def test_the_core_includes_no_python_header(driver):
    """No header the core TUs or the driver pulled in is Python's or
    pybind11's (the compile above had neither include path, so this is
    belt and braces against a system-wide pybind11 install)."""
    _, deps = driver
    seen = " ".join(d.read_text() for d in deps)
    assert "_razor_core.h" in seen, "the dependency files are not what they seem"
    assert "_razor_solve_core.h" in seen, "the solve prototype's core was not built"
    assert "_razor_front_core.h" in seen, "the front half's core was not built"
    assert "_nec5_deck_core.h" in seen, "the deck reader's core was not built"
    assert "_nec4_deck_core.h" in seen, "the nec2 / nec4 reader's core was not built"
    assert "_nec4_seam_core.h" in seen, "the NEC-4.2 seam's core was not built"
    assert "_nec4_build_core.h" in seen, "the NEC-4.2 build's core was not built"
    assert "_nec4_printout_core.h" in seen, "the NEC-4.2 writer's core was not built"
    assert "_nec5_razor_seam_core.h" in seen, "the seam's core was not built"
    assert "_bspline_core.h" in seen, "the B-spline kernels' core was not built"
    assert "_sinusoidal_core.h" in seen, "the sinusoidal kernels' core was not built"
    assert "_sinusoidal_galerkin_core.h" in seen, "the SG far fill's core was not built"
    assert "_sinusoidal_front_core.h" in seen, "the sinusoidal front half was not built"
    assert "_sinusoidal_fill_core.h" in seen, "the sinusoidal fill was not built"
    assert "_nec4_run_core.h" in seen, "the NEC-4.2 run half was not built"
    for marker in ("Python.h", "pybind11", "numpy"):
        assert marker not in seen, f"a core TU includes {marker}"


def test_the_driver_links_no_python(driver):
    exes, _ = driver
    for exe in exes.values():
        libs = subprocess.run(["ldd", str(exe)], capture_output=True, text=True).stdout
        assert "libpython" not in libs, libs


@pytest.mark.parametrize("dialect", ["nec4", "nec2"])
def test_the_nec4_deck_reader_in_cxx_alone_is_pythons(driver, dialect):
    """momwire#1607 A1: the nec2 / nec4 reader, built from the core TUs alone
    (`nec4_deck_driver`), reads every NEC deck in tests/fixtures as
    `momwire.deck.parse(text, dialect)` does, field for field (the
    extension-bound twin of this check is `tests/test_nec4_deck_core.py`).
    Only the three deliberately non-finite / oversized fixtures decline."""
    spec = importlib.util.spec_from_file_location(
        "core_split_nec4_deck_compare", SPLIT / "nec4_deck_compare.py"
    )
    nc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nc)
    decks = [
        p
        for p in sorted((ROOT / "tests" / "fixtures").rglob("*"))
        if p.is_file() and p.suffix in (".nec", ".deck")
    ]
    counts, mismatches = nc.compare(decks, dialect, driver[0]["nec4_deck_driver"])
    assert not mismatches, mismatches[:3]
    assert counts["parsed"] >= 200 and counts["refused"] >= 100, counts
    assert counts["declined"] <= 3, counts


@pytest.mark.parametrize("basis", ["sinusoidal", "bs2"])
def test_the_nec4_seam_in_cxx_alone_is_pythons(driver, basis):
    """momwire#1607 A2: the NEC-4.2 slot's front (`_nec4.render` up to the
    solve), built from the core TUs alone (`nec4_seam_driver`), serves and
    refuses every NEC deck in tests/fixtures as the slot does, the printout's
    view of the cards field for field (the extension-bound twin of this
    check is `tests/test_nec4_seam_core.py`)."""
    spec = importlib.util.spec_from_file_location(
        "core_split_nec4_seam_compare", SPLIT / "nec4_seam_compare.py"
    )
    nc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nc)
    decks = [
        p
        for p in sorted((ROOT / "tests" / "fixtures").rglob("*"))
        if p.is_file() and p.suffix in (".nec", ".deck")
    ]
    counts, mismatches = nc.compare(decks, basis, driver[0]["nec4_seam_driver"])
    assert not mismatches, mismatches[:3]
    assert counts["served"] >= 200 and counts["refused"] >= 100, counts
    assert counts["declined"] <= 3, counts


@pytest.mark.slow  # median over the 5 s default-lane budget at 0.90.0
@pytest.mark.parametrize("basis", ["sinusoidal", "bs2"])
def test_the_nec4_build_in_cxx_alone_is_pythons(driver, basis):
    """momwire#1607 A2b: the NEC-4.2 build (DeckSolver's construction and
    every operating point's solver arguments), built from the core TUs alone
    (`nec4_build_driver`), is the slot's on every NEC deck in tests/fixtures,
    field for field and bit for bit (the extension-bound twin of this check
    is `tests/test_nec4_build_core.py`)."""
    spec = importlib.util.spec_from_file_location(
        "core_split_nec4_build_compare", SPLIT / "nec4_build_compare.py"
    )
    nc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nc)
    decks = [
        p
        for p in sorted((ROOT / "tests" / "fixtures").rglob("*"))
        if p.is_file() and p.suffix in (".nec", ".deck")
    ]
    counts, mismatches = nc.compare(decks, basis, driver[0]["nec4_build_driver"])
    assert not mismatches, mismatches[:3]
    assert counts["built"] >= 200, counts
    assert counts["declined"] <= 3, counts


@pytest.mark.parametrize("basis", ["sinusoidal", "bs2"])
def test_the_nec4_refusal_printouts_in_cxx_alone_are_the_slots(driver, basis):
    """momwire#1607 A3: every fixture deck the NEC-4.2 slot refuses before a
    solve prints, from the core TUs alone (`nec4_printout_driver`: the C++
    reader, seam, build and writer), the text `_nec4.render` writes."""
    from momwire.dropin.nec5 import _nec4, _printout

    version = _printout._stamp_field(_printout._momwire_version()) or "unknown"
    variant = _printout._stamp_field(_printout._accelerator_variant()) or "none"
    marker = _printout._overlay_marker(version) or "-"
    decks = [
        p
        for p in sorted((ROOT / "tests" / "fixtures").rglob("*"))
        if p.is_file() and p.suffix in (".nec", ".deck")
    ]
    run = subprocess.run(
        [
            str(driver[0]["nec4_printout_driver"]),
            basis,
            version,
            variant,
            marker,
            *map(str, decks),
        ],
        capture_output=True,
        check=True,
    )
    dumps: dict[str, str] = {}
    current = None
    for line in run.stdout.decode("utf-8").splitlines(keepends=True):
        if line.startswith("== "):
            current = line[3:].rstrip("\n")
            dumps[current] = ""
        else:
            dumps[current] += line
    refused = 0
    for path in decks:
        cxx = dumps[str(path)]
        if cxx == "? solve\n":
            continue
        refused += 1
        python = _nec4.render(path.read_bytes().decode("latin-1"), basis=basis)
        assert cxx == python, path
    assert refused >= 150, refused


def test_the_sinusoidal_front_in_cxx_alone_is_pythons(driver):
    """momwire#1607 B2: the sinusoidal front half (constants, junctions,
    `_build_geometry`, `_basis_coefs`), built from the core TUs alone
    (`sinusoidal_front_driver`), is `SinusoidalSolver`'s at every operating
    point the NEC-4.2 build makes of every fixture deck, to the bit."""
    spec = importlib.util.spec_from_file_location(
        "core_split_sinusoidal_front_compare", SPLIT / "sinusoidal_front_compare.py"
    )
    nc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nc)
    decks = [
        p
        for p in sorted((ROOT / "tests" / "fixtures" / "eznec_nec42").rglob("*"))
        if p.is_file() and p.suffix in (".nec", ".deck")
    ]
    run = subprocess.run(
        [str(driver[0]["sinusoidal_front_driver"]), *map(str, decks)],
        capture_output=True,
        check=True,
    )
    dumps: dict[str, str] = {}
    current = None
    for line in run.stdout.decode("utf-8").splitlines(keepends=True):
        if line.startswith("== "):
            current = line[3:].rstrip("\n")
            dumps[current] = ""
        else:
            dumps[current] += line
    compared = 0
    for path in decks:
        cxx = dumps[str(path)]
        if nc.classify(cxx) == "declined":
            continue
        diff = nc.dc.first_difference(
            nc.py_front(path.read_bytes().decode("latin-1")), cxx
        )
        assert diff is None, (path, diff)
        compared += 1
    assert compared >= 50, compared


@pytest.mark.slow  # median over the 5 s default-lane budget at 0.84.0
def test_the_sinusoidal_fill_in_cxx_alone_is_pythons(driver):
    """momwire#1607 B3: the sinusoidal free-space fill and port solve (Z,
    the coefficients, Y), built from the core TUs alone
    (`sinusoidal_fill_driver`, on the OpenBLAS builds numpy and SciPy
    bundle), is `SinusoidalSolver.compute_port_solution`'s at every
    operating point the NEC-4.2 build makes of every free-space fixture deck,
    to the bit."""
    spec = importlib.util.spec_from_file_location(
        "core_split_sinusoidal_fill_compare", SPLIT / "sinusoidal_fill_compare.py"
    )
    nc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nc)
    pc = _printout_compare_module()
    if pc.scipy_openblas() is None or pc.numpy_openblas() is None:
        pytest.skip("no bundled OpenBLAS beside SciPy / numpy (not a wheel install)")
    decks = [
        p
        for p in sorted((ROOT / "tests" / "fixtures" / "eznec_nec42").rglob("*"))
        if p.is_file() and p.suffix in (".nec", ".deck")
    ]
    run = subprocess.run(
        [
            str(driver[0]["sinusoidal_fill_driver"]),
            pc.scipy_openblas(),
            pc.numpy_openblas(),
            *map(str, decks),
        ],
        capture_output=True,
        check=True,
        env=dict(os.environ, **_ONE_THREAD),
    )
    dumps: dict[str, str] = {}
    current = None
    for line in run.stdout.decode("utf-8").splitlines(keepends=True):
        if line.startswith("== "):
            current = line[3:].rstrip("\n")
            dumps[current] = ""
        else:
            dumps[current] += line
    compared = 0
    for path in decks:
        cxx = dumps[str(path)]
        if nc.classify(cxx) != "fills":
            continue
        diff = nc.dc.first_difference(
            nc.py_fill(path.read_bytes().decode("latin-1")), cxx
        )
        assert diff is None, (path, diff)
        compared += 1
    assert compared >= 30, compared


@pytest.mark.slow  # median over the 5 s default-lane budget at 0.84.1
def test_the_nec42_sinusoidal_printout_in_cxx_alone_is_pythons(driver):
    """momwire#1607 B4a: deck text to the NEC-4.2 slot's printout for the
    sinusoidal basis, built from the core TUs alone
    (`nec4_sinusoidal_printout_driver`, on the OpenBLAS builds numpy and SciPy
    bundle), is `_nec4.render(text, basis="sinusoidal")`'s on every NEC-4.2
    fixture deck it prints, byte for byte but for the two measured-time
    lines (masked by exact pattern, the same count on both sides)."""
    decks = [
        p
        for p in sorted((ROOT / "tests" / "fixtures" / "eznec_nec42").rglob("*"))
        if p.is_file() and p.suffix in (".nec", ".deck")
    ]
    assert _nec42_sinusoidal_printouts(driver, decks) >= 30


@pytest.mark.slow  # the mixed decks' transmitted tables, filled by both copies
def test_the_mixed_decks_print_as_python_on_the_nec42_sinusoidal(
    driver, monkeypatch, tmp_path
):
    """momwire#1718 S12: wires on both sides of the interface with no
    crossing junction through the point-matched lane in C++ alone -- the
    stitched basis, the two transmitted pair classes over the table
    `_somm_transmitted_core` fills, the class blocks -- byte for byte as
    `_nec4.render(text, basis="sinusoidal")` prints them, two radii included
    (each observer's own, census 11-15: below).

    m8 asks a near field over its buried wire, which Python serves through
    the buried composition since momwire#1659 and this copy does not carry,
    so m8 DECLINES; the same deck without its NE card keeps the pattern path
    under the byte gate."""
    monkeypatch.setenv("MOMWIRE_BELOW_ANCHORS", "off")
    mixed = ROOT / "tests" / "fixtures" / "transmitted_mixed"
    with_near = mixed / "m8_pattern.nec"
    without_near = tmp_path / "m8_pattern_no_ne.nec"
    lines = with_near.read_bytes().decode("latin-1").splitlines(keepends=True)
    without_near.write_bytes(
        "".join(ln for ln in lines if not ln.startswith("NE")).encode("latin-1")
    )
    decks = [d for d in sorted(mixed.glob("*.nec")) if d != with_near] + [
        without_near,
        ROOT
        / "tests"
        / "fixtures"
        / "eznec_nec42"
        / "probes"
        / "p9_above_and_buried_gn2.nec",
    ]
    assert _nec42_sinusoidal_printouts(driver, decks) == len(decks)
    assert _nec42_sinusoidal_printouts(driver, [with_near]) == 0


MIXED_RADII_DECKS = [
    ROOT / "tests" / "fixtures" / rel
    for rel in (
        "transmitted_mixed/m3_two_radii.nec",
        "transmitted_store/m3_plus_short_vertical.nec",
        "sinusoidal_mixed_radii/four_radii_two_sides.nec",
    )
]


# ~20 s on Haswell (three mixed decks' transmitted tables, filled by both
# copies), as its sibling above
@pytest.mark.slow
def test_a_mixed_deck_with_several_radii_prints_as_python_on_the_nec42_sinusoidal(
    driver, monkeypatch
):
    """Census 11-15: the nec42-sinusoidal exe declined "a mixed deck with
    several radii" on the two fixtures Python serves. Python's class blocks
    (`_class_bands`) read each OBSERVER's radius: the complex twin below the
    interface takes it per row, and the reduced kernel above, one scalar per
    call, is called once per constant-radius run of the band
    (`_radius_runs`). The C++ class kernels do the same, byte for byte as
    `_nec4.render(text, basis="sinusoidal")` prints them -- the two census
    fixtures (one radius per side) and a synthetic deck with two radii on
    each side, so that both classes walk several runs."""
    monkeypatch.setenv("MOMWIRE_BELOW_ANCHORS", "off")
    assert _nec42_sinusoidal_printouts(driver, MIXED_RADII_DECKS) == 3


def _nec42_sinusoidal_printouts(driver, decks, basis="sinusoidal") -> int:
    """How many of `decks` `nec4_sinusoidal_printout_driver` prints, each
    checked against `_nec4.render(text, basis=basis)` byte for byte but for
    the two measured-time lines."""
    spec = importlib.util.spec_from_file_location(
        "core_split_nec4_run_compare", SPLIT / "nec4_run_compare.py"
    )
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)
    pc = _printout_compare_module()
    if pc.scipy_openblas() is None or pc.numpy_openblas() is None:
        pytest.skip("no bundled OpenBLAS beside SciPy / numpy (not a wheel install)")
    version, variant, marker = rc.pc.stamp()
    run = subprocess.run(
        [
            str(driver[0]["nec4_sinusoidal_printout_driver"]),
            pc.scipy_openblas(),
            pc.numpy_openblas(),
            version,
            variant,
            marker or "-",
            *map(str, decks),
        ],
        capture_output=True,
        check=True,
        env=dict(os.environ, **_ONE_THREAD),
    )
    blob = run.stdout
    answers: dict[str, tuple[bool, str]] = {}
    pos = 0
    while pos < len(blob):
        head_end = blob.index(b"\n", pos)
        path = blob[pos + 3 : head_end].decode("utf-8")
        line_end = blob.index(b"\n", head_end + 1)
        word, arg = blob[head_end + 1 : line_end].split(b" ", 1)
        if word == b"printed":
            n = int(arg)
            answers[path] = (
                True,
                blob[line_end + 1 : line_end + 1 + n].decode("utf-8"),
            )
            pos = line_end + 1 + n
        else:
            answers[path] = (False, bytes.fromhex(arg.decode()).decode("utf-8"))
            pos = line_end + 1
    printed = 0
    with _one_thread():
        for path in decks:
            ok, text = answers[str(path)]
            if not ok:
                continue
            a, na = rc.mask(rc.py_printout(path.read_bytes().decode("latin-1"), basis))
            b, nb = rc.mask(text)
            assert (rc.first_difference(a, b), na) == (None, nb), path
            printed += 1
    return printed


_SIN_KERNELS = (
    "sinusoidal_field_tensor",
    "sinusoidal_field_tensor_refl",
    "sinusoidal_field_tensor_ek",
    "sinusoidal_field_tensor_ek_refl",
    "sinusoidal_field_tensor_cplx",
)


def _sin_spec(value, tmp_path, name: str) -> str:
    """One recorded argument in `sinusoidal_core_driver`'s call syntax."""
    import struct

    def bits(x: float) -> str:
        return struct.pack(">d", float(x)).hex()

    if isinstance(value, np.ndarray):
        kind = {np.dtype(np.float64): "A", np.dtype(np.int8): "I"}[value.dtype]
        np.ascontiguousarray(value).tofile(tmp_path / name)
        return f"{kind}:{name}:" + "x".join(str(d) for d in value.shape)
    if isinstance(value, (bool, np.bool_)):
        return f"B:{int(value)}"
    if isinstance(value, complex):
        return f"Z:{bits(value.real)}:{bits(value.imag)}"
    if isinstance(value, float):
        return f"D:{bits(value)}"
    raise TypeError(f"no driver spelling for {type(value).__name__}")


def test_the_sinusoidal_kernels_in_cxx_alone_are_the_extensions(
    driver, tmp_path, monkeypatch
):
    """momwire#1607 B1: the point-matched field tensors, built from the core
    TUs alone (`sinusoidal_core_driver`, the default host: memory from `new`,
    no GIL), return the extension's bytes on every call real solves make:
    free space and a PEC image (the plain tensor), the reflection-coefficient
    ground (`_refl`), the extended kernel (`_ek`, `_ek_refl`) and a buried
    wire at a complex wavenumber (`_cplx`, the literal and the folded third
    shape). Each call is recorded from the extension and replayed through
    the core with the same arguments."""
    import warnings

    from momwire import sinusoidal as sm

    real = sm._acc
    calls = []

    class Recording:
        def __getattr__(self, name):
            fn = getattr(real, name)
            if name not in _SIN_KERNELS:
                return fn

            def call(*args):
                # Copies, taken at the call: the solver works in place on what
                # it is handed back (the image subtraction folds into it).
                kept = tuple(
                    np.array(a, copy=True) if isinstance(a, np.ndarray) else a
                    for a in args
                )
                out = fn(*args)
                calls.append((name, kept, tuple(np.array(o, copy=True) for o in out)))
                return out

            return call

    monkeypatch.setattr(sm, "_acc", Recording())
    dipole = [np.array([[0.0, 0.0, -0.25], [0.0, 0.0, 0.25]])]
    raised = [np.array([[0.0, 0.0, 0.1], [0.0, 0.3, 0.6]])]
    buried = [np.array([[0.0, 0.0, -1.0], [0.2, 0.0, -0.5]])]
    soil = dict(ground_z=0.0, ground_eps=(13.0, 0.005))
    cases = [
        (dipole, 1.0, {}),
        (dipole, 1.0, {"extended_kernel": True}),
        (raised, 1.0, {"ground_z": 0.0}),
        (raised, 1.0, soil),
        (raised, 1.0, {**soil, "extended_kernel": True}),
        (buried, 1.0, {**soil, "ground_model": "sommerfeld"}),
        (buried, 1e5, {**soil, "ground_model": "sommerfeld"}),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for wires, wavelength, kw in cases:
            sm.SinusoidalSolver(
                wires=wires,
                n_per_edge_per_wire=[[11]],
                feeds=[(0, 0.25, 1.0)],
                wavelength=wavelength,
                wire_radius=0.001,
                **kw,
            ).compute_port_solution()
    assert {name for name, _a, _o in calls} == set(_SIN_KERNELS), calls
    folded = [a[10] for name, a, _o in calls if name == "sinusoidal_field_tensor_cplx"]
    assert True in folded and False in folded, folded
    lines = []
    for c, (name, args, _out) in enumerate(calls):
        specs = []
        for j, value in enumerate(args):
            if (
                j == len(args) - 1
                and isinstance(value, int)
                and not isinstance(value, bool)
            ):
                specs.append("U:0")  # the cancel flag: no cancellation in the replay
            else:
                specs.append(_sin_spec(value, tmp_path, f"c{c}_a{j}.bin"))
        lines.append(f"{name} c{c} " + " ".join(specs))
    (tmp_path / "calls.txt").write_text("\n".join(lines) + "\n")
    run = subprocess.run(
        [str(driver[0]["sinusoidal_core_driver"]), str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    for c, (name, _args, out) in enumerate(calls):
        for t in range(3):
            got = (tmp_path / f"c{c}_{t}.bin").read_bytes()
            want = np.ascontiguousarray(out[t]).tobytes()
            assert got == want, (name, c, t)


_SG_FAR_FILLS = (
    "sinusoidal_galerkin_far_fill",
    "sinusoidal_galerkin_far_fill_ek",
    "sinusoidal_galerkin_far_fill_cplx",
)


def _sg_spec(value, tmp_path, name: str) -> str:
    """One recorded argument in `sinusoidal_galerkin_far_driver`'s syntax."""
    import struct

    def bits(x: float) -> str:
        return struct.pack(">d", float(x)).hex()

    if isinstance(value, np.ndarray):
        kind = {
            np.dtype(np.float64): "A",
            np.dtype(np.int64): "L",
            np.dtype(np.complex128): "W",
        }[value.dtype]
        np.ascontiguousarray(value).tofile(tmp_path / name)
        return f"{kind}:{name}:" + "x".join(str(d) for d in value.shape)
    if isinstance(value, (bool, np.bool_)):
        return f"B:{int(value)}"
    if isinstance(value, complex):
        return f"Z:{bits(value.real)}:{bits(value.imag)}"
    if isinstance(value, float):
        return f"D:{bits(value)}"
    raise TypeError(f"no driver spelling for {type(value).__name__}")


def test_the_sg_far_fills_in_cxx_alone_are_the_extensions(
    driver, tmp_path, monkeypatch
):
    """momwire#1718 S1: the Sinusoidal-Galerkin far fills, built from the
    core TUs alone (`sinusoidal_galerkin_far_driver`, the default host: memory
    from `new`, no GIL), return the extension's bytes on every call the
    direct fill's real solves make: free space with the staged real body and
    with the reference one, the extended kernel (`_ek`), a PEC image folded
    onto the free-space block (`out`, scale -1, both kernels), the
    reflection-coefficient and Sommerfeld grounds' plain blocks, and a buried
    wire at a complex wavenumber (`_cplx`). On top of those, every recorded
    call is replayed through the extension once more with a general complex
    fold scale (and the complex fill's reference body), so the fold's complex
    arm and `reference=True` on `_cplx` are held too."""
    import warnings

    import momwire._accel as _accel
    from momwire import sinusoidal_galerkin as sg

    if not (sg._HAVE_GALERKIN_FAR_FILL_EK and sg._HAVE_GALERKIN_FAR_FILL_CPLX):
        pytest.skip("no compiled Galerkin far fills in this build")
    acc = _accel.acc
    real = {name: getattr(acc, name) for name in _SG_FAR_FILLS}
    calls = []

    def spy(name):
        def call(*args, **kw):
            # Copies, taken at the call: a fold writes into `out`, and the
            # solver works in place on what it is handed back.
            kept = tuple(
                np.array(a, copy=True) if isinstance(a, np.ndarray) else a for a in args
            )
            out0 = kw.get("out")
            out0 = None if out0 is None else tuple(np.array(o, copy=True) for o in out0)
            res = real[name](*args, **kw)
            calls.append(
                (
                    name,
                    kept,
                    out0,
                    kw.get("scale", 1 + 0j),
                    bool(kw.get("reference", False)),
                    tuple(np.array(o, copy=True) for o in res),
                )
            )
            return res

        return call

    for name in _SG_FAR_FILLS:
        monkeypatch.setattr(acc, name, spy(name))
    c0 = 299792458.0
    wl = c0 / 7e6 / 2.5
    dipole = [np.array([(0.0, 0.0, -2.0), (0.0, 0.0, 2.0)])]
    raised = [np.array([(-2.0, 0.0, 3.0), (2.0, 0.0, 3.5)])]
    buried = [np.array([(-2.0, 0.0, -0.5), (2.0, 0.0, -0.5)])]
    soil = dict(ground_z=0.0, ground_eps=(13.0, 0.005))
    somm = {**soil, "ground_model": "sommerfeld"}
    cases = [
        (dipole, {}, True),
        (dipole, {}, False),
        (dipole, {"extended_kernel": True}, True),
        (raised, {"ground_z": 0.0}, True),
        (raised, {"ground_z": 0.0, "extended_kernel": True}, True),
        (raised, soil, True),
        (raised, somm, True),
        (buried, somm, True),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for wires, kw, staged in cases:
            monkeypatch.setattr(sg, "_SG_REAL_STAGED", staged)
            sg.SinusoidalGalerkinSolver(
                wires=wires,
                n_per_edge_per_wire=[[15]],
                feeds=[(0, 2.0, 1.0)],
                wavelength=wl,
                wire_radius=1e-3,
                fill="direct",
                **kw,
            ).compute_port_solution()
    monkeypatch.undo()
    seen = {(name, out0 is not None, ref) for name, _a, out0, _s, ref, _o in calls}
    for want in (
        ("sinusoidal_galerkin_far_fill", False, False),
        ("sinusoidal_galerkin_far_fill", False, True),
        ("sinusoidal_galerkin_far_fill", True, False),
        ("sinusoidal_galerkin_far_fill_ek", False, False),
        ("sinusoidal_galerkin_far_fill_ek", True, False),
        ("sinusoidal_galerkin_far_fill_cplx", False, False),
    ):
        assert want in seen, (want, seen)
    # The general complex fold and the complex fill's reference body, through
    # the extension, on the recorded arguments.
    rng = np.random.default_rng(1718)
    extra = []
    for name, args, _out0, _scale, _ref, out in calls:
        dst = tuple(
            rng.standard_normal(o.shape) + 1j * rng.standard_normal(o.shape)
            for o in out
        )
        kw = {"out": tuple(d.copy() for d in dst), "scale": 0.3 - 0.7j}
        if name == "sinusoidal_galerkin_far_fill_cplx":
            kw["reference"] = True
        res = real[name](*args, **kw)
        extra.append((name, args, dst, kw["scale"], kw.get("reference", False), res))
    calls += extra
    lines = []
    for c, (name, args, out0, scale, ref, _out) in enumerate(calls):
        specs = []
        for j, value in enumerate(args):
            if (
                j == len(args) - 1
                and isinstance(value, int)
                and not isinstance(value, bool)
            ):
                specs.append("U:0")  # the cancel flag: no cancellation in the replay
            else:
                specs.append(_sg_spec(value, tmp_path, f"c{c}_a{j}.bin"))
        if out0 is None:
            specs.append("N")
        else:
            files = []
            for t, o in enumerate(out0):
                np.ascontiguousarray(o).tofile(tmp_path / f"c{c}_f{t}.bin")
                files.append(f"c{c}_f{t}.bin")
            shape = "x".join(str(d) for d in out0[0].shape)
            specs.append("F:" + ":".join(files) + ":" + shape)
            specs.append(_sg_spec(complex(scale), tmp_path, ""))
        if name != "sinusoidal_galerkin_far_fill_ek":
            specs.append(f"B:{int(ref)}")
        lines.append(f"{name} c{c} " + " ".join(specs))
    (tmp_path / "calls.txt").write_text("\n".join(lines) + "\n")
    run = subprocess.run(
        [str(driver[0]["sinusoidal_galerkin_far_driver"]), str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    for c, (name, _args, out0, _s, ref, out) in enumerate(calls):
        for t in range(3):
            got = (tmp_path / f"c{c}_{t}.bin").read_bytes()
            want = np.ascontiguousarray(out[t]).tobytes()
            assert got == want, (name, c, t, out0 is not None, ref)


@pytest.mark.parametrize("prefix", ["", "ek_"], ids=["reduced", "extended_kernel"])
def test_the_cxx_chain_is_the_python_chain_bit_for_bit(driver, accel, prefix, tmp_path):
    exe = driver[0]["razor_chain_driver"]
    cap = _capture_module()
    w = np.load(FIXTURE)
    ek = w[prefix + "sm_group_i"].size > 0
    assert ek == (prefix == "ek_"), "the fixture's windows are not the ones named"
    M0, M1, T1, rows = cap.python_chain(accel, w, prefix)
    cap.write_driver_inputs(tmp_path, w, prefix)
    run = subprocess.run([str(exe), str(tmp_path)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr

    for name, ref, order in (
        ("M0", M0, "C"),
        ("M1", M1, "C"),
        ("t1", T1, "C"),
        ("rows", rows, "F"),  # Z's own layout, column-major
    ):
        assert ref.size > 0
        mine = (tmp_path / f"drv_{name}.bin").read_bytes()
        assert mine == np.ravel(ref, order=order).tobytes(), (
            f"{name}: the C++ chain and the Python chain disagree"
        )


# --- geometry -> currents, no Python -------------------------------------


def _scipy_openblas():
    """SciPy's bundled OpenBLAS: the library whose zgetrf/zgetrs the Python
    route reaches (`cython_lapack`)."""
    import glob

    import scipy

    found = sorted(
        glob.glob(
            str(
                pathlib.Path(scipy.__file__).parent.parent / "scipy.libs" / "*openblas*"
            )
        )
    )
    if not found:
        pytest.skip("no bundled OpenBLAS beside SciPy (not a wheel install)")
    return found[0]


# One BLAS / OpenMP thread on both sides of a byte comparison. OpenBLAS's LU
# is deterministic at a given thread count but not ACROSS thread counts once
# the matrix is big enough to thread (measured: a 104-unknown deck gives
# other bits at 1 and 16 threads, the same on the Python route and in the
# driver), and the driver inherits the ENVIRONMENT while the in-process
# library was sized when it loaded -- which can disagree, because a test
# module may export a width at import (tests/test_momwire.py exports 8).
_ONE_THREAD = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}


def _one_thread():
    from threadpoolctl import threadpool_limits

    return threadpool_limits(limits=1)


@pytest.fixture(autouse=True)
def _one_blas_thread_everywhere(monkeypatch):
    """Every byte comparison here at one thread on BOTH sides: the driver's
    environment (it inherits ours, and tests/test_momwire.py exports a width of
    8 when it is collected) and this process's library."""
    for k, v in _ONE_THREAD.items():
        monkeypatch.setenv(k, v)
    with _one_thread():
        yield


def _read_deck(path):
    """The fixture deck as RazorSolver's keyword arguments (razor2p)."""
    kw = dict(
        wires=[],
        n_per_edge_per_wire=[],
        feeds=[],
        node_gaps=[],
        nec5_quadrature=True,
        extended_kernel=False,
        exact_kernel="auto",
    )
    for line in path.read_text().splitlines():
        line = line.split("#")[0].split()
        if not line:
            continue
        key, rest = line[0], line[1:]
        if key == "wavelength":
            kw["wavelength"] = float(rest[0])
        elif key == "radius":
            r = [float(v) for v in rest]
            kw["wire_radius"] = r[0] if len(r) == 1 else r
        elif key == "ground":
            kw["ground_z"] = float(rest[0])
        elif key == "ek":
            kw["extended_kernel"] = rest[0] != "0"
        elif key == "exact":
            kw["exact_kernel"] = {"auto": "auto", "on": True}.get(rest[0], False)
        elif key == "wire":
            cut = rest.index(":")
            kw["n_per_edge_per_wire"].append([int(c) for c in rest[:cut]])
            xyz = [float(v) for v in rest[cut + 1 :]]
            kw["wires"].append([tuple(xyz[i : i + 3]) for i in range(0, len(xyz), 3)])
        elif key == "feed":
            arc = None if rest[1] == "mid" else float(rest[1])
            kw["feeds"].append(
                (int(rest[0]), arc, complex(float(rest[2]), float(rest[3])))
            )
        elif key == "gap":
            kw["node_gaps"].append(
                (int(rest[0]), rest[1], complex(float(rest[2]), float(rest[3])))
            )
    return kw


def test_geometry_to_currents_in_cxx_alone_is_the_python_route(driver, tmp_path):
    """The front half, the fill and the LU, from a deck file, in a process
    with no Python: Z and the coefficients are the Python route's bytes."""
    from scipy.linalg import cython_blas, cython_lapack

    from momwire import RazorSolver, razor

    lib = _scipy_openblas()
    # The library the driver loads IS the one the Python route calls: SciPy's
    # cython_blas / cython_lapack (whose capsules the binding reads) resolve
    # their BLAS and LAPACK against it.
    for module in (cython_blas, cython_lapack):
        deps = subprocess.run(["ldd", module.__file__], capture_output=True, text=True)
        assert os.path.realpath(lib) in {
            os.path.realpath(w)
            for w in deps.stdout.split()
            if w.startswith("/") and "openblas" in w
        }, deps.stdout

    run = subprocess.run(
        [str(driver[0]["razor_front_driver"]), str(DECK), lib, str(tmp_path)],
        capture_output=True,
        text=True,
        env=dict(os.environ, **_ONE_THREAD),
    )
    assert run.returncode == 0, run.stderr
    meta = (tmp_path / "front_meta.txt").read_text().split()
    assert meta[0].isdigit(), f"the driver did not solve: {meta}"
    n, m, info = (int(v) for v in meta)
    assert info == 0

    seen = {}
    orig = razor._bspline._lu_solve

    def lu(Z, rhs, **k):
        seen["Z"] = np.array(Z, order="F", copy=True)
        return orig(Z, rhs, **k)

    razor._bspline._lu_solve = lu
    saved = razor._RAZOR_CXX
    razor._RAZOR_CXX = False
    try:
        with _one_thread():
            sol = RazorSolver(**_read_deck(DECK)).compute_port_solution()
    finally:
        razor._bspline._lu_solve = orig
        razor._RAZOR_CXX = saved
    assert sol.coeffs.shape == (n, m) and m == 3
    assert (tmp_path / "front_Z.bin").read_bytes() == np.ravel(
        seen["Z"], order="F"
    ).tobytes()
    assert (tmp_path / "front_X.bin").read_bytes() == np.ravel(
        sol.coeffs, order="F"
    ).tobytes()


# --- deck text -> the parsed deck, no Python --------------------------------


def _deck_compare_module():
    spec = importlib.util.spec_from_file_location(
        "core_split_deck_compare", SPLIT / "deck_compare.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_deck_reader_in_cxx_alone_is_the_python_reader(driver):
    """Every NEC deck in tests/fixtures through the reader in a process with
    no Python: the parse and the seam's front (NX structures, XQ runs, the
    refusal it prints) are the Python reader's, field for field."""
    dc = _deck_compare_module()
    decks = [
        p
        for p in sorted((ROOT / "tests" / "fixtures").rglob("*"))
        if p.is_file() and p.suffix in (".nec", ".deck")
    ]
    assert len(decks) >= 250
    run = subprocess.run(
        [str(driver[0]["nec5_deck_driver"]), *map(str, decks)],
        capture_output=True,
    )
    assert run.returncode == 0, run.stderr
    chunks = run.stdout.decode("ascii").split("== ")[1:]
    assert len(chunks) == len(decks)
    outcomes = set()
    for path, chunk in zip(decks, chunks, strict=True):
        name, body = chunk.split("\n", 1)
        assert name == str(path)
        parse, stream = body.split("--\n", 1)
        text = path.read_bytes().decode("latin-1")
        ref = dc.py_parse(text)
        assert dc.first_difference(ref, parse) is None, (
            f"{path}: {dc.first_difference(ref, parse)}"
        )
        ref = dc.py_stream(text)
        assert dc.first_difference(ref, stream) is None, (
            f"{path}: {dc.first_difference(ref, stream)}"
        )
        outcomes.add("refused" if parse.startswith("parse !") else "parsed")
    assert outcomes == {"parsed", "refused"}


# --- deck text -> currents, no Python ----------------------------------------


def _seam_compare_module():
    spec = importlib.util.spec_from_file_location(
        "core_split_seam_compare", SPLIT / "seam_compare.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Default-lane budget is 5 s; CI median 34 s (momwire 0.82.0 release prep).
@pytest.mark.slow
def test_deck_text_to_currents_in_cxx_alone_is_the_python_seam(driver, tmp_path):
    """Every NEC deck in tests/fixtures through the reader, the seam's
    structure half, the front half, the fill and the LU, in a process with no
    Python: each deck the C++ path answers is answered as the Python seam
    answers it -- the same route, the same refusal sentence or exception, the
    same number of preparations, and every solved coefficient the same bytes
    (both sides on one BLAS thread: `_ONE_THREAD`). A deck it declines is
    counted, never compared."""
    sc = _seam_compare_module()
    lib = _scipy_openblas()
    decks = [
        p
        for p in sorted((ROOT / "tests" / "fixtures").rglob("*"))
        if p.is_file() and p.suffix in (".nec", ".deck")
    ]
    run = subprocess.run(
        [str(driver[0]["nec5_razor_driver"]), lib, str(tmp_path), *map(str, decks)],
        capture_output=True,
        env=dict(os.environ, **_ONE_THREAD),
    )
    assert run.returncode == 0, run.stderr
    chunks = run.stdout.decode("ascii").split("== ")[1:]
    assert len(chunks) == len(decks)
    routes = {}
    for i, (path, chunk) in enumerate(zip(decks, chunks, strict=True)):
        lines = chunk.splitlines()
        assert lines[0] == str(path)
        route = lines[1].split(" ", 1)[1]
        kind = lines[2].split(" ", 1)[1] if " " in lines[2] else ""
        message = bytes.fromhex(lines[3].split(" ", 1)[1] if " " in lines[3] else "")
        prepared = [line.split() for line in lines[4:]]
        routes[route] = routes.get(route, 0) + 1
        if route == "declined":
            continue
        with _one_thread():
            py = sc.python_seam(path.read_bytes().decode("latin-1"))
        if py["outcome"] == "printout-raised":
            # Python raised WRITING a printout (the echo's own card read),
            # after the preparations it had reached: the seam's answer is
            # "served", those preparations a prefix of the C++ seam's, and
            # the frame is the printout test's to compare (below).
            py = dict(py, outcome="served", error_kind="", message="")
            prepared = prepared[: len(py["prepared"])]
        assert (route, kind, message.decode("utf-8")) == (
            py["outcome"],
            py["error_kind"],
            py["message"],
        ), path
        assert len(prepared) == len(py["prepared"]), path
        for k, (row, ref) in enumerate(zip(prepared, py["prepared"], strict=True)):
            n, m, info = int(row[2]), int(row[3]), int(row[4])
            assert info == 0 and ref["X"].shape == (n, m), path
            x = (tmp_path / f"{i}_{k}_X.bin").read_bytes()
            assert x == np.ravel(ref["X"], order="F").tobytes(), path
    # Not vacuous: the C++ path answers decks of every kind it covers.
    assert routes.get("served", 0) >= 20 and routes.get("refused", 0) >= 5, routes


# --- deck text -> the printout, no Python ------------------------------------


def _printout_compare_module():
    spec = importlib.util.spec_from_file_location(
        "core_split_printout_compare", SPLIT / "printout_compare.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PRINTOUT_DECKS = ROOT / "tests" / "fixtures" / "razor_printout_3a"
LD_DECKS = ROOT / "tests" / "fixtures" / "razor_printout_ld"
RP_DECKS = ROOT / "tests" / "fixtures" / "razor_printout_rp"
NE_DECKS = ROOT / "tests" / "fixtures" / "razor_printout_ne"
WL_DECKS = ROOT / "tests" / "fixtures" / "razor_printout_wl"
SOMM_DECKS = ROOT / "tests" / "fixtures" / "razor_printout_somm"
NET_DECKS = ROOT / "tests" / "fixtures" / "razor_printout_net"
EK_DECKS = ROOT / "tests" / "fixtures" / "razor_printout_ek"


# Default-lane budget is 5 s; CI median 24 s (momwire 0.82.0 release prep).
@pytest.mark.slow
def test_deck_text_to_printout_in_cxx_alone_is_the_launchers(driver, tmp_path):
    """Every NEC deck in tests/fixtures through the whole chain -- the
    reader, the seam's structure half, the front half, the fill and the LU,
    the run half and the printout writer -- in a process with no Python:
    every deck the C++ path prints is, byte for byte, the file
    `momwire-nec5-razor2p` writes for it (results, refusals and the
    INTERNAL ERROR frame alike; both sides on one BLAS thread). Below the
    printed digits, every run either side finishes carries the same bytes:
    the solve's Y (`cols.T @ X`, numpy's zgemm / zdotu), the coefficients
    `_finish` reads (`X @ (T @ v_gap)`), and `_port_state`'s four vectors.
    A deck it declines is counted by reason, never compared."""
    pc = _printout_compare_module()
    if pc.scipy_openblas() is None or pc.numpy_openblas() is None:
        pytest.skip("no bundled OpenBLAS beside SciPy / numpy (not a wheel install)")
    decks = [
        p
        for p in sorted((ROOT / "tests" / "fixtures").rglob("*"))
        if p.is_file() and p.suffix in (".nec", ".deck") and _pragma_free(p)
    ]
    saved = {k: os.environ.get(k) for k in _ONE_THREAD}
    os.environ.update(_ONE_THREAD)
    try:
        answers = pc.run_driver(
            driver[0]["nec5_razor_printout_driver"], decks, tmp_path, arrays=True
        )
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    counts, reasons = {}, set()
    with _one_thread():
        for path, ans in zip(decks, answers, strict=True):
            if ans["route"] == "declined":
                reasons.add(ans["reason"])
                continue
            key = ans["seam"] + ("|frame" if ans["raised"] else "")
            counts[key] = counts.get(key, 0) + 1
            py_runs = []
            ref = pc.python_printout(path.read_bytes().decode("latin-1"), runs=py_runs)
            assert ans["printout"] == ref, (
                f"{path}: {pc.first_difference(ref, ans['printout'])}"
            )
            if ans["raised"]:
                continue
            assert len(ans["runs"]) == len(py_runs), path
            for k, (cx, py) in enumerate(zip(ans["runs"], py_runs, strict=True)):
                for name in pc.ARRAYS:
                    mine = np.ascontiguousarray(py[name], dtype=np.complex128)
                    assert cx[name] == mine.tobytes(), f"{path} run {k}: {name}"
                counts["runs"] = counts.get("runs", 0) + 1
                ports = int(round(len(cx["y"]) ** 0.5 / 4))  # 16 bytes a cell
                if ports > 1:
                    counts["multi-port"] = counts.get("multi-port", 0) + 1
    # Not vacuous: results, refusals and the last line of defence all print,
    # and the three run-half declines are reached by name.
    assert counts.get("served", 0) >= 25 and counts.get("refused", 0) >= 50, counts
    # one deck still raises in the echo (`echo_raises_nxq`); the infinite PQ
    # field that did now refuses on the card (`echo_refuses_inf_field`)
    assert counts.get("served|frame", 0) >= 1, counts
    assert counts.get("runs", 0) >= 30 and counts.get("multi-port", 0) >= 5, counts
    # The run half declines nothing by name any more: LD 0 / 1 / 4, RP and
    # NE / NH all print (what is left declines in the seam, before it).
    assert not any(r.endswith("not yet in C++") for r in reasons), reasons
    # momwire#1602: a deck read as a program prints, compared above
    assert "sequence" not in reasons, reasons


SEQUENCE_DECKS = [
    ROOT / "tests" / "fixtures" / "nec5_sequence" / "rp_ne_two_runs.nec",
    ROOT / "tests" / "fixtures" / "nec5_sequence" / "rp_ne_one_xq.nec",
    ROOT / "tests" / "fixtures" / "nec5_sequence" / "fr_after_xq.nec",
    ROOT / "tests" / "fixtures" / "eznec_fr_step_1508" / "p07_two_fr.nec",
    ROOT / "tests" / "fixtures" / "eznec_fr_step_1508" / "p11_ex_change.nec",
    ROOT / "tests" / "fixtures" / "eznec_fr_step_1508" / "p18_two_rp.nec",
    ROOT / "tests" / "fixtures" / "eznec_nec42" / "probes" / "p25_xq_rp_ne_free.nec",
]


@pytest.mark.slow  # median over the 5 s default-lane budget at 0.84.0
def test_the_sequence_decks_print_as_python_does(driver, tmp_path):
    """momwire#1602 / #1590: a deck read as a program (momwire 0.79.2) --
    RP then NE before each XQ of a two-excitation deck (a feed-to-probe
    transfer), RP then NE before one XQ, two RP before one XQ, an FR after
    an XQ, a stepping first run followed by another, a request after a
    no-op XQ -- prints through the C++ core, which declined every one of
    them in 0.80.0, byte for byte as `momwire-nec5-razor2p` writes it."""
    pc = _printout_compare_module()
    if pc.scipy_openblas() is None or pc.numpy_openblas() is None:
        pytest.skip("no bundled OpenBLAS beside SciPy / numpy (not a wheel install)")
    with _one_thread():
        answers = pc.run_driver(
            driver[0]["nec5_razor_printout_driver"], SEQUENCE_DECKS, tmp_path
        )
        for path, ans in zip(SEQUENCE_DECKS, answers, strict=True):
            assert (ans["route"], ans["seam"], ans["raised"]) == (
                "printed",
                "served",
                "",
            ), path
            ref = pc.python_printout(path.read_bytes().decode("latin-1"))
            assert ans["printout"] == ref, (
                f"{path}: {pc.first_difference(ref, ans['printout'])}"
            )


def test_the_printout_decks_take_the_paths_they_name(driver, tmp_path):
    """The committed 3a decks print (none declines), so each path they were
    written for -- a dense node-gap column through zgemm, numpy's zgesv
    under two set currents, a complex EX 4 scale, three complex volts over a
    GD, an NX chain ending on a refusal, a three-run deck sharing one
    preparation, the echo's two raises, two real current sources whose
    `coeffs @ w` cancels to ~1e-17 in one entry (momwire#1563: the no-Python
    exe printed it from another BLAS call) -- is compared above, not
    skipped."""
    pc = _printout_compare_module()
    if pc.scipy_openblas() is None or pc.numpy_openblas() is None:
        pytest.skip("no bundled OpenBLAS beside SciPy / numpy (not a wheel install)")
    decks = sorted(PRINTOUT_DECKS.glob("*.nec"))
    assert len(decks) == 8
    answers = pc.run_driver(driver[0]["nec5_razor_printout_driver"], decks, tmp_path)
    routes = {
        p.stem: (a["route"], a["seam"], a["raised"])
        for p, a in zip(decks, answers, strict=True)
    }
    assert routes == {
        "chain_then_refusal": ("printed", "refused", ""),
        "echo_raises_nxq": ("printed", "served", "DeckError"),
        "echo_refuses_inf_field": ("printed", "refused", ""),
        "multi_run_three_ports": ("printed", "served", ""),
        "node_gap_ex4_complex": ("printed", "served", ""),
        "node_gap_two_sources": ("printed", "served", ""),
        "three_voltages_gd": ("printed", "served", ""),
        "two_current_sources_cancel_1563": ("printed", "served", ""),
    }, routes
    chain = answers[0]["printout"]
    assert chain.count(b"- - - ANTENNA INPUT PARAMETERS - - -") == 2
    assert b"NEC ERROR - this deck carries no FR card" in chain


def test_the_lumped_load_decks_print_their_loads(driver, tmp_path):
    """LD 0 / 1 / 4 print through the C++ run half (`load_impedance`, the
    loads in series inside their ports, the loaded admittance of a
    multi-source drive, the WIRE LOSS watts, the loading table). Each
    committed LD deck prints (none declines) with its loading rows, so each
    path -- a series RLC in the driven segment, parallel traps, a fixed
    reactance under two volts, two loaded current sources, EZNEC's 1e-10 V
    probe at a loaded node -- is compared byte for byte by the test above.
    The all-zero parallel card this set used to carry is refused now, with
    the other refusal decks in `tests/fixtures/ld_parallel_all_zero`."""
    pc = _printout_compare_module()
    if pc.scipy_openblas() is None or pc.numpy_openblas() is None:
        pytest.skip("no bundled OpenBLAS beside SciPy / numpy (not a wheel install)")
    decks = sorted(LD_DECKS.glob("*.nec"))
    assert len(decks) == 5
    answers = pc.run_driver(driver[0]["nec5_razor_printout_driver"], decks, tmp_path)
    for path, ans in zip(decks, answers, strict=True):
        assert (ans["route"], ans["seam"], ans["raised"]) == (
            "printed",
            "served",
            "",
        ), path
        assert b"THIS STRUCTURE IS NOT LOADED" not in ans["printout"], path
        assert ans["printout"] == pc.python_printout(
            path.read_bytes().decode("latin-1")
        ), path


def test_the_pattern_decks_print_their_patterns(driver, tmp_path):
    """RP prints through the C++ run half (razor2p's element moments, the
    moment sums in numpy's einsum order, the PEC image or the image weighted
    by the GD medium's Fresnel coefficients, the hypot gains, the dust floor
    and the polarisation ellipse, the average gain, the range form). Each
    committed RP deck prints (none declines) with its patterns -- a GD
    medium at a range (the LOWER MEDIUM line) with the average gain, rows
    past the horizon over a perfect ground, a whole sphere and a second card
    in free space, a loaded inverted V at a range with negative theta -- and
    is compared byte for byte by the corpus test above.

    The two-card deck is a "sequence" (momwire 0.80.0): its second RP runs
    on the standing solution and NEC-5 (x13) echoes it between the two
    patterns, which the C++ core prints as Python does since momwire#1602
    (it declined it in 0.80.0, momwire#1590)."""
    pc = _printout_compare_module()
    if pc.scipy_openblas() is None or pc.numpy_openblas() is None:
        pytest.skip("no bundled OpenBLAS beside SciPy / numpy (not a wheel install)")
    every = sorted(RP_DECKS.glob("*.nec"))
    assert len(every) == 4
    answers = pc.run_driver(driver[0]["nec5_razor_printout_driver"], every, tmp_path)
    for path, ans in zip(every, answers, strict=True):
        assert (ans["route"], ans["seam"], ans["raised"]) == (
            "printed",
            "served",
            "",
        ), path
        assert b"RADIATION PATTERNS" in ans["printout"], path
        assert ans["printout"] == pc.python_printout(
            path.read_bytes().decode("latin-1")
        ), path


def test_the_near_field_decks_print_their_fields(driver, tmp_path):
    """NE / NH print through the C++ run half over free space and GN 1:
    the grid (rectangular, or spherical with its axes exact), razor2p's
    current resampled eight ways along each edge (numpy's linspace and
    interp), the mixed-potential E (current and node-charge sums) or the H
    curl, the PEC image, the zero floor. Each committed deck prints with its
    table -- a free-space grid, a spherical NH over GN 1 through the horizon
    and the nadir, a near field beside a pattern on a loaded V, two driven
    verticals over GN 1 -- and is compared byte for byte above."""
    pc = _printout_compare_module()
    if pc.scipy_openblas() is None or pc.numpy_openblas() is None:
        pytest.skip("no bundled OpenBLAS beside SciPy / numpy (not a wheel install)")
    decks = sorted(NE_DECKS.glob("*.nec"))
    assert len(decks) == 4
    answers = pc.run_driver(driver[0]["nec5_razor_printout_driver"], decks, tmp_path)
    for path, ans in zip(decks, answers, strict=True):
        assert (ans["route"], ans["seam"], ans["raised"]) == (
            "printed",
            "served",
            "",
        ), path
        assert b"- - - NEAR " in ans["printout"], path
        assert ans["printout"] == pc.python_printout(
            path.read_bytes().decode("latin-1")
        ), path


def test_the_network_decks_print_their_networks(driver, tmp_path):
    """TL / NT print through the C++ run half: the reducer (`flat_network`,
    the chain-matrix TL stamps with glibc's complex sinh / cosh, the NT and
    shunt admittances, the terminations), SciPy's `zgesvx` on the MNA system,
    `reduced_ports`, the multi-source columns through the same reducer, the
    NETWORK DATA tables, the connection points and the gyrator readout.
    Each committed deck prints with its network -- a crossed TL with shunts
    at NEC's zero length, a TL table then an NT table, EZNEC's current source
    (a gyrator on a parked wire), two loaded current sources through lines
    from a parked node, two voltage sources across an NT, an NT with both
    ends on one segment (its four entries summed, and summing to zero:
    momwire#1887), two one-port NTs whose port 2 sits on a parked wire no LD
    pins (those sites held at 0 V, as `_unreached_sites` holds them, rather
    than an MNA row of zeros refused as a singular network) -- and is
    compared byte for byte by the corpus test above."""
    pc = _printout_compare_module()
    if pc.scipy_openblas() is None or pc.numpy_openblas() is None:
        pytest.skip("no bundled OpenBLAS beside SciPy / numpy (not a wheel install)")
    decks = sorted(NET_DECKS.glob("*.nec"))
    assert len(decks) == 8
    answers = pc.run_driver(driver[0]["nec5_razor_printout_driver"], decks, tmp_path)
    for path, ans in zip(decks, answers, strict=True):
        assert (ans["route"], ans["seam"], ans["raised"]) == (
            "printed",
            "served",
            "",
        ), path
        assert b"- - - NETWORK DATA - - -" in ans["printout"], path
        assert ans["printout"] == pc.python_printout(
            path.read_bytes().decode("latin-1")
        ), path


PARKED_ONE_PORT_NTS = NET_DECKS / "net_one_port_nts_on_parked_wire.nec"


@pytest.mark.parametrize(
    ("basis", "exe"),
    [
        ("razor2p", "nec5_razor_printout_driver"),
        ("bs2", "nec5_bspline_printout_driver"),
    ],
)
def test_one_port_nts_on_an_unpinned_parked_wire_print_as_python(
    driver, tmp_path, basis, exe
):
    """EZNEC's parallel load is a one-port NT (Y11 only) whose port 2 sits on
    its parked circuit wire. With no LD pinning those sites, nothing reaches
    them -- no card admittance, no antenna admittance -- so their KCL rows are
    zero. Python holds them at 0 V (`_serve._unreached_sites`) and serves the
    deck; the C++ core stamped them as floating nodes and refused the MNA
    system as singular. Both bases print Python's bytes."""
    pc = _printout_compare_module()
    if pc.scipy_openblas() is None or pc.numpy_openblas() is None:
        pytest.skip("no bundled OpenBLAS beside SciPy / numpy (not a wheel install)")
    with _one_thread():
        (ans,) = pc.run_driver(
            driver[0][exe], [PARKED_ONE_PORT_NTS], tmp_path, basis=basis
        )
        assert (ans["route"], ans["seam"], ans["raised"]) == (
            "printed",
            "served",
            "",
        ), ans.get("reason")
        ref = pc.python_printout(
            PARKED_ONE_PORT_NTS.read_bytes().decode("latin-1"), basis=basis
        )
    assert b"- - - ANTENNA INPUT PARAMETERS - - -" in ref
    assert ans["printout"] == ref, pc.first_difference(ref, ans["printout"])


STAND_OFF_FLOOR = ROOT / "tests" / "fixtures" / "stand_off_floor_865"


def test_the_stand_off_floor_refuses_as_python_does(driver, tmp_path):
    """momwire#865's floor (a bare wire alongside the interface below h = 2a)
    in Python's sentence from bs2's front: the NEC-5 seam refuses it by name
    (`_prepare`'s StandOffFloorError) where it declined it as `low-stand-off`.
    The NEC-4.2 slot's twin deck (`bare_radials_below_floor_nec4.nec`) is
    held to `momwire-nec42`'s bytes by test_standalone_nec42's fixture walk."""
    pc = _printout_compare_module()
    if pc.scipy_openblas() is None or pc.numpy_openblas() is None:
        pytest.skip("no bundled OpenBLAS beside SciPy / numpy (not a wheel install)")
    nec5 = STAND_OFF_FLOOR / "bare_radials_below_floor_nec5.nec"
    with _one_thread():
        (ans,) = pc.run_driver(
            driver[0]["nec5_bspline_printout_driver"], [nec5], tmp_path, basis="bs2"
        )
        ref = pc.python_printout(nec5.read_bytes().decode("latin-1"), basis="bs2")
    assert (ans["route"], ans["seam"], ans["raised"]) == ("printed", "refused", ""), ans
    assert b"NEC ERROR - wire 1 runs at h = 0.900 mm" in ref
    assert ans["printout"] == ref, pc.first_difference(ref, ans["printout"])


SY_DECKS = sorted((ROOT / "tests" / "fixtures" / "sy_refused_by_name").glob("*.nec"))


def test_sy_decks_refuse_by_name_as_python_does(driver, tmp_path):
    """An SY card (4nec2's symbolic variables) is refused by name before its
    fields are converted, by the C++ reader as by `parse_card`: the printout
    names SY rather than NON-NUMERICAL CHARACTER IN FIELD, byte for byte as
    `momwire-nec5-razor2p` writes it."""
    pc = _printout_compare_module()
    if pc.scipy_openblas() is None or pc.numpy_openblas() is None:
        pytest.skip("no bundled OpenBLAS beside SciPy / numpy (not a wheel install)")
    assert len(SY_DECKS) == 2
    answers = pc.run_driver(driver[0]["nec5_razor_printout_driver"], SY_DECKS, tmp_path)
    for path, ans in zip(SY_DECKS, answers, strict=True):
        ref = pc.python_printout(path.read_bytes().decode("latin-1"))
        assert b"NEC ERROR - SY (4nec2 symbolic variables)" in ref, path
        assert ans["printout"] == ref, (
            f"{path}: {pc.first_difference(ref, ans['printout'])}"
        )


def test_an_nt_on_one_segment_prints_as_python_on_the_nec42_sinusoidal(driver):
    """momwire#1887: the NEC-4.2 slot's run half stamps an NT card with both
    ends on one segment as the Python reducer does (all four entries on the
    one node, in `np.add.at`'s order) instead of declining it."""
    decks = sorted(NET_DECKS.glob("net_nt_one_segment*.nec"))
    assert len(decks) == 2
    assert _nec42_sinusoidal_printouts(driver, decks) == 2


BURIED_DECKS = [
    ROOT / "tests" / "fixtures" / rel
    for rel in (
        "eznec_crossing_source_1282/dan_end1.nec",
        "eznec_crossing_source_1282/dan_end1_via6.nec",
        "eznec_crossing_source_1282/dan_seg1end2.nec",
        "eznec_nec42/probes/p9_above_and_buried_gn2.nec",
        "eznec_phantom_1139/ground_rod_efhw_wa7ark.nec",
        "eznec_split_1281/dan_through.nec",
        "eznec_split_1281/thr_n21.nec",
        # the exact ring kernel on the above medium (momwire#1619 stage 1)
        "eznec_exact_buried_1619/fat_hub.nec",
        "eznec_exact_buried_1619/fat_slant.nec",
    )
] + [
    # NX chains of buried structures (momwire#1512): kept out of
    # tests/fixtures, whose every deck the walks above run with the anchors on
    # `auto` -- a chain swept in frequency engages them, and the driver and
    # this process see different histories. Here the tables are exact.
    SPLIT / "nx_decks" / name
    for name in ("ward_many_nx_cut5.nec", "simnec_stream_2281440.nec")
]


# Default-lane budget is 5 s; CI median 11 s (momwire 0.82.0 release prep).
@pytest.mark.slow
def test_the_buried_decks_print_with_their_tables_filled_in_cxx(
    driver, tmp_path, monkeypatch
):
    """A buried deck through the C++ path end to end (momwire#1512 B1-B6, B5):
    the crossing and split seams, the two media's fills, the cross blocks and
    node charges, the below/below table filled in C++ (`_somm_below_fill_core`,
    the integrand `_somm_below_six_inline.h` shared with the extension), and
    the run half's split rows and transmitted far field -- each deck printed,
    none declined, and each printout the launcher's bytes. Exact tables
    (MOMWIRE_BELOW_ANCHORS=off): the anchors' sweep state lives per process,
    and the driver and this process see different histories."""
    pc = _printout_compare_module()
    if pc.scipy_openblas() is None or pc.numpy_openblas() is None:
        pytest.skip("no bundled OpenBLAS beside SciPy / numpy (not a wheel install)")
    monkeypatch.setenv("MOMWIRE_BELOW_ANCHORS", "off")
    answers = pc.run_driver(
        driver[0]["nec5_razor_printout_driver"], BURIED_DECKS, tmp_path
    )
    served = 0
    for path, ans in zip(BURIED_DECKS, answers, strict=True):
        assert ans["route"] == "printed", (path, ans.get("reason"))
        served += ans["seam"] == "served"
        assert ans["printout"] == pc.python_printout(
            path.read_bytes().decode("latin-1")
        ), path
    assert served >= 5


def test_the_sommerfeld_decks_print_refuse_or_decline_by_name(driver, tmp_path):
    """GN 0 / GN 2 through the C++ path (momwire#1479 S3): the composing fill
    -- the C2-weighted image, its scaled charge term and the smooth remainder
    over the grid -- prints served decks byte for byte (an elevated dipole, a
    base-fed vertical's grounded row, a dipole low enough to raise the
    remainder's source order, a two-radius junction under the extended
    kernel); the refusals print too (a near field at a grounded base, a wire
    in the plane, a spherical grid reaching under a GD); a near field over the
    composing ground prints too (S4: `C2 image + remainder` through
    `_somm_field_core`); and a buried radial screen prints its refusal
    (momwire#1512 B1)."""
    pc = _printout_compare_module()
    if pc.scipy_openblas() is None or pc.numpy_openblas() is None:
        pytest.skip("no bundled OpenBLAS beside SciPy / numpy (not a wheel install)")
    decks = sorted(SOMM_DECKS.glob("*.nec"))
    assert len(decks) == 11
    answers = pc.run_driver(driver[0]["nec5_razor_printout_driver"], decks, tmp_path)
    routes = {
        p.stem: (a["route"], a["seam"], a["reason"])
        for p, a in zip(decks, answers, strict=True)
    }
    served = ("printed", "served", "")
    assert routes == {
        "gd_ne_dipole": served,
        "gd_nh_spherical_below": ("printed", "refused", ""),
        "gn0_buried_radial": ("printed", "refused", ""),
        "gn0_inverted_vee_junction": served,
        "gn0_nh_dipole": served,
        "gn0_ne_at_contact": ("printed", "refused", ""),
        "gn0_served_dipole": served,
        "gn2_in_plane_wire": ("printed", "refused", ""),
        "gn2_low_dipole_grazing": served,
        "gn2_near_field": served,
        "gn2_vertical_contact": served,
    }, routes
    for path, ans in zip(decks, answers, strict=True):
        if ans["route"] == "printed":
            assert ans["printout"] == pc.python_printout(
                path.read_bytes().decode("latin-1")
            ), path


def test_the_wire_loading_decks_print_their_loading(driver, tmp_path):
    """WIRE loading prints through the C++ path: LD 5's internal impedance
    (the vendored xsf's `cyl_bessel_ie`, which is scipy.special.ive's own
    code), LD 2 / LD 3's per-metre RLC, the loading stencil added after the
    fill and before the LU, WIRE LOSS (libm's hypot, momwire#1501) and the
    WIRE / PER METER rows. Each committed deck answers as Python does --
    LD 5 on one wire of two, LD 5 and LD 2 on one wire, LD 3 over GN 1, LD 5
    on every wire under two sources with a pattern, LD 2's inductance alone
    beside a lumped load, LD 3's capacitance refused by name, and three
    free-space twins of captured decks with LD 5 on every wire (tag 0) and
    a network (0208's three TLs, 0215's NT pins, 0185's NT gyrator) -- the
    purely imaginary j*omega*mu*sigma whose square root is libm's csqrt
    (numpy's), not CPython's cmath.sqrt."""
    pc = _printout_compare_module()
    if pc.scipy_openblas() is None or pc.numpy_openblas() is None:
        pytest.skip("no bundled OpenBLAS beside SciPy / numpy (not a wheel install)")
    decks = sorted(WL_DECKS.glob("*.nec"))
    assert len(decks) == 9
    answers = pc.run_driver(driver[0]["nec5_razor_printout_driver"], decks, tmp_path)
    for path, ans in zip(decks, answers, strict=True):
        refused = path.stem.endswith("_refused")
        want = ("printed", "refused" if refused else "served", "")
        assert (ans["route"], ans["seam"], ans["raised"]) == want, path
        if not refused:
            assert b"THIS STRUCTURE IS NOT LOADED" not in ans["printout"], path
        assert ans["printout"] == pc.python_printout(
            path.read_bytes().decode("latin-1")
        ), path


def test_the_exact_kernel_decks_print_their_correction(driver, tmp_path):
    """The exact ring kernel (momwire#1433) through the C++ path: "auto"
    engages it on segments under three radii, `build_exact_plan` replays
    `_razor_exact_plan.build_plan` and `add_exact_correction` the
    correction (the point moments are the extension's own inline text), after
    the free block and before the image and the loading. Each committed deck
    prints -- a fat dipole, a fat monopole's grounded base row under its
    image, two lines of two radii (the EK tube per observer), a bent loaded
    wire over a ground (one group per leg), two collinear wires as one group
    -- and a radius step on one line (the two-radius cross jobs after the
    groups, momwire#1438), each compared byte for byte by the corpus test
    above."""
    pc = _printout_compare_module()
    if pc.scipy_openblas() is None or pc.numpy_openblas() is None:
        pytest.skip("no bundled OpenBLAS beside SciPy / numpy (not a wheel install)")
    decks = sorted(EK_DECKS.glob("*.nec"))
    assert len(decks) == 6
    answers = pc.run_driver(driver[0]["nec5_razor_printout_driver"], decks, tmp_path)
    for path, ans in zip(decks, answers, strict=True):
        assert (ans["route"], ans["seam"], ans["raised"]) == (
            "printed",
            "served",
            "",
        ), path
        assert ans["printout"] == pc.python_printout(
            path.read_bytes().decode("latin-1")
        ), path


def test_the_printout_spells_outside_latin1_as_python_does(driver):
    """`write_printout`'s transliteration: every character momwire's own
    sentences carry outside latin-1 (and the two `str.upper` takes a latin-1
    letter to), the em dash's spacing rule, and a character no table names,
    through the C++ writer and through Python's codec, the same bytes."""
    from momwire.dropin.nec5 import _shell

    chars = set()
    for p in (ROOT / "src" / "momwire").rglob("*.py"):
        chars |= {c for c in p.read_text(encoding="utf-8") if ord(c) >= 0x100}
    chars |= {"Μ", "Ÿ", "一"}
    text = "".join(sorted(chars)) + "\na—b a — b —x\n—"
    run = subprocess.run(
        [str(driver[0]["nec5_razor_printout_driver"]), "--transliterate"],
        input=text.encode("utf-8"),
        capture_output=True,
    )
    assert run.returncode == 0, run.stderr
    ref = text.replace("\n", "\r\n").encode("latin-1", errors=_shell._PRINTOUT_ERRORS)
    assert run.stdout == ref


def test_the_printout_cells_are_pythons_format(driver):
    """Every float cell width the writer uses, over the edges (NaN of both
    signs, the infinities, signed zeros, subnormals, three-digit exponents,
    exact ties) and 20,000 random bit patterns: printf in the C locale is
    Python's format, NaN spelled as Python spells it."""
    import struct

    rng = np.random.default_rng(1479)
    values = [
        float("nan"),
        -float("nan"),
        float("inf"),
        -float("inf"),
        0.0,
        -0.0,
        5e-324,
        1e-310,
        1e100,
        -9.99995e99,
        0.125,
        2.5,
        1.000005,
        123456.78905,
        *rng.standard_normal(5000) * 10.0 ** rng.integers(-30, 30, 5000),
    ]
    bits = [struct.unpack("<Q", struct.pack("<d", v))[0] for v in values]
    bits += [int(b) for b in rng.integers(0, 2**63, 15000, dtype=np.int64)]
    run = subprocess.run(
        [str(driver[0]["nec5_razor_printout_driver"]), "--format"],
        input="".join(f"{b:016x}\n" for b in bits).encode(),
        capture_output=True,
    )
    assert run.returncode == 0, run.stderr
    lines = run.stdout.decode().splitlines()
    assert len(lines) == len(bits)
    for b, line in zip(bits, lines, strict=True):
        x = struct.unpack("<d", struct.pack("<Q", b))[0]
        ref = "|".join(
            (
                f"{x:13.5E}",
                f"{x:11.4E}",
                f"{x:12.4E}",
                f"{x:10.3E}",
                f"{x:10.4f}",
                f"{x:7.2f}",
                f"{x:7.3f}",
            )
        )
        assert line == ref, hex(b)


@pytest.mark.parametrize("symmetric", [True, False], ids=["symmetric", "numpy_key"])
def test_the_coaxial_exact_kernel_in_cxx_alone_is_the_extensions(
    driver, accel, symmetric, tmp_path
):
    """The B-spline basis' exact kernel (`_exact_kernel_coaxial_core.h`,
    momwire#1517 step 0) built from the core TUs alone: a graded, mixed-
    direction coaxial group's row windows (the second window over a warm
    cache), every pair's moments by each route, and the ring kernel and its
    split, byte for byte the extension's."""
    from momwire import _exact_kernel as ek

    exe = driver[0]["exact_kernel_coaxial_driver"]
    n, a, nd = 24, 1e-3, 3
    k = 2.0 * np.pi / 10.0
    h = 0.05 * (1.0 + 0.15 * np.arange(n) ** 1.3 / n)
    sgn = np.where(np.arange(n) % 5 == 3, -1.0, 1.0)
    ends = np.concatenate([[0.0], np.cumsum(h)])
    x0 = np.where(sgn > 0, ends[:-1], ends[1:])
    q = 1e-11 * float(np.max(h))
    r0, r1 = 9, n
    xg, wg = ek._gl01(ek._N_GL)
    xs, ws = ek._gl01(ek._N_SPLIT)
    wls = ek._gl01_log(ek._N_SPLIT)
    z = np.concatenate([np.linspace(-0.3, 0.3, 41), [1e-7, 2.5e-3, 5.9e-3, 6.1e-3]])
    for name, v in (
        ("x0", x0),
        ("sgn", sgn),
        ("h", h),
        ("xg", xg),
        ("wg", wg),
        ("xs", xs),
        ("ws", ws),
        ("wls", wls),
        ("z", z),
    ):
        np.ascontiguousarray(v, dtype=np.float64).tofile(tmp_path / f"{name}.bin")
    (tmp_path / "params.txt").write_text(
        f"{a!r} {k!r} {nd} -1 {q!r} {int(symmetric)} 1 {r0} {r1}\n"
    )
    run = subprocess.run([str(exe), str(tmp_path)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr

    rules = accel.ExactKernelRules(xg, wg, xs, ws, wls)
    rows = accel.ExactKernelCoaxialRows(
        x0, sgn, h, a, k, nd, -1, q, symmetric, rules, 1
    )
    first = np.empty((nd, nd, r0, n), dtype=np.complex128)
    second = np.empty((nd, nd, r1 - r0, n), dtype=np.complex128)
    rows.rows(0, r0, first)
    rows.rows(r0, r1, second)
    ref_rows = first.tobytes() + second.tobytes()
    ref_pm = b"".join(
        accel.exact_kernel_pair_moments(
            h[i], h[j], x0[j] - x0[i], sgn[i], sgn[j], a, k, nd, rules, far
        ).tobytes()
        for i in range(n)
        for j in range(n)
        for far in (-1, 0, 1)
    )
    near = z[np.abs(z) < 6.0 * a]
    split_a, split_b = accel.exact_kernel_ring_split(near, a, k)
    for name, ref in (
        ("rows", ref_rows),
        ("pm", ref_pm),
        ("ring", accel.exact_kernel_ring(z, a, k).tobytes()),
        ("split_a", split_a.tobytes()),
        ("split_b", split_b.tobytes()),
    ):
        assert len(ref) > 0
        assert (tmp_path / f"drv_{name}.bin").read_bytes() == ref, name
    counts = (tmp_path / "drv_counts.txt").read_text().split()
    assert counts == [str(rows.evaluated), str(rows.cached)]


def test_the_bspline_kernels_in_cxx_alone_are_the_extensions(driver, accel, tmp_path):
    """The B-spline kernels' core (`_bspline_core.h`, momwire#1517 step 0)
    built from the core TUs alone, on the default host (memory from `new`,
    no GIL): a bent two-wire segment set's off-edge moments, by the lane path
    where this variant builds it and by the per-pair walk, and a uniform
    edge's static table, byte for byte the extension's."""
    exe = driver[0]["bspline_core_driver"]
    a, k, max_d, h, N = 1e-3, 2.0 * np.pi / 7.0, 2, 0.11, 9
    t = np.linspace(0.0, 1.0, 8)[:, None]
    leg1 = np.array([0.0, 0.0, 0.0]) + t * np.array([0.7, 0.0, 0.0])
    leg2 = np.array([0.7, 0.0, 0.0]) + t * np.array([0.3, 0.0, 0.6])
    pts = np.concatenate([leg1, leg2[1:]])
    seg_l = np.ascontiguousarray(pts[:-1])
    seg_r = np.ascontiguousarray(pts[1:])
    gl_t, gl_w = np.polynomial.legendre.leggauss(4)
    gl_t = 0.5 * (gl_t + 1.0)
    gl_w = 0.5 * gl_w
    for name, v in (("seg_l", seg_l), ("seg_r", seg_r), ("gl_t", gl_t), ("gl_w", gl_w)):
        np.ascontiguousarray(v, dtype=np.float64).tofile(tmp_path / f"{name}.bin")
    (tmp_path / "params.txt").write_text(f"{a!r} {k!r} {max_d} {h!r} {N}\n")
    run = subprocess.run([str(exe), str(tmp_path)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr

    def full(reference):
        return accel.seg_seg_full_moments_bspline(
            seg_l, seg_r, seg_l, seg_r, a * a, k, max_d, gl_t, gl_w, reference
        )

    for name, ref in (
        ("full", full(False)),
        ("full_ref", full(True)),
        ("static", accel.seg_seg_static_moments_bspline_uniform(h, a, N, max_d)),
    ):
        assert ref.size > 0
        assert (tmp_path / f"drv_{name}.bin").read_bytes() == ref.tobytes(), name


BSPLINE_KCL_SYM_DECKS = ROOT / "tests" / "fixtures" / "bspline_printout_kcl_sym"
BSPLINE_CHUNKED_DECKS = SPLIT / "bspline_chunked_decks"
BSPLINE_EXACT_DECKS = SPLIT / "bspline_exact_decks"
BSPLINE_BURIED_DECKS = ROOT / "tests" / "fixtures" / "bspline_printout_buried"


def _bspline_printouts(driver, decks, tmp_path, basis="bs2"):
    """bs2's driver against `_shell.render(text, basis="bs2")` over
    `decks`, both on one BLAS thread: every printed deck byte for byte, and
    every finished run's arrays. Returns (counts, decline reasons)."""
    pc = _printout_compare_module()
    if pc.scipy_openblas() is None or pc.numpy_openblas() is None:
        pytest.skip("no bundled OpenBLAS beside SciPy / numpy (not a wheel install)")
    saved = {k: os.environ.get(k) for k in _ONE_THREAD}
    os.environ.update(_ONE_THREAD)
    try:
        answers = pc.run_driver(
            driver[0]["nec5_bspline_printout_driver"],
            decks,
            tmp_path,
            basis=basis,
            arrays=True,
        )
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    counts, reasons = {}, {}
    with _one_thread():
        for path, ans in zip(decks, answers, strict=True):
            if ans["route"] == "declined":
                reasons[ans["reason"]] = reasons.get(ans["reason"], 0) + 1
                continue
            key = ans["seam"] + ("|frame" if ans["raised"] else "")
            counts[key] = counts.get(key, 0) + 1
            py_runs = []
            bent_before = pc._bend_bs2.STATS["corrections"]
            ref = pc.python_printout(
                path.read_bytes().decode("latin-1"), basis=basis, runs=py_runs
            )
            bent = pc._bend_bs2.STATS["corrections"] > bent_before
            assert ans["printout"] == ref, (
                f"{path}: {pc.first_difference(ref, ans['printout'])}"
            )
            if ans["raised"]:
                continue
            assert len(ans["runs"]) == len(py_runs), path
            for k, (cx, py) in enumerate(zip(ans["runs"], py_runs, strict=True)):
                for name in pc.ARRAYS:
                    mine = np.ascontiguousarray(py[name], dtype=np.complex128)
                    # a bs2 bend correction agrees to its rounding
                    # (`printout_compare.BEND_ROUNDING_REL`), not bit for bit
                    assert cx[name] == mine.tobytes() or (
                        bent and pc._within_bend_rounding(mine, cx[name])
                    ), f"{path} run {k}: {name}"
                counts["runs"] = counts.get("runs", 0) + 1
    return counts, reasons


# Default-lane budget is 5 s; CI median 101 s (momwire 0.82.0 release prep).
@pytest.mark.slow
def test_deck_text_to_printout_in_cxx_alone_is_bsplines(driver, tmp_path):
    """momwire#1517 step 1: every NEC deck in tests/fixtures through bs2's
    whole chain in a process with no Python -- the reader, the seam with the
    cut spelling, the front half, the dense fill, the KCL Schur solve, the
    spline readouts and sampler, the run half and the writer. Every deck it
    prints is, byte for byte, what `_shell.render(text, basis="bs2")`
    prints, and every finished run carries Python's Y, coefficients and port
    vectors -- wire loading (LD 5 / 2 / 3) and the exact ring-kernel
    correction (step 2), a perfect ground's image term (step 3a) and the
    Sommerfeld composition with its graded raised pairs (steps 3b, 3c) and a
    wholly-buried structure (step 4a) included, and since momwire#1718 S12 a
    deck with wires on both sides of the interface and no crossing node (the
    transmitted blocks, step 4c). What it declines is a geometry Python
    refuses by medium (its sentence not yet ported), by name, and nothing
    else. The exact
    kernel's cross job across a radius step is served (momwire#1615). A
    one-radius crossing node is served
    (step 4b), a node gap on one included (its KCL row, momwire#1282 /
    #1569), and a two-radius one (antennaknobs plan U5, 0.79.2)."""
    # The wholly-buried decks have their own test below (their Python fills
    # are the slow ones), so this one keeps its pre-step-4 time.
    decks = [
        p
        for p in sorted((ROOT / "tests" / "fixtures").rglob("*"))
        if p.is_file()
        and p.suffix in (".nec", ".deck")
        and BSPLINE_BURIED_DECKS not in p.parents
    ]
    counts, reasons = _bspline_printouts(driver, decks, tmp_path)
    # Not vacuous: results, refusals and the INTERNAL ERROR frame all print.
    assert counts.get("served", 0) >= 80 and counts.get("refused", 0) >= 100, counts
    # The frame prints from the echo (`echo_raises_nxq`), as razor2p's test
    # pins. No fixture raises in the seam any more: two decks that did now
    # refuse on the GW card (non-finite field, too many segments:
    # `deck._cards.gw_field_refusal`), and the two copies the solver cannot
    # merge (dup_counts_differ_raises, dup_twin_fed_raises_h1705) are refused
    # in the deck's GW tags (momwire#2107)
    assert counts.get("served|frame", 0) >= 1, counts
    assert counts.get("runs", 0) >= 100, counts
    assert set(reasons) <= {
        "front:bspline-buried-two-radius-spread",
        "front:bspline-buried-refusal-crossing",
        "front:bspline-buried-refusal-medium",
        "front:bspline-buried-refusal-contact",
        "front:bspline-buried-refusal-unearned",
    }, reasons


def test_the_wholly_buried_decks_print_as_python(driver, tmp_path):
    """momwire#1517 step 4a: every wire below a Sommerfeld ground. The plan's
    below/below extents, the direct and A_m-weighted image blocks at the
    medium's complex k (the subset windows, the complex same-edge moments as
    numpy's einsum sums them), and the below/below remainder over the table
    filled in C++, field form, each unordered pair once through the shared
    assembler (`_field_galerkin_inline.h`) and projection
    (`_somm_below_remainder_inline.h`) -- loaded, multi-frequency, bent and
    hubbed, a pattern, and a wire long enough that the remainder's pairs
    reach past the cap."""
    decks = sorted(BSPLINE_BURIED_DECKS.glob("*.nec"))
    assert len(decks) == 6
    counts, reasons = _bspline_printouts(driver, decks, tmp_path)
    assert counts.get("served", 0) == 6 and not reasons, (counts, reasons)
    assert counts.get("runs", 0) == 7, counts


MIXED_DECKS = ROOT / "tests" / "fixtures" / "transmitted_mixed"


@pytest.mark.slow
def test_the_mixed_decks_print_as_python(driver, tmp_path):
    """momwire#1718 S12: wires on both sides of a Sommerfeld ground with no
    crossing junction -- a vertical over a separate buried screen, a dipole
    over a buried wire, two radii, loads, buried wires at two depths (a z'
    ladder of several rungs), a pair closer than a segment (the cross
    block's raised order), a pattern with and without a near field --
    through the two transmitted blocks over the below->above table filled in
    C++ (`_somm_transmitted_core`), byte for byte as `_shell.render(text,
    basis="bs2")` prints them. GN 3 refuses in this dialect, in its own
    words; the NEC-4 load spelling (m9, LD 0,1,5,5) is served as licensed
    NEC-5 reads it, end 2 of segment 5 (momwire#1891)."""
    decks = sorted(MIXED_DECKS.glob("*.nec"))
    assert len(decks) == 10
    counts, reasons = _bspline_printouts(driver, decks, tmp_path)
    assert counts.get("served", 0) == 9 and not reasons, (counts, reasons)
    assert counts.get("refused", 0) == 1, counts


GRAZING_1672_DECKS = ROOT / "tests" / "fixtures" / "buried_grazing_1672"


def test_the_grazing_buried_decks_print_as_python(driver, tmp_path):
    """momwire#1672: radials leaving a base at z = 0 a few centimetres into
    the soil list below/below pairs whose remainder bs2 raises to their own
    order (`_below_pair_correction`) -- in C++ alone, byte for byte as
    `_shell.render(text, basis="bs2")` prints them, every run's arrays
    included. None declines."""
    decks = sorted(GRAZING_1672_DECKS.glob("*.nec"))
    assert len(decks) == 3
    counts, reasons = _bspline_printouts(driver, decks, tmp_path)
    assert counts.get("served", 0) == 3 and not reasons, (counts, reasons)


def _razor_printouts(driver, decks, tmp_path):
    """razor2p's driver against `_shell.render(text)` over `decks`, both on
    one BLAS thread: every printed deck byte for byte, and every finished
    run's arrays. Returns (counts, decline reasons)."""
    pc = _printout_compare_module()
    if pc.scipy_openblas() is None or pc.numpy_openblas() is None:
        pytest.skip("no bundled OpenBLAS beside SciPy / numpy (not a wheel install)")
    saved = {k: os.environ.get(k) for k in _ONE_THREAD}
    os.environ.update(_ONE_THREAD)
    try:
        answers = pc.run_driver(
            driver[0]["nec5_razor_printout_driver"], decks, tmp_path, arrays=True
        )
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    counts, reasons = {}, {}
    with _one_thread():
        for path, ans in zip(decks, answers, strict=True):
            if ans["route"] == "declined":
                reasons[ans["reason"]] = reasons.get(ans["reason"], 0) + 1
                continue
            key = ans["seam"] + ("|frame" if ans["raised"] else "")
            counts[key] = counts.get(key, 0) + 1
            py_runs = []
            ref = pc.python_printout(path.read_bytes().decode("latin-1"), runs=py_runs)
            assert ans["printout"] == ref, (
                f"{path}: {pc.first_difference(ref, ans['printout'])}"
            )
            if ans["raised"]:
                continue
            assert len(ans["runs"]) == len(py_runs), path
            for k, (cx, py) in enumerate(zip(ans["runs"], py_runs, strict=True)):
                for name in pc.ARRAYS:
                    mine = np.ascontiguousarray(py[name], dtype=np.complex128)
                    assert cx[name] == mine.tobytes(), f"{path} run {k}: {name}"
                counts["runs"] = counts.get("runs", 0) + 1
    return counts, reasons


CARDS_1669_DECKS = ROOT / "tests" / "fixtures" / "nec5_4nec2_cards_1669"


@pytest.mark.parametrize("basis", ["razor2p", "bs2"])
def test_the_4nec2_card_decks_print_as_python(driver, tmp_path, basis):
    """momwire#1671: GA, GH, GM, GX, GS and PT, read as 4nec2 writes them
    (#1669), through the whole C++ chain on both bases -- a bent wire as one
    multi-vertex piece, each geometry card's echo, the Reflection symmetry
    block and PT -1 -- byte for byte as `_shell.render` prints them, and
    every run's arrays. None declines."""
    decks = sorted(CARDS_1669_DECKS.glob("*.nec"))
    assert len(decks) == 29
    if basis == "bs2":
        counts, reasons = _bspline_printouts(driver, decks, tmp_path)
    else:
        counts, reasons = _razor_printouts(driver, decks, tmp_path)
    assert not reasons, reasons
    assert counts.get("served", 0) == 29, counts
    assert counts.get("runs", 0) >= 29, counts


JUNCTION_CUT_DECKS = ROOT / "tests" / "fixtures" / "nec5_junction_cuts_2093"


@pytest.mark.parametrize("basis", ["razor2p", "bs2"])
def test_the_junction_cut_decks_print_as_python(driver, tmp_path, basis):
    """momwire#2093 / #2094: a crossing, a T and the cards addressed on one,
    through the whole C++ chain on both bases, byte for byte as
    `_shell.render` prints them, and every run's arrays; the one deck naming
    both branches of a joined node refuses alike. None declines."""
    decks = sorted(JUNCTION_CUT_DECKS.glob("*.nec"))
    assert len(decks) == 12
    printouts = _bspline_printouts if basis == "bs2" else _razor_printouts
    counts, reasons = printouts(driver, decks, tmp_path)
    assert not reasons, reasons
    assert counts == {"served": 11, "refused": 1, "runs": 11}, counts


NORMALIZED_GAIN_DECKS = ROOT / "tests" / "fixtures" / "rp_normalized_gain"
SINGLE_CUT_DECKS = sorted(NORMALIZED_GAIN_DECKS.glob("small*.nec")) + sorted(
    (ROOT / "tests" / "fixtures" / "rp_average_single_cut_1962").glob("*.nec")
)


@pytest.mark.parametrize("basis", ["razor2p", "bs2"])
def test_a_single_cut_prints_no_average_as_python(driver, tmp_path, basis):
    """momwire#1962: an RP card with one theta or one phi averages nothing on
    the NEC-5 engine (no trailer at A = 1 or 3, the rows at A = 2;
    test_rp_average_single_cut_1962 holds `_shell.render` to x13's captures).
    `pattern_block` drops the A digit on the same condition, byte for byte as
    `_shell.render` prints the decks; the two-phi control still averages."""
    decks = SINGLE_CUT_DECKS
    assert len(decks) == 10
    pc = _printout_compare_module()
    if pc.scipy_openblas() is None or pc.numpy_openblas() is None:
        pytest.skip("no bundled OpenBLAS beside SciPy / numpy (not a wheel install)")
    if basis == "bs2":
        counts, reasons = _bspline_printouts(driver, decks, tmp_path)
        assert not reasons and counts.get("served", 0) == 10, (counts, reasons)
    else:
        with _one_thread():
            answers = pc.run_driver(
                driver[0]["nec5_razor_printout_driver"], decks, tmp_path
            )
            for path, ans in zip(decks, answers, strict=True):
                assert ans["route"] == "printed", (path, ans.get("reason"))
                ref = pc.python_printout(path.read_bytes().decode("latin-1"))
                assert ans["printout"] == ref, (
                    f"{path}: {pc.first_difference(ref, ans['printout'])}"
                )
    with _one_thread():
        averaged = [
            p.stem
            for p in decks
            if b"AVERAGE POWER GAIN"
            in pc.python_printout(p.read_bytes().decode("latin-1"), basis=basis)
        ]
    assert averaged == ["cut_two_phi"]


AVERAGE_QUADRATURE_DECKS = sorted(
    (ROOT / "tests" / "fixtures" / "rp_average_quadrature").glob("*.nec")
)


@pytest.mark.parametrize("basis", ["razor2p", "bs2"])
def test_the_average_quadrature_decks_print_as_python(driver, tmp_path, basis):
    """RP 0's average gain on the NEC-5 engine: phi by the trapezoid rule,
    the theta bands clipped to the span, NaN over a zero step
    (test_rp_average_quadrature holds `_shell.render` to x13's captures).
    `pattern_block` prints the same trailer, byte for byte as
    `_shell.render` prints the decks, NaN lines included."""
    decks = AVERAGE_QUADRATURE_DECKS
    assert len(decks) == 25
    pc = _printout_compare_module()
    if pc.scipy_openblas() is None or pc.numpy_openblas() is None:
        pytest.skip("no bundled OpenBLAS beside SciPy / numpy (not a wheel install)")
    if basis == "bs2":
        counts, reasons = _bspline_printouts(driver, decks, tmp_path)
        assert not reasons and counts.get("served", 0) == 25, (counts, reasons)
    else:
        with _one_thread():
            answers = pc.run_driver(
                driver[0]["nec5_razor_printout_driver"], decks, tmp_path
            )
            for path, ans in zip(decks, answers, strict=True):
                assert ans["route"] == "printed", (path, ans.get("reason"))
                ref = pc.python_printout(path.read_bytes().decode("latin-1"))
                assert ans["printout"] == ref, (
                    f"{path}: {pc.first_difference(ref, ans['printout'])}"
                )
    with _one_thread():
        nan = [
            p.stem
            for p in decks
            if b"AVERAGE POWER GAIN=         NaN"
            in pc.python_printout(p.read_bytes().decode("latin-1"), basis=basis)
        ]
    assert nan == [p.stem for p in decks if p.stem.startswith("z_")]


@pytest.mark.parametrize("basis", ["razor2p", "bs2"])
def test_the_normalized_gain_decks_print_as_python(driver, tmp_path, basis):
    """RP with XNDA N = 1 to 5: the NORMALIZED GAIN table through the C++
    printout core (`pattern_block`'s cells and factor, `pattern_lines`' three
    column groups, the shorter gap after the table), byte for byte as
    `_shell.render` prints it, over free space, the Sommerfeld ground, several
    frequencies and several RP cards. None declines."""
    decks = sorted(NORMALIZED_GAIN_DECKS.glob("*.nec"))
    assert len(decks) == 54
    if basis == "bs2":
        counts, reasons = _bspline_printouts(driver, decks, tmp_path)
    else:
        pc = _printout_compare_module()
        if pc.scipy_openblas() is None or pc.numpy_openblas() is None:
            pytest.skip(
                "no bundled OpenBLAS beside SciPy / numpy (not a wheel install)"
            )
        saved = {k: os.environ.get(k) for k in _ONE_THREAD}
        os.environ.update(_ONE_THREAD)
        try:
            answers = pc.run_driver(
                driver[0]["nec5_razor_printout_driver"], decks, tmp_path
            )
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        counts, reasons = {}, {}
        with _one_thread():
            for path, ans in zip(decks, answers, strict=True):
                if ans["route"] == "declined":
                    reasons[ans["reason"]] = reasons.get(ans["reason"], 0) + 1
                    continue
                counts[ans["seam"]] = counts.get(ans["seam"], 0) + 1
                ref = pc.python_printout(path.read_bytes().decode("latin-1"))
                assert ans["printout"] == ref, (
                    f"{path}: {pc.first_difference(ref, ans['printout'])}"
                )
    assert not reasons, reasons
    assert counts.get("served", 0) == 54, counts


REFUSAL_1117_DECKS = ROOT / "tests" / "fixtures" / "nec5_refusal_sentences_1117"


@pytest.mark.parametrize("basis", ["razor2p", "bs2"])
def test_the_census_refusals_print_as_python(driver, tmp_path, basis):
    """The 11-17 census's two bs2 refusals (`test_nec5_refusal_sentences_1117`):
    a radius spread below a crossing node and a grazing pair inside the
    Sommerfeld range cap, through the C++ seam and run half on razor2p and
    bs2, byte for byte as `_shell.render` prints them: the refusal sentence,
    never a decline or an INTERNAL ERROR frame."""
    decks = sorted(REFUSAL_1117_DECKS.glob("*.nec"))
    assert len(decks) == 2
    pc = _printout_compare_module()
    if pc.scipy_openblas() is None or pc.numpy_openblas() is None:
        pytest.skip("no bundled OpenBLAS beside SciPy / numpy (not a wheel install)")
    if basis == "bs2":
        counts, reasons = _bspline_printouts(driver, decks, tmp_path)
        assert not reasons, reasons
        assert sum(counts.values()) == 2, counts
        return
    saved = {k: os.environ.get(k) for k in _ONE_THREAD}
    os.environ.update(_ONE_THREAD)
    try:
        answers = pc.run_driver(
            driver[0]["nec5_razor_printout_driver"], decks, tmp_path
        )
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    with _one_thread():
        for path, ans in zip(decks, answers, strict=True):
            assert ans["route"] != "declined", (path, ans.get("reason"))
            ref = pc.python_printout(path.read_bytes().decode("latin-1"))
            assert b"NEC ERROR" in ref and b"INTERNAL ERROR" not in ref, path
            assert ans["printout"] == ref, (
                f"{path}: {pc.first_difference(ref, ans['printout'])}"
            )


CW_1697_DECKS = ROOT / "tests" / "fixtures" / "nec_cw_catenary_1697"


@pytest.mark.parametrize("basis", ["razor2p", "bs2", "sinusoidal"])
def test_the_catenary_decks_print_as_python(driver, tmp_path, basis):
    """momwire#1697: CW through the whole C++ chain -- the NEC-5 reader's one
    bent wire and its echo on razor2p and bs2, and the NEC-4.2 slot's
    catenary entry on the sinusoidal basis -- byte for byte as `_shell.render`
    prints them. None declines."""
    decks = sorted(CW_1697_DECKS.glob("*.nec"))
    assert len(decks) == 8
    if basis == "sinusoidal":
        assert _nec42_sinusoidal_printouts(driver, decks) == 8
        return
    if basis == "bs2":
        counts, reasons = _bspline_printouts(driver, decks, tmp_path)
    else:
        counts, reasons = _razor_printouts(driver, decks, tmp_path)
    assert not reasons, reasons
    assert counts.get("served", 0) == 8, counts
    assert counts.get("runs", 0) >= 8, counts


def _razor_printouts(driver, decks, tmp_path):
    """`({seam: n, "runs": n}, {decline reason: n})`: each deck through the
    C++ razor chain, its printout and every run's arrays checked byte for byte
    against `_shell.render`'s, at one thread."""
    pc = _printout_compare_module()
    if pc.scipy_openblas() is None or pc.numpy_openblas() is None:
        pytest.skip("no bundled OpenBLAS beside SciPy / numpy (not a wheel install)")
    saved = {k: os.environ.get(k) for k in _ONE_THREAD}
    os.environ.update(_ONE_THREAD)
    try:
        answers = pc.run_driver(
            driver[0]["nec5_razor_printout_driver"], decks, tmp_path, arrays=True
        )
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    counts, reasons = {}, {}
    with _one_thread():
        for path, ans in zip(decks, answers, strict=True):
            if ans["route"] == "declined":
                reasons[ans["reason"]] = reasons.get(ans["reason"], 0) + 1
                continue
            counts[ans["seam"]] = counts.get(ans["seam"], 0) + 1
            py_runs = []
            text = path.read_bytes().decode("latin-1")
            ref = pc.python_printout(text, runs=py_runs)
            assert ans["printout"] == ref, (
                f"{path}: {pc.first_difference(ref, ans['printout'])}"
            )
            assert len(ans["runs"]) == len(py_runs), path
            for k, (cx, py) in enumerate(zip(ans["runs"], py_runs, strict=True)):
                for name in pc.ARRAYS:
                    mine = np.ascontiguousarray(py[name], dtype=np.complex128)
                    assert cx[name] == mine.tobytes(), f"{path} run {k}: {name}"
                counts["runs"] = counts.get("runs", 0) + 1
    return counts, reasons


def test_the_grazing_buried_decks_print_as_python_on_razor(driver, tmp_path):
    """momwire#1688: razor's below remainder at per-segment orders -- the
    ragged node layout and `moment_reduce_ragged` in C++ -- byte for byte as
    `_shell.render` prints the #1672 grazing decks, every run's arrays
    included. The shallow decks' segments really do ask different orders
    (`test_buried_grazing_remainder_1672.py` pins that), so the ragged route
    is the one compared, not the uniform one."""
    decks = sorted(GRAZING_1672_DECKS.glob("*.nec"))
    assert len(decks) == 3
    counts, reasons = _razor_printouts(driver, decks, tmp_path)
    assert not reasons, reasons
    assert counts.get("served", 0) == 3 and counts.get("runs", 0) >= 3, counts


def test_a_later_runs_pt_prints_as_python_on_razor(driver, tmp_path):
    """momwire#1696: a later run carrying PT, the current table's print
    control, through both of the C++ core's multi-run readings (a sequence and
    XQ blocks), byte for byte as `_shell.render` prints it."""
    from test_eznec_sequence_0792 import _PT_RUNS, HEAD

    decks = []
    (tmp_path / "decks").mkdir()
    for k, (cards, _tables) in enumerate(_PT_RUNS.values()):
        path = tmp_path / "decks" / f"pt_{k}.nec"
        path.write_text(HEAD + "\n" + "\n".join([*cards, "XQ", "EN"]) + "\n")
        decks.append(path)
    counts, reasons = _razor_printouts(driver, decks, tmp_path)
    assert not reasons, reasons
    assert sum(n for seam, n in counts.items() if seam != "runs") == len(decks), counts


def test_a_repeated_tag_prints_as_python_on_razor(driver, tmp_path):
    """momwire#1695: a tag two wires share, through the C++ parser's first-wire
    rule and the mesh's single owner per tag, byte for byte as `_shell.render`
    prints it -- a node-addressed load and a tag-wide one."""
    from test_nec5_repeated_tag_1695 import _LD4, _LD5, _deck

    (tmp_path / "decks").mkdir()
    decks = []
    for name, load in (("ld4", _LD4), ("ld5", _LD5)):
        path = tmp_path / "decks" / f"repeated_{name}.nec"
        path.write_text(_deck(2, load))
        decks.append(path)
    counts, reasons = _razor_printouts(driver, decks, tmp_path)
    assert not reasons, reasons
    assert sum(n for seam, n in counts.items() if seam != "runs") == len(decks), counts


BSPLINE_CROSSING_DECKS = [
    ROOT / "tests" / "fixtures" / rel
    for rel in (
        "eznec_split_1281/dan_through.nec",
        "eznec_split_1281/thr_n21.nec",
        "eznec_fr_step_1508/b01_buried_xq.nec",
        "eznec_fr_step_1508/b02_buried_rp.nec",
        "bspline_printout_crossing/aca_vertical_screen.nec",
        # the exact ring kernel above ground (momwire#1619 stage 1)
        "eznec_exact_buried_1619/fat_hub.nec",
        "eznec_exact_buried_1619/fat_slant.nec",
    )
]


# Default-lane budget is 5 s; CI median 5.2 s (momwire 0.82.0 release prep).
@pytest.mark.slow
def test_the_crossing_decks_print_as_python(driver, tmp_path):
    """momwire#1517 step 4b: a one-radius crossing node. The crossing serve
    (`_bspline_crossing_core.cpp`) -- the split's cluster partition, its
    direct groups through one memo, the far blocks' ACA (the screen with a
    vertical through the plane takes it), the ends and the designed corner,
    and the self completions -- composed into Z as the buried fill composes
    it, with the above blocks and both remainders around it -- and, on a fat
    vertical, the exact ring kernel on the above-ground pairs after the
    loading (momwire#1619 stage 1)."""
    counts, reasons = _bspline_printouts(driver, BSPLINE_CROSSING_DECKS, tmp_path)
    assert counts.get("served", 0) == len(BSPLINE_CROSSING_DECKS) and not reasons, (
        counts,
        reasons,
    )


def _many_radial_deck(n_rad, r_cross, label, a_rad=0.001):
    """momwire#2209's invented field: a 10 m vertical (20 mm, 5 mm top) on a
    hub 0.2 m up, `n_rad` radials of radius `a_rad` (1 mm) crossing the
    surface at `r_cross`, each dropping at 45 deg to 0.1 m and running level
    to 1.5 r_cross. Two radii above, several crossing nodes."""
    lines = [f"CM momwire#2209 invented: {label}", "CE"]
    lines.append("GW 1,8,0,0,0.2,0,0,7.2,0.02")
    lines.append("GW 2,4,0,0,7.2,0,0,10.2,0.005")
    tag = 3
    for i in range(n_rad):
        c, s = np.cos(2 * np.pi * i / n_rad), np.sin(2 * np.pi * i / n_rad)

        def p(r, z, c=c, s=s):
            return f"{r * c:.9g},{r * s:.9g},{z:.9g}"

        for n, a, b in (
            (3, p(0.0, 0.2), p(r_cross, 0.0)),
            (1, p(r_cross, 0.0), p(r_cross + 0.1, -0.1)),
            (2, p(r_cross + 0.1, -0.1), p(1.5 * r_cross, -0.1)),
        ):
            lines.append(f"GW {tag},{n},{a},{b},{a_rad:g}")
            tag += 1
    lines += [
        "GE -1",
        "FR 0,1,0,0,7",
        "GN 2,0,0,0,15,0.01",
        "EX 0,1,1,2,1.,0.",
        "XQ",
        "EN",
    ]
    return "\n".join(lines).replace("-0,", "0,") + "\n"


def test_the_many_radial_crossing_decks_print_as_python(driver, tmp_path):
    """momwire#2209: several crossing nodes at two radii (every node's above
    member at 1 mm, the mast at 20 / 5 mm), six nodes 0.4 m apart — under
    the old 1 m floor — and 0.05 m apart — under the 0.25 m one
    (`scratch/2209-floor/`) — through bs2's and razor2p's C++ fronts and
    bs2's two-radius crossing serve, byte for byte with Python."""
    decks = []
    for n_rad, r_cross in ((6, 0.4), (6, 0.05)):
        path = tmp_path / f"radials{n_rad}.nec"
        path.write_text(_many_radial_deck(n_rad, r_cross, f"{n_rad} radials"))
        decks.append(path)
    for sub in ("bs2", "razor"):
        (tmp_path / sub).mkdir()
    counts, reasons = _bspline_printouts(driver, decks, tmp_path / "bs2")
    assert counts.get("served", 0) == len(decks) and not reasons, (counts, reasons)
    pc = _printout_compare_module()
    saved = {k: os.environ.get(k) for k in _ONE_THREAD}
    os.environ.update(_ONE_THREAD)
    try:
        answers = pc.run_driver(
            driver[0]["nec5_razor_printout_driver"], decks, tmp_path / "razor"
        )
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    with _one_thread():
        for path, ans in zip(decks, answers, strict=True):
            assert ans["route"] != "declined", (path, ans.get("reason"))
            ref = pc.python_printout(path.read_bytes().decode("latin-1"))
            assert ans["printout"] == ref, (
                f"{path}: {pc.first_difference(ref, ans['printout'])}"
            )


def _rods_deck(spec, label):
    """Buried rods each risen to its own crossing node and on as a 5 m
    monopole, one `(x, radius)` per rod (momwire#2314, invented)."""
    lines = [f"CM momwire#2314 invented: {label}", "CE"]
    for i, (x, a) in enumerate(spec):
        lines.append(f"GW {2 * i + 1},4,{x:g},0,-0.5,{x:g},0,0,{a!r}")
        lines.append(f"GW {2 * i + 2},10,{x:g},0,0,{x:g},0,5,{a!r}")
    lines += ["GE -1", "FR 0,1,0,0,7", "GN 2,0,0,0,13,0.005", "EX 0,2,3,0,1.,0."]
    return "\n".join(lines + ["XQ", "EN"]) + "\n"


@pytest.mark.parametrize(
    "text, words",
    [
        (
            _many_radial_deck(6, 0.01, "6 radials", a_rad=0.001),
            b"Move the two nodes at least 0.02 m apart",
        ),
        # momwire#2314: 10 mm radials 5 cm apart, under six radii (0.06 m)
        (
            _many_radial_deck(6, 0.05, "6 radials", a_rad=0.01),
            b"Here the wire radius binds: a = 0.01 m, so the floor is 6a = 0.06 m",
        ),
        # the binding pair is the first argmin of separation / floor: the 5 mm
        # rods at 0.667 of their floor, not the closer 1 mm rods at 0.75
        (
            _rods_deck(
                [(0, 0.001), (0.015, 0.001), (1, 0.005), (1.02, 0.005)], "mixed"
            ),
            b"crossing junctions 2 and 3, at (1, 0) and (1.02, 0), stand 0.02 m",
        ),
        # at a = 0.02 / 6 the terms tie exactly: the floor is 0.02 m, metre named
        (
            _rods_deck(
                [(0, 0.0033333333333333335), (0.0199, 0.0033333333333333335)], "tie"
            ),
            b"Here the 0.02 m term binds (a = 0.00333333 m",
        ),
    ],
    ids=["1cm", "thick_5cm", "mixed_radius_argmin", "tie_6a"],
)
def test_crossing_nodes_under_the_floor_are_refused_as_python_refuses(
    driver, tmp_path, text, words
):
    """Nodes under the floor (six 0.01 m apart at 1 mm, under 0.02 m; six
    0.05 m apart at 10 mm, under six radii; a mixed-radius deck whose binding
    pair is not its closest; the tie of the two terms at 0.02 / 6 m): bs2's and
    razor2p's C++ fronts print Python's refusal, its reason and its remedy,
    byte for byte."""
    deck = tmp_path / "under.nec"
    deck.write_text(text)
    for sub in ("bs2", "razor"):
        (tmp_path / sub).mkdir()
    pc = _printout_compare_module()
    ref = pc.python_printout(deck.read_bytes().decode("latin-1"))
    assert b"closer crossing nodes have no measured completion" in ref, ref[-2000:]
    assert words in ref
    _counts, reasons = _bspline_printouts(driver, [deck], tmp_path / "bs2")
    assert not reasons, reasons
    saved = {k: os.environ.get(k) for k in _ONE_THREAD}
    os.environ.update(_ONE_THREAD)
    try:
        (ans,) = pc.run_driver(
            driver[0]["nec5_razor_printout_driver"], [deck], tmp_path / "razor"
        )
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    assert ans["route"] != "declined", ans.get("reason")
    assert ans["printout"] == ref, pc.first_difference(ref, ans["printout"])


def _shallow_radial_deck(n_rad, slope_deg, seg_above, seg_below, label):
    """momwire#2209 G1's invented field: a 10 m 1 mm vertical on a hub that
    puts the above legs at `slope_deg`, `n_rad` 1 mm radials crossing the
    surface at 3 m and running on to 0.1 m deep at the same slope."""
    t = np.tan(np.radians(slope_deg))
    hub, r_tip = 3.0 * t, 3.0 + 0.1 / t
    lines = [f"CM momwire#2209 invented: {label}", "CE"]
    lines.append(f"GW 1,20,0,0,{hub:.9g},0,0,{hub + 10.0:.9g},0.001")
    tag = 2
    for i in range(n_rad):
        c = round(float(np.cos(2 * np.pi * i / n_rad)), 12) + 0.0
        s = round(float(np.sin(2 * np.pi * i / n_rad)), 12) + 0.0
        for n, a, b in (
            (seg_above, f"0,0,{hub:.9g}", f"{3 * c:.9g},{3 * s:.9g},0"),
            (
                seg_below,
                f"{3 * c:.9g},{3 * s:.9g},0",
                f"{r_tip * c:.9g},{r_tip * s:.9g},-0.1",
            ),
        ):
            lines.append(f"GW {tag},{n},{a},{b},0.001")
            tag += 1
    lines += ["GE -1", "FR 0,1,0,0,7.1", "GN 2,0,0,0,13,0.005", "EX 0,1,1,2,1.,0."]
    return "\n".join(lines + ["XQ", "EN"]) + "\n"


def test_the_grazing_clamped_crossing_decks_print_as_python(driver, tmp_path):
    """momwire#2209 G1: a crossing deck whose below/below pairs graze under
    the floor once nothing is left to halve, served at the floor by bs2's
    C++ fill (its backoff loop), byte for byte with Python. Refused by name
    before the rule."""
    deck = tmp_path / "shallow_bs2.nec"
    deck.write_text(_shallow_radial_deck(4, 2.0, 6, 4, "bs2 clamp"))
    # fine buried legs: the fill's own remainder queries reach under the
    # floor, so the C++ projection's clamp is read, not only the plan's
    fine = tmp_path / "fine_bs2.nec"
    fine.write_text(_fine_radial_deck(4, 5.0, 33))
    (tmp_path / "bs2").mkdir()
    counts, reasons = _bspline_printouts(driver, [deck, fine], tmp_path / "bs2")
    assert counts.get("served", 0) == 2 and not reasons, (counts, reasons)


def _fine_radial_deck(n_rad, slope_deg, seg_below):
    """momwire#2209 G1's look-alike class (invented): a 0.28 m 5.5 mm feed
    wire on a hub, a 9.8 m 24 mm radiator on it, `n_rad` 0.83 mm radials
    crossing the surface at 4.77 m with both legs at `slope_deg`, buried on
    to 0.15 m deep in `seg_below` segments. Fine buried segments bring
    razor2p's own remainder pairs under the grazing floor."""
    t = float(np.tan(np.radians(slope_deg)))
    r, hub = 4.77, 4.77 * t
    tip = r + 0.15 / t
    lines = ["CM momwire#2209 invented: fine radial field", "CE"]
    lines.append(f"GW 1,2,0,0,{hub:.9g},0,0,{hub + 0.28:.9g},0.0055")
    lines.append(f"GW 2,40,0,0,{hub + 0.28:.9g},0,0,{hub + 10.08:.9g},0.024")
    tag = 3
    for i in range(n_rad):
        c = round(float(np.cos(2 * np.pi * i / n_rad)), 12) + 0.0
        s = round(float(np.sin(2 * np.pi * i / n_rad)), 12) + 0.0
        node = f"{r * c:.9g},{r * s:.9g},0"
        lines.append(f"GW {tag},11,0,0,{hub:.9g},{node},0.00083")
        lines.append(
            f"GW {tag + 1},{seg_below},{node},{tip * c:.9g},{tip * s:.9g},-0.15,0.00083"
        )
        tag += 2
    lines += ["GE -1", "FR 0,1,0,0,7", "GN 2,0,0,0,13,0.005", "EX 0,1,1,2,1.,0."]
    return "\n".join(lines + ["XQ", "EN"]) + "\n"


def test_razors_grazing_clamped_crossing_deck_prints_as_python(
    driver, tmp_path, monkeypatch
):
    """momwire#2209 G1: razor2p's C++ buried core (`grazing_refusal`) serves
    a crossing deck whose own remainder pairs graze under the floor, byte for
    byte with Python. The deck does reach razor's floor: with the clamp off,
    Python refuses it by name."""
    from momwire import _below_interface

    deck = tmp_path / "fine_razor.nec"
    deck.write_text(_fine_radial_deck(8, 5.0, 33))
    (tmp_path / "razor").mkdir()
    pc = _printout_compare_module()
    saved = {k: os.environ.get(k) for k in _ONE_THREAD}
    os.environ.update(_ONE_THREAD)
    try:
        (ans,) = pc.run_driver(
            driver[0]["nec5_razor_printout_driver"], [deck], tmp_path / "razor"
        )
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    assert ans["route"] != "declined", ans.get("reason")
    text = deck.read_bytes().decode("latin-1")
    with _one_thread():
        ref = pc.python_printout(text)
    assert b"grazing floor" not in ref, ref[-400:]
    assert ans["printout"] == ref, pc.first_difference(ref, ans["printout"])
    monkeypatch.setattr(_below_interface, "GRAZING_CLAMP", False)
    with _one_thread():
        assert b"grazing floor" in pc.python_printout(text)


def test_an_exactly_symmetric_kcl_system_takes_scipys_symmetric_solver(
    driver, tmp_path
):
    """`scipy.linalg.solve` detects an exactly symmetric complex system and
    solves it with zsytrf + zsytrs rather than getrf + getrs: two decks whose
    KCL Schur system comes out bit-symmetric print as Python's."""
    decks = sorted(BSPLINE_KCL_SYM_DECKS.glob("*.nec"))
    assert len(decks) == 2
    counts, reasons = _bspline_printouts(driver, decks, tmp_path)
    assert counts.get("served", 0) == 2 and not reasons, (counts, reasons)


@pytest.mark.slow
def test_the_chunked_fill_decks_print_as_python(driver, tmp_path):
    """Past the dense tensor's `swept_mem_mb` budget (1,402 and 1,500
    segments) both sides take the chunked fill (`_compute_Z_dense_chunked`):
    observer windows into the windowed assembler, then each edge's same-edge
    correction in windows. One deck carries a near-field request."""
    decks = sorted(BSPLINE_CHUNKED_DECKS.glob("*.nec"))
    assert len(decks) == 2
    counts, reasons = _bspline_printouts(driver, decks, tmp_path)
    assert counts.get("served", 0) == 2 and not reasons, (counts, reasons)


@pytest.mark.slow
def test_the_exact_kernel_windows_print_as_python(driver, tmp_path):
    """momwire#1517 step 2: fat wires long enough that the exact-kernel
    correction walks several observer windows (1,000 segments) and follows
    the chunked fill (1,500): CoaxialRows minus the BaseRows replay, its
    Toeplitz gathers and ladder ties, window by window."""
    decks = sorted(BSPLINE_EXACT_DECKS.glob("*.nec"))
    assert len(decks) == 2
    counts, reasons = _bspline_printouts(driver, decks, tmp_path)
    assert counts.get("served", 0) == 2 and not reasons, (counts, reasons)


# --- the transmitted family (momwire#1718 S12) ------------------------------


def _hexs(xs):
    return " ".join(float(x).hex() for x in xs)


def _transmitted_driver(driver, requests):
    run = subprocess.run(
        [str(driver[0]["transmitted_core_driver"])],
        input="\n".join(requests) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    return run.stdout.splitlines()


def _floats(tokens):
    return np.array([float.fromhex(t) for t in tokens])


# (eps~, k2, r_max, zp_min, zp_max, r_min): one rung at the default floor,
# and one with the log-R axis extended down (`r_min_bucket`)
_SOIL = complex(13.0, -0.005 / (2 * np.pi * 7.15e6 * 8.8541878188e-12))
_K2 = 2 * np.pi * 7.15e6 / 299792458.0
_T_GRIDS = [
    (_SOIL, _K2, 10.0, 0.1, 0.1, None),
    (_SOIL, _K2, 6.0, 0.15, 0.15, 0.004),
    # past the old 2 lambda_p cap (momwire#2214): 3 lambda_p on the 1.5 deg step
    pytest.param(
        (_SOIL, _K2, 3.0 * 299792458.0 / 7.15e6, 0.3, 0.3, None),
        marks=pytest.mark.slow,
    ),
]
# a z' ladder (more than one rung), the multi-rung interpolation's case
_T_LADDER = (_SOIL, _K2, 6.0, 0.1, 0.16, None)


def _check_transmitted_grid(driver, spec):
    from momwire import _sommerfeld_transmitted as T

    eps, k2, r_max, zlo, zhi, r_min = spec
    omega = k2 * 299792458.0
    g = T.TransmittedGrid(eps, k2, r_max, zlo, zhi, omega=omega, r_min=r_min)
    req = "grid " + _hexs(
        [eps.real, eps.imag, k2, r_max, zlo, zhi, omega, T._MU0]
        + [r_min is not None, r_min or 0.0]
    )
    (line,) = _transmitted_driver(driver, [req])
    tok = line.split()
    assert tok[0] == "grid", line
    assert (int(tok[1]), int(tok[2]), int(tok[3])) == (g.n_zp, g.n_r, g.n_th)
    state = _floats(tok[4:13])
    want = [g.zp_min, g.zp_max, g.r_min, g.r_max, g.th_min, g.dth, g.lnr0, g.lnz0]
    want.append(g.dlnz)
    assert np.array_equal(state, np.array(want)), (state, want)
    vals = _floats(tok[13:])
    assert np.array_equal(vals, g._vals.view(np.float64).ravel())


@pytest.mark.parametrize(
    "spec",
    # one-rung: median 7.6 s on the PR lane at 0.111.0
    [pytest.param(_T_GRIDS[0], marks=pytest.mark.slow), *_T_GRIDS[1:]],
    ids=["one-rung", "r-min-extended", "past-the-old-cap"],
)
def test_the_transmitted_table_in_cxx_alone_is_pythons(driver, spec, monkeypatch):
    """The below->above table a mixed deck's cross blocks read
    (`_somm_transmitted_core.cpp`, the six integrals' node the extension's
    own `_somm_transmitted_six_inline.h`), filled with no Python: every
    lattice constant and every one of the five surfaces at every node is
    `TransmittedGrid`'s, bit for bit."""
    from momwire import _sommerfeld_transmitted as T

    monkeypatch.setattr(T, "_FORCE_NUMPY", False)
    if not T._use_transmitted_accel():
        pytest.skip("the transmitted accelerator is not built")
    _check_transmitted_grid(driver, spec)


@pytest.mark.slow
def test_the_transmitted_ladder_in_cxx_alone_is_pythons(driver):
    """A z' ladder of several rungs (`ladder_nodes`' numpy linspace), each
    rung's surfaces Python's bit for bit."""
    from momwire import _sommerfeld_transmitted as T

    if not T._use_transmitted_accel():
        pytest.skip("the transmitted accelerator is not built")
    _check_transmitted_grid(driver, _T_LADDER)


def test_the_transmitted_projection_and_plan_in_cxx_alone_are_pythons(driver):
    """Both directions' projected tables over the grid `get_grid_below_above`
    keys and fills (the role-order kernel, with the downward table the
    upward one's reciprocity transpose), and `serve_plan`'s cross-medium
    extents and refusals, as the executables compute them."""
    from momwire import _below_interface as bi
    from momwire import _sommerfeld_transmitted as T
    from momwire import _below_geometry as _bg
    from momwire._sommerfeld_below import lambda_medium

    if not T._use_transmitted_accel():
        pytest.skip("the transmitted accelerator is not built")
    eps, k2 = _SOIL, _K2
    omega = k2 * 299792458.0
    k_m = T.k_medium(eps, k2)
    rng = np.random.default_rng(1718)
    above = np.column_stack(
        [rng.uniform(-3, 3, 7), rng.uniform(-3, 3, 7), rng.uniform(0.2, 6, 7)]
    )
    below = np.column_stack(
        [rng.uniform(-3, 3, 5), rng.uniform(-3, 3, 5), np.full(5, -0.15)]
    )
    t_a = rng.normal(size=(7, 3))
    t_b = rng.normal(size=(5, 3))
    seg = np.zeros((1, 3))
    plan = bi.serve_plan(
        0.0,
        seg,
        seg,
        np.arange(1),
        above,
        below,
        k2,
        k_m,
        crossing=False,
        pair_extents=_bg.pair_extents_below,
    )
    req = (
        "plan "
        + _hexs([0.0, k2, k_m.real, k_m.imag, 7, 5])
        + " "
        + _hexs(above.ravel())
    )
    req += " " + _hexs(below.ravel())
    grid_args = [
        eps.real,
        eps.imag,
        k2,
        plan["r_cross_max"],
        plan["zp_min"],
        plan["zp_max"],
    ]
    grid_args += [omega, T._MU0, plan["r_cross_min"]]
    g = T.get_grid_below_above(
        eps,
        k2,
        plan["r_cross_max"],
        plan["zp_min"],
        plan["zp_max"],
        omega,
        r_min=plan["r_cross_min"],
    )
    pts_a = " ".join(_hexs([*p, *t]) for p, t in zip(above, t_a, strict=True))
    pts_b = " ".join(_hexs([*p, *t]) for p, t in zip(below, t_b, strict=True))
    reqs = [req]
    for tr in (0, 1):
        head = _hexs(grid_args + [0.0, k2, k_m.real, k_m.imag, tr, 7, 5])
        reqs.append(f"proj {head} {pts_a} {pts_b}")
    lines = _transmitted_driver(driver, reqs)
    tok = lines[0].split()
    assert tok[0] == "plan", lines[0]
    want = [plan["r_cross_max"], plan["r_cross_min"], plan["zp_min"], plan["zp_max"]]
    assert np.array_equal(_floats(tok[1:]), np.array(want))
    up = T.transmitted_field_proj_below_to_above(
        above, t_a, below, t_b, 0.0, k2, k_m, g
    )
    down = T.transmitted_field_proj_above_to_below(
        below, t_b, above, t_a, 0.0, k2, k_m, g
    )
    for line, want in zip(lines[1:], (up, down.T), strict=True):
        tok = line.split()
        assert tok[:2] == ["proj", "-"], line[:80]
        assert np.array_equal(_floats(tok[2:]), want.view(np.float64).ravel())
    # a source past the ladder's reach refuses by name, where Python raises
    deep = below.copy()
    deep[0, 2] = -0.25 * lambda_medium(eps, k2) - 0.1
    with pytest.raises(ValueError):
        bi.serve_plan(
            0.0,
            seg,
            seg,
            np.arange(1),
            above,
            deep,
            k2,
            k_m,
            crossing=False,
            pair_extents=_bg.pair_extents_below,
        )
    req = (
        "plan "
        + _hexs([0.0, k2, k_m.real, k_m.imag, 7, 5])
        + " "
        + _hexs(above.ravel())
    )
    (line,) = _transmitted_driver(driver, [req + " " + _hexs(deep.ravel())])
    assert line == "refused buried-depth", line


@pytest.mark.slow  # median 23.8 s on the PR lane at 0.111.0
def test_the_transmitted_plan_and_projection_past_the_old_cap_are_pythons(driver):
    """momwire#2214 in the executables: a detached pair set 3 lambda_p out is
    planned and projected as Python plans and projects it (`r_bucket` keys
    and tabulates the grid the same way on both sides), and one past the
    8 lambda_p cap is refused by the same name Python's sentence carries."""
    from momwire import _below_interface as bi
    from momwire import _sommerfeld_transmitted as T
    from momwire import _below_geometry as _bg

    if not T._use_transmitted_accel():
        pytest.skip("the transmitted accelerator is not built")
    eps, k2 = _SOIL, _K2
    omega = k2 * 299792458.0
    k_m = T.k_medium(eps, k2)
    lam = 2.0 * np.pi / k2
    rng = np.random.default_rng(2214)
    x0 = 3.0 * lam
    above = np.column_stack(
        [x0 + rng.uniform(-2, 2, 6), rng.uniform(-2, 2, 6), rng.uniform(1.0, 3.0, 6)]
    )
    below = np.column_stack(
        [rng.uniform(-2, 2, 4), rng.uniform(-2, 2, 4), np.full(4, -0.3)]
    )
    t_a = rng.normal(size=(6, 3))
    t_b = rng.normal(size=(4, 3))
    seg = np.zeros((1, 3))

    def plan_of(ab):
        return bi.serve_plan(
            0.0,
            seg,
            seg,
            np.arange(1),
            ab,
            below,
            k2,
            k_m,
            crossing=False,
            pair_extents=_bg.pair_extents_below,
        )

    def plan_req(ab):
        return (
            "plan "
            + _hexs([0.0, k2, k_m.real, k_m.imag, len(ab), len(below)])
            + " "
            + _hexs(ab.ravel())
            + " "
            + _hexs(below.ravel())
        )

    plan = plan_of(above)
    assert plan["r_cross_max"] > T._R_EDGE_LAMBDA_P * lam
    grid_args = [eps.real, eps.imag, k2, plan["r_cross_max"], plan["zp_min"]]
    grid_args += [plan["zp_max"], omega, T._MU0, plan["r_cross_min"]]
    g = T.get_grid_below_above(
        eps,
        k2,
        plan["r_cross_max"],
        plan["zp_min"],
        plan["zp_max"],
        omega,
        r_min=plan["r_cross_min"],
    )
    pts_a = " ".join(_hexs([*p, *t]) for p, t in zip(above, t_a, strict=True))
    pts_b = " ".join(_hexs([*p, *t]) for p, t in zip(below, t_b, strict=True))
    head = _hexs(grid_args + [0.0, k2, k_m.real, k_m.imag, 0, 6, 4])
    lines = _transmitted_driver(
        driver, [plan_req(above), f"proj {head} {pts_a} {pts_b}"]
    )
    tok = lines[0].split()
    assert tok[0] == "plan", lines[0]
    want = [plan["r_cross_max"], plan["r_cross_min"], plan["zp_min"], plan["zp_max"]]
    assert np.array_equal(_floats(tok[1:]), np.array(want))
    up = T.transmitted_field_proj_below_to_above(
        above, t_a, below, t_b, 0.0, k2, k_m, g
    )
    tok = lines[1].split()
    assert tok[:2] == ["proj", "-"], lines[1][:80]
    assert np.array_equal(_floats(tok[2:]), up.view(np.float64).ravel())

    far = above.copy()
    far[:, 0] += 5.5 * lam
    with pytest.raises(ValueError, match="8 free-space wavelengths"):
        plan_of(far)
    (line,) = _transmitted_driver(driver, [plan_req(far)])
    assert line == "refused buried-cross-range", line
