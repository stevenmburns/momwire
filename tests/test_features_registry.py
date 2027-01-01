"""The experimental-feature registry (`momwire._features`) and the support
hierarchy (`support/hierarchy.toml`).

What is held here:

- every feature is off by default except the promoted ones (``default``),
  which are on where certified and turned off by the keyword False or the
  variable "0"; each is named ``MOMWIRE_X_<NAME>``, with a reach inside the
  hierarchy and a kind the split rule knows;
- the TOML and the module carry the same levels in the same order, and every
  CI job is either under a level or listed as unassigned;
- the keyword wins over the environment, and an alias is honoured;
- `current_level` / `certified` place each context where the hierarchy says;
- a native feature outside its reach refuses, a Python one runs;
- line 2 of a printout names the features that are on where their default
  is off, and ONLY then: with every flag at its default the printout is the
  one the golden corpus froze;
- a standalone executable runs exactly the features it carries whose reach
  covers its level, and refuses every other one in the registry's sentence.
"""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
from pathlib import Path

import pytest

from momwire import _features as F
from momwire.dropin.nec5 import _printout

ROOT = Path(__file__).resolve().parents[1]
HIERARCHY = ROOT / "support" / "hierarchy.toml"
WORKFLOWS = ROOT / ".github" / "workflows"
EXE_SOURCE = ROOT / "standalone" / "momwire_razor2p.cpp"
# The executables' registry tables, generated from the registry
# (scripts/gen_exe_features_header.py; tests/test_exe_features_header.py).
EXE_TABLES = ROOT / "standalone" / "exe_features.h"


@pytest.fixture
def no_features(monkeypatch):
    """Every feature variable (and alias) unset."""
    for f in F.FEATURES.values():
        for var in (f.env, *f.aliases):
            monkeypatch.delenv(var, raising=False)
    for r in F.RETIRED.values():
        monkeypatch.delenv(r.env, raising=False)
    return monkeypatch


def _load_toml():
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10: the floor, not a CI lane
        tomllib = pytest.importorskip("tomli")
    return tomllib.loads(HIERARCHY.read_text(encoding="utf-8"))


# --- the registry -------------------------------------------------------------


def test_every_default_is_off_but_the_promoted_ones(no_features):
    assert F.active() == []
    for name, f in F.FEATURES.items():
        assert F.enabled(name) is (f.default and F.certified(name)), name
        assert F.default_on(name) is (f.default and F.certified(name)), name
    # 2026-11-15 (Steve): momwire#1860's L1 and L2. L5 stays opt-in, and B1
    # is held back (its measured drift is over its declared bound).
    # 2026-11-28 (Steve, momwire#2187): bs2's kcl_nullspace.
    # 2026-12-08 (Steve, momwire#2298): B1, the converged rule.
    # 2026-12-09 (Steve, momwire#1173): the crossing table, size-scoped.
    # 2026-12-27 (Steve, momwire#2494): the exact kernel at bends.
    assert {n for n, f in F.FEATURES.items() if f.default} == {
        "factored_columns",
        "height_sheet_recal",
        "kcl_nullspace",
        "crossing_above_rule",
        "crossing_cheb",
        "bend_exact_kernel",
    }


def test_a_promoted_feature_meets_the_default_bar():
    # On by default only where it reaches every Python and drop-in route
    # (levels 1..macos), and only when it moves an answer no further than a
    # printout shows.
    # One that corrects the default answer (`corrects`, momwire#2298) moves it
    # by the old route's error, toward the converged answer: its drift is that
    # error, past the bar by design, and it is never a pragma.
    for f in F.FEATURES.values():
        if f.default:
            assert f.reach >= F._level("macos"), f
            assert f.drift <= F.DEFAULT_DRIFT_MAX or f.corrects, f
            assert f.offer and f.kwarg, f
        if f.corrects:
            # promoted or still opt-in (momwire#2407); never a pragma
            assert not f.pragma, f
            assert not F.pragma_eligible(f.name), f


def test_the_corrections_are_the_maintainers_calls():
    # momwire#2298 and momwire#2494 (Steve 12-27): the promotions past
    # DEFAULT_DRIFT_MAX; momwire#2407: an opt-in correction (Steve 12-18).
    # Each by the maintainer's call; another needs its own.
    assert {n: f.corrects for n, f in F.FEATURES.items() if f.corrects} == {
        "crossing_above_rule": 2298,
        "feed_break": 2407,
        "feed_gap": 2407,
        "bend_exact_kernel": 2494,
    }
    assert F.FEATURES["bend_exact_kernel"].default
    assert not F.FEATURES["feed_break"].default
    assert not F.FEATURES["feed_gap"].default
    assert F.FEATURES["crossing_above_rule"].drift > F.DEFAULT_DRIFT_MAX
    assert F.FEATURES["bend_exact_kernel"].drift > F.DEFAULT_DRIFT_MAX


@pytest.mark.parametrize(
    "name",
    [
        "factored_columns",
        "height_sheet_recal",
        "kcl_nullspace",
        "crossing_above_rule",
        "crossing_cheb",
        "bend_exact_kernel",
    ],
)
def test_a_promoted_feature_is_turned_off_by_the_keyword_or_the_variable(
    no_features, name
):
    f = F.FEATURES[name]
    assert F.enabled(name) is True
    assert F.enabled(name, False) is False
    assert F.enabled(name, True) is True
    for off in ("0", "false", "no", "off"):
        no_features.setenv(f.env, off)
        assert F.enabled(name) is False, off
        assert F.enabled(name, True) is True
        assert F.active() == [] and F.stamp() == ""
    no_features.setenv(f.env, " ")  # blank is unset: the default
    assert F.enabled(name) is True
    no_features.setenv(f.env, "1")
    assert F.enabled(name) is True
    # On is its default, so line 2 does not name it.
    assert F.active() == [name] and F.stamp() == "" and F.stamp("dropin") == ""


def test_a_promoted_feature_is_off_by_default_outside_its_reach(no_features):
    # The nec42-sinusoidal executable's level (10) is past reach 9: no
    # default there, and asking still refuses (a native feature). The
    # nec2c-sinusoidal one (momwire#2065) is deeper still, the deepest.
    assert F.current_level("exe", basis="nec42-sinusoidal") == F._level(
        "exe-nec42-sinusoidal"
    )
    assert F.current_level("exe", basis="nec2c-sinusoidal") == len(F.LEVELS)
    f = F.FEATURES["factored_columns"]
    assert (
        f.default and f.reach < F._level("exe-nec42-sinusoidal") and f.kind == "native"
    )
    for basis in ("nec42-sinusoidal", "nec2c-sinusoidal"):
        assert F.certified("factored_columns", "exe", basis=basis) is False


def test_the_env_names_follow_the_pattern():
    for name, f in F.FEATURES.items():
        assert f.name == name
        assert re.fullmatch(r"[a-z][a-z0-9_]*", name)
        assert f.env == F.ENV_PREFIX + name.upper()
        for alias in f.aliases:
            assert alias.startswith("MOMWIRE_") and not alias.startswith(F.ENV_PREFIX)


def test_reach_kind_and_dates_are_valid():
    import datetime

    for f in F.FEATURES.values():
        assert 1 <= f.reach <= len(F.LEVELS), f
        assert f.kind in F.KINDS, f
        assert f.issue > 0
        datetime.date.fromisoformat(f.since)
        assert f.stable == (f.reach == len(F.LEVELS))


def test_family_rows_are_data_within_their_feature():
    # `Feature.families` (momwire#2063 step 4): one row per family the feature
    # names, each reaching no further and drifting no more than the feature,
    # which is the widest and worst of them. A deprecated spelling is no
    # feature's name, keyword or variable.
    import math

    for f in F.FEATURES.values():
        solvers = [r.solver for r in f.families]
        assert len(set(solvers)) == len(solvers), f.name
        assert set(solvers) <= set(f.solvers), f.name
        for r in f.families:
            assert 1 <= r.reach <= f.reach, (f.name, r)
            assert r.kind in F.KINDS, (f.name, r)
            assert math.isfinite(r.drift) and 0.0 <= r.drift <= f.drift, (f.name, r)
        if f.families and set(solvers) == set(f.solvers):
            assert f.reach == max(r.reach for r in f.families), f.name
            assert f.drift == max(r.drift for r in f.families), f.name


def test_every_offered_feature_carries_its_front_end_fields():
    # momwire#1869: a front end derives its switch from these, so an offered
    # feature must say what to show and how far it moves the answer.
    import math

    for f in F.FEATURES.values():
        assert isinstance(f.offer, bool), f
        assert math.isfinite(f.drift) and f.drift >= 0.0, f
        if f.offer:
            assert f.label and f.summary and f.kwarg, f
            assert "(faster)" not in f.label, f


def _exe_table():
    """`EXE_FEATURES` in the executables' main: {name: (reach, default)}."""
    src = EXE_TABLES.read_text(encoding="utf-8")
    table = re.search(r"const ExeFeature EXE_FEATURES\[\] = \{(.*?)\n\};", src, re.S)
    assert table is not None
    rows = re.findall(r'\{"([a-z0-9_]+)", (\d+), (true|false)\}', table[1])
    assert len(rows) == table[1].count("{"), table[1]
    return {n: (int(r), d == "true") for n, r, d in rows}


def _exe_features():
    """`EXE_FEATURES` in the executables' main: {name: reach}."""
    return {n: r for n, (r, _d) in _exe_table().items()}


def test_a_launcher_default_exception_is_the_registrys_and_only_that():
    """The executables' main runs a feature past its reach only where
    `EXE_LAUNCHER_DEFAULTS` names it (momwire#2065): today NEC-2's end cap,
    on the nec2c-sinusoidal executable alone, under its dialect's guard."""
    src = EXE_SOURCE.read_text(encoding="utf-8")
    body = re.search(r"bool feature_runs_here\(.*?\n\}", src, re.S)
    assert body is not None
    carved = set(re.findall(r'if \(name == "([a-z0-9_]+)"\) return true;', body[0]))
    assert carved == set(F.EXE_LAUNCHER_DEFAULTS)
    assert "#if MW_EXE_DIALECT_NEC2" in body[0]
    ids = [lvl.id for lvl in F.LEVELS]
    for name, level in F.EXE_LAUNCHER_DEFAULTS.items():
        assert level in ids
        # an exception, not a reach: the level lies past the feature's reach
        assert ids.index(level) + 1 > F.FEATURES[name].reach
        assert name not in _exe_table()


def test_the_executables_defaults_are_the_registrys():
    assert {n: d for n, (_r, d) in _exe_table().items()} == {
        n: F.FEATURES[n].default for n in _exe_table()
    }


def test_the_cxx_routes_request_the_registrys_defaults():
    # `default_requested()` in the near-interface evaluator seeds every C++
    # route (an executable, a Python-free test driver, an in-process seam)
    # with the default-on levers, so those routes fill as Python does by
    # default. A promotion that edits the registry alone would leave the C++
    # routes filling the old way; this holds the two lists equal.
    src = (ROOT / "src" / "momwire" / "_near_interface_eval.cpp").read_text(
        encoding="utf-8"
    )
    body = re.search(r"Features default_requested\(\) \{(.*?)\n\}", src, re.S)
    assert body, "default_requested() not found in _near_interface_eval.cpp"
    seeded = set(re.findall(r"f\.(\w+) = true;", body.group(1)))
    assert seeded == {n for n, f in F.FEATURES.items() if f.default}


def test_the_executables_carry_exactly_the_features_that_reach_them():
    # The executables refuse by a generic scan except for the features their
    # C++ route carries (EXE_FEATURES), so a feature that reaches an
    # executable's level must be in that table, at the registry's reach, and
    # one in the table must reach one.
    first_exe = F._level("exe-nec5-bs2-razor2p-windows")
    reaching = {n: f.reach for n, f in F.FEATURES.items() if f.reach >= first_exe}
    assert _exe_features() == reaching


def test_the_executables_levels_are_the_registrys():
    # `exe_level()` in the executables' main, per build: each return's level
    # numbers, in order, are the levels its comment names.
    src = EXE_SOURCE.read_text(encoding="utf-8")
    body = re.search(r"int exe_level\(\) \{(.*?)\n\}", src, re.S)
    assert body is not None
    ids = re.findall(r"exe-[a-z0-9-]+", body[1])
    numbers = [
        int(x)
        for stmt in re.findall(r"return ([^;]*);", body[1])
        for x in re.findall(r"\d+", stmt)
    ]
    assert [F._level(i) for i in ids] == numbers
    assert set(ids) == {L.id for L in F.LEVELS if L.id.startswith("exe-")}


def test_a_basis_only_executable_feature_is_carried_and_names_a_basis():
    # `EXE_FEATURE_BASES`: a carried feature only one formulation's route
    # runs (crossing_anchors, razor2p's fill; nec5-bs2 shares its levels and
    # refuses it; crossing_cheb has a route on both, so no row). Each row
    # names a carried feature and a basis an executable is built as
    # (CMakeLists.txt's MW_EXE_BASIS_NAME, or the main's default).
    src = EXE_TABLES.read_text(encoding="utf-8")
    table = re.search(
        r"const char \*const EXE_FEATURE_BASES\[\]\[2\] = \{(.*?)\n\};", src, re.S
    )
    assert table is not None
    rows = re.findall(r'\{"([a-z0-9_]+)", "([a-z0-9-]+)"\}', table[1])
    assert len(rows) == table[1].count("{"), table[1]
    assert dict(rows) == {"crossing_anchors": "razor2p"} == F.EXE_FEATURE_BASES
    cmake = (ROOT / "standalone" / "CMakeLists.txt").read_text(encoding="utf-8")
    bases = set(re.findall(r'MW_EXE_BASIS_NAME="([a-z0-9-]+)"', cmake))
    main = EXE_SOURCE.read_text(encoding="utf-8")
    bases |= set(re.findall(r'#define MW_EXE_BASIS_NAME "([a-z0-9-]+)"', main))
    for name, basis in rows:
        assert name in _exe_features() and name in F.FEATURES, name
        assert basis in bases, (basis, bases)


def test_the_executables_carry_no_per_family_reuse_variable():
    # The one switch is read from one slot by every route (momwire#2063 step
    # 4); the per-family spellings were removed in 0.100.0.
    src = EXE_SOURCE.read_text(encoding="utf-8")
    assert "EXE_PARTS" not in src
    assert "REUSE_ALIASES" not in src and "reuse_alias" not in src
    assert not any(hasattr(r, "alias") for f in F.FEATURES.values() for r in f.families)
    # Every route that reads the switch reads its one slot.
    ni = (ROOT / "src" / "momwire" / "_near_interface_eval.h").read_text(
        encoding="utf-8"
    )
    assert "bool offset_reuse" not in ni and "bool razor_pair_reuse" not in ni
    for core in ("_nec5_bspline_printout_core.cpp", "_nec5_razor_seam_core.cpp"):
        text = (ROOT / "src" / "momwire" / core).read_text(encoding="utf-8")
        assert "requested_features().pair_reuse" in text, core


def test_the_kwarg_overrides_the_env(no_features):
    no_features.setenv("MOMWIRE_X_PAIR_REUSE", "1")
    assert F.enabled("pair_reuse") is True
    assert F.enabled("pair_reuse", False) is False
    no_features.setenv("MOMWIRE_X_PAIR_REUSE", "0")
    assert F.enabled("pair_reuse") is False
    assert F.enabled("pair_reuse", True) is True


@pytest.mark.parametrize("value", ["1", "true", "YES", " on "])
def test_the_on_values(no_features, value):
    no_features.setenv("MOMWIRE_X_PAIR_REUSE", value)
    assert F.active() == ["pair_reuse"]


@pytest.mark.parametrize("value", ["", "0", "false", "no", "off", "2"])
def test_the_off_values(no_features, value):
    no_features.setenv("MOMWIRE_X_PAIR_REUSE", value)
    assert F.active() == []


def test_an_alias_is_honoured_and_the_canonical_name_wins(no_features):
    no_features.setenv("MOMWIRE_EXACT_KERNEL_SERIES", "1")
    assert "exact_kernel_series" in F.active()
    no_features.setenv("MOMWIRE_X_EXACT_KERNEL_SERIES", "0")
    assert "exact_kernel_series" not in F.active()


def test_the_removed_reuse_variables_are_inert(no_features):
    """MOMWIRE_X_OFFSET_REUSE and MOMWIRE_X_RAZOR_PAIR_REUSE (removed in
    0.100.0) and MOMWIRE_X_CROSS_TRIPLE_REUSE (folded before any release,
    momwire#2237) decide nothing: the registry, a bs2 solver and line 2 read
    only MOMWIRE_X_PAIR_REUSE."""
    from momwire.bspline import BSplineSolver

    wire = [[[0.0, -2.5, 10.0], [0.0, 2.5, 10.0]]]
    kw = dict(wires=wire, n_per_edge_per_wire=[[21]], wire_radius=1e-3)
    no_features.setattr(F, "_removed_env_warned", True)  # the note: its own test
    for var in F.REMOVED_ENV:
        no_features.setenv(var, "1")
        assert F.active() == []
        assert not F.enabled("pair_reuse", solver="bspline")
        assert not F.enabled("pair_reuse", solver="razor")
        assert BSplineSolver(**kw)._offset_reuse is False
        assert BSplineSolver(**kw)._reuse_on is False
        no_features.delenv(var)


# --- the hierarchy ------------------------------------------------------------


def test_the_toml_and_the_module_carry_the_same_levels():
    levels = _load_toml()["level"]
    assert [(lv["id"], lv["description"]) for lv in levels] == [
        (lv.id, lv.description) for lv in F.LEVELS
    ]
    for lv in levels:
        assert set(lv) == {"id", "description", "jobs"}, lv["id"]
        # ak-linux-sse2 names none: no job runs the Python suite on the sse2
        # variant yet (the nightly's sse2 rotation, rollout step 5).
        assert lv["jobs"] or lv["id"] == "ak-linux-sse2", lv["id"]


def _workflow_jobs():
    """Every ``<file>:<job id>`` under .github/workflows, read off the
    two-space-indented keys of each file's top-level ``jobs:`` block."""
    jobs = set()
    for path in sorted(WORKFLOWS.glob("*.yml")):
        in_jobs = False
        for line in path.read_text(encoding="utf-8").splitlines():
            if re.match(r"^\S", line):
                in_jobs = line.rstrip() == "jobs:"
                continue
            m = re.match(r"^  ([A-Za-z0-9_-]+):\s*(#.*)?$", line)
            if in_jobs and m:
                jobs.add(f"{path.name}:{m.group(1)}")
    return jobs


def test_every_ci_job_is_placed_once_or_unassigned():
    data = _load_toml()
    assigned = [job for lv in data["level"] for job in lv["jobs"]]
    unassigned = set(data["unassigned"])
    jobs = _workflow_jobs()
    assert jobs, "no workflow jobs read"
    assert set(assigned) | unassigned == jobs
    assert not set(assigned) & unassigned
    # A job sits under two levels only when it is a matrix over platforms.
    twice = {j for j in assigned if assigned.count(j) > 1}
    assert twice <= {"wheels.yml:wheel_smoke"}, twice


@pytest.mark.parametrize(
    ("context", "platform", "basis", "variant", "level"),
    [
        ("python", "linux", None, "avx2", 1),
        ("python", "linux", None, "sse2", 2),
        ("python", "linux", None, "legacy", 2),
        ("python", "linux", None, None, 2),  # no accelerator: pure Python
        ("python", "win32", None, "avx2", 3),
        ("python", "win32", None, "sse2", 3),
        ("python", "darwin", None, "legacy", 5),
        ("dropin", "linux", None, "avx2", 4),
        ("dropin", "linux", None, "sse2", 4),
        ("dropin", "win32", None, None, 4),
        ("dropin", "darwin", None, None, 5),
        ("exe", "win32", "razor2p", None, 6),
        ("exe", "win32", "bspline_nec5", None, 6),
        ("exe", "linux", "razor2p", None, 8),
        ("exe", "darwin", "bspline_nec5", None, 8),
        ("exe", "linux", "bspline_nec42", None, 9),
        ("exe", "win32", "sin42", None, 10),
        # the long forms (momwire#1831)
        ("exe", "win32", "nec5-razor2p", None, 6),
        ("exe", "linux", "nec5-bs2", None, 8),
        ("exe", "darwin", "nec42-bs2", None, 9),
        ("exe", "linux", "nec42-sinusoidal", None, 10),
    ],
)
def test_current_level(context, platform, basis, variant, level):
    kw = dict(basis=basis, platform=platform, variant=variant)
    assert F.current_level(context, **kw) == level
    assert F.certified("transmitted_anchors", context, **kw) == (level <= 1)


def test_the_mingw_executable_has_its_own_level():
    # The single-file MinGW-w64 build (Steve, 2026-11-17): its own level,
    # directly after the MSVC executables', whichever basis it is built as.
    msvc = F._level("exe-nec5-bs2-razor2p-windows")
    mingw = F._level("exe-nec5-bs2-razor2p-windows-mingw")
    assert mingw == msvc + 1
    for basis in ("razor2p", "bspline_nec5", "nec5-razor2p", "nec5-bs2"):
        kw = dict(basis=basis, platform="win32")
        assert F.current_level("exe", **kw) == msvc
        assert F.current_level("exe", **kw, toolchain="mingw") == mingw
    # Only the Windows nec5 executables split: the toolchain moves no other.
    assert F.current_level(
        "exe", basis="razor2p", platform="linux", toolchain="mingw"
    ) == F._level("exe-nec5-bs2-razor2p-linux-macos")
    assert F.current_level(
        "exe", basis="sin42", platform="win32", toolchain="mingw"
    ) == F._level("exe-nec42-sinusoidal")


def test_the_mingw_executable_keeps_what_the_msvc_one_runs():
    # A level of its own must not change what the preview answers: every
    # feature certified on the MSVC executables is certified on it, so the
    # default-on levers stay on and its printouts stay the launcher's.
    kw = dict(basis="razor2p", platform="win32")
    for name in _exe_features():
        assert F.certified(name, "exe", **kw), name
        assert F.certified(name, "exe", **kw, toolchain="mingw"), name


def _exe_level_returns():
    """`exe_level()`'s {level id: the number its return states}."""
    src = EXE_SOURCE.read_text(encoding="utf-8")
    body = re.search(r"int exe_level\(\) \{(.*?)\n\}", src, re.S)
    assert body is not None
    pairs = re.findall(r"return (\d+);\s*// (exe-[a-z0-9-]+)", body[1])
    return {level: int(number) for number, level in pairs}


def test_every_carried_feature_reaches_the_linux_and_macos_executables():
    # Every row of `EXE_FEATURES` is carried by the nec5 executables on Linux
    # and macOS, whose level is deeper than both Windows builds'. A reach
    # below it refuses the feature there. The two tables are held equal
    # elsewhere, so a row left behind by a re-rank passes that test when it is
    # wrong in both: this one holds each table to the level itself.
    level_id = "exe-nec5-bs2-razor2p-linux-macos"
    level = F._level(level_id)
    assert _exe_level_returns()[level_id] == level
    assert level > F._level("exe-nec5-bs2-razor2p-windows-mingw")
    carried = _exe_features()
    assert carried
    for name, reach in carried.items():
        assert reach >= level, f"EXE_FEATURES: {name} stops short of {level_id}"
        assert F.FEATURES[name].reach >= level, f"registry: {name}"
        for platform in ("linux", "darwin"):
            kw = dict(basis="razor2p", platform=platform)
            assert F.certified(name, "exe", **kw), (name, platform)


def test_the_level_numbers_follow_the_ids():
    assert [F._level(lv.id) for lv in F.LEVELS] == list(range(1, len(F.LEVELS) + 1))


def test_the_default_variant_is_the_loaded_one(monkeypatch):
    from momwire import _accel

    for loaded, level in (("avx2", 1), ("sse2", 2), (None, 2)):
        monkeypatch.setattr(_accel, "VARIANT", loaded)
        assert F.current_level("python", platform="linux") == level


# --- the split rule -------------------------------------------------------------


def test_a_native_feature_outside_its_reach_refuses(no_features, monkeypatch):
    monkeypatch.setitem(
        F.FEATURES,
        "probe",
        F.Feature("probe", 1, "MOMWIRE_X_PROBE", "native", 1, "2026-11-06"),
    )
    no_features.setenv("MOMWIRE_X_PROBE", "1")
    # The drop-in is past reach 1 on every platform.
    with pytest.raises(F.FeatureNotCertified, match=r"^probe is not certified"):
        F.enabled("probe", context="dropin")
    assert F.enabled("probe", False, context="dropin") is False


def test_a_python_feature_outside_its_reach_runs(no_features):
    no_features.setenv("MOMWIRE_X_TRANSMITTED_ANCHORS", "1")
    assert F.FEATURES["transmitted_anchors"].kind == "python"
    assert F.enabled("transmitted_anchors", context="dropin") is True


# --- the stamp ------------------------------------------------------------------


def _bare_stamp(basis):
    """Line 2 as main writes it: no feature tail."""
    version = _printout._momwire_version()
    variant = _printout._accelerator_variant()
    return f" momwire {version} {basis} {variant}"


def _assert_stamped(line, basis, tail):
    """Line 2 with a feature ``tail``: the tail whole, and the basis cut to
    keep the line within its columns. How far it is cut depends on the
    variant label, which differs by platform (macOS's is longer than
    Linux's), so the test does not name the cut."""
    version = _printout._momwire_version()
    variant = _printout._accelerator_variant()
    assert len(line) <= _printout._STAMP_COLUMNS
    head, sep, rest = line.partition(f" {variant} ")
    assert sep and rest == tail, line
    prefix = f" momwire {version} "
    assert head.startswith(prefix), line
    name = head[len(prefix) :]
    assert name and basis.startswith(name), line


def test_the_stamp_shows_only_when_a_feature_is_on(no_features):
    assert F.stamp() == "" and F.stamp("dropin") == ""
    assert _printout.engine_stamp("sg") == _bare_stamp("sg")
    no_features.setenv("MOMWIRE_X_TRANSMITTED_ANCHORS", "1")
    # The drop-in is past reach 1 everywhere, so the platform is named.
    with F.context_scope("dropin"):
        assert F.stamp() == "+transmitted_anchors uncertified on this platform"
        _assert_stamped(
            _printout.engine_stamp("sg"),
            "sg",
            "+transmitted_anchors uncertified on this platform",
        )
        # bs2 does not honour it (momwire#2354), so its line 2 names nothing
        assert _printout.engine_stamp("bs2") == _bare_stamp("bs2")
    # Outside a drop-in entry the route is Python's: level 1 on Linux avx2.
    plain = (
        "" if F.certified("transmitted_anchors") else " uncertified on this platform"
    )
    assert F.stamp() == "+transmitted_anchors" + plain
    no_features.setenv("MOMWIRE_X_PAIR_REUSE", "1")
    assert (
        F.stamp("dropin")
        == "+pair_reuse+transmitted_anchors uncertified on this platform"
    )


def test_the_dropin_entry_runs_as_the_dropin(no_features):
    from momwire.dropin.nec5 import _shell

    no_features.setenv("MOMWIRE_X_TRANSMITTED_ANCHORS", "1")
    deck = (ROOT / "tests" / "fixtures" / _GOLDEN_CASES[0][0]).read_text("latin-1")
    line2 = _shell.render(deck, basis="sg").split("\n")[1]
    _assert_stamped(line2, "sg", "+transmitted_anchors uncertified on this platform")


def test_a_long_basis_keeps_the_feature_tail(no_features):
    no_features.setenv("MOMWIRE_X_TRANSMITTED_ANCHORS", "1")
    with F.context_scope("dropin"):
        line = _printout.engine_stamp("b" * 200)
    assert len(line) <= 79
    assert line.endswith(" +transmitted_anchors uncertified on this platform")


# The flags-off printout: the golden corpus (scripts/golden_printouts.py),
# whose byte gate masks line 2, plus line 2 itself held to main's form.
_GOLDEN_CASES = [
    ("eznec/decks/0036_dipole-in-free-space.nec", "bs2"),
    ("eznec/decks/0036_dipole-in-free-space.nec", "razor2p"),
]


def _golden_module():
    spec = importlib.util.spec_from_file_location(
        "golden_printouts", ROOT / "scripts" / "golden_printouts.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(("deck", "basis"), _GOLDEN_CASES)
def test_the_flag_off_printout_is_unchanged(no_features, deck, basis):
    from golden_compare import undefined_blanked
    from threadpoolctl import threadpool_limits

    from momwire.dropin.nec5 import _shell

    G = _golden_module()
    assert (deck, basis) in G.CASES
    text = _shell.read_deck(G.FIXTURES / deck)
    with threadpool_limits(limits=1):
        printout = _shell.render(text, basis=basis)
    line2 = printout.split("\n")[1]
    assert line2 == _bare_stamp(basis)
    assert "+" not in line2
    golden = G.golden_path(deck, basis).read_bytes().decode("latin-1")
    masked = G.mask_stamp(printout, basis)
    assert masked == golden or undefined_blanked(masked) == undefined_blanked(golden)


# --- the executables --------------------------------------------------------------


def test_the_exe_refusal_sentence_and_aliases_match_the_registry():
    src = EXE_SOURCE.read_text(encoding="utf-8")
    # The word is spelled P%cthon there: the no-Python build carries no
    # "python" bytes (tests/test_standalone_nopython.py).
    sentence = F.EXE_REFUSAL.format(name="%s").replace("Python", "P%cthon")
    assert re.search(
        re.escape(f'"{sentence}\\n",') + r"\s+name\.c_str\(\), 'y'\);", src
    )
    assert 'prefix = "MOMWIRE_X_"' in src
    tables = EXE_TABLES.read_text(encoding="utf-8")
    table = re.search(r"FEATURE_ALIASES\[\]\[2\] = \{(.*?)\n\};", tables, re.S)
    assert table is not None
    pairs = set(re.findall(r'\{"(MOMWIRE_[A-Z0-9_]+)", "([a-z0-9_]+)"\}', table[1]))
    assert pairs == {
        (alias, f.name) for f in F.FEATURES.values() for alias in f.aliases
    }
    # The removed variables: the exe's copy of `REMOVED_ENV`, and the one
    # sentence both name them in.
    removed = re.search(r"REMOVED_ENV\[\]\[3\] = \{(.*?)\n\};", tables, re.S)
    assert removed is not None
    rows = re.findall(
        r'\{"(MOMWIRE_[A-Z0-9_]+)", "(MOMWIRE_[A-Z0-9_]+)", "([0-9.]*)"\}', removed[1]
    )
    assert {var: (new, since) for var, new, since in rows} == F.REMOVED_ENV
    assert len(re.findall(r"\{\"MOMWIRE", removed[1])) == len(F.REMOVED_ENV)
    # The exe passes (var, since, new) in that order to the released sentence,
    # and (var, new) to the never-released one.
    assert (
        F.REMOVED_ENV_NOTE == "{var} was removed in {since} and is ignored; use {new}"
    )
    assert '"%s was removed in %s and is ignored; use %s\\n", r[0], r[2], r[1]' in src
    assert (
        F.NEVER_RELEASED_ENV_NOTE
        == "{var} was never released and is ignored; use {new}"
    )
    assert '"%s was never released and is ignored; use %s\\n", r[0], r[1]' in src
    # The retired features (`RETIRED`): the exe's copy, and the one sentence.
    assert (
        F.RETIRED_NOTE == "{name} was retired in {release} (momwire#{issue}); "
        "the option is ignored and {path} is used"
    )
    assert (
        '"%s was retired in %s (momwire#%d); the option is ignored and %s is used'
        '\\n", r.name,' in src
    )
    retired = re.search(r"RETIRED_FEATURES\[\] = \{(.*?)\n\};", tables, re.S)
    assert retired is not None
    rows = re.findall(
        r'\{"([a-z0-9_]+)", "(MOMWIRE_X_[A-Z0-9_]+)", "([0-9.]+)", (\d+), '
        r'(true|false), "([^"]*)"\}',
        retired[1],
    )
    assert rows == [
        (r.name, r.env, r.release, str(r.issue), str(r.answer).lower(), r.path)
        for r in F.RETIRED.values()
    ]
    # Both entry points refuse before anything else runs.
    assert src.count("if (const int refused = feature_refusal()) return refused;") == 2


EXE = os.environ.get("MOMWIRE_RAZOR2P_STANDALONE_EXE")
DECK = ROOT / "tests" / "fixtures" / "eznec" / "decks" / "0036_dipole-in-free-space.nec"


@pytest.mark.skipif(
    not EXE, reason="MOMWIRE_RAZOR2P_STANDALONE_EXE does not name a built executable"
)
@pytest.mark.parametrize(
    ("var", "name"),
    [
        ("MOMWIRE_X_NEC2_END_CAP", "nec2_end_cap"),
        ("MOMWIRE_X_NOT_YET_REGISTERED", "not_yet_registered"),
        ("MOMWIRE_RAZOR_CXX", "razor_cxx"),
        # momwire#1454: the C++ route carries it, but its reach is level 1.
        ("MOMWIRE_X_EXACT_KERNEL_SERIES", "exact_kernel_series"),
        ("MOMWIRE_EXACT_KERNEL_SERIES", "exact_kernel_series"),
        # momwire#1338: a drop-in feature; there is no C++ sector route.
        ("MOMWIRE_X_ROTATIONAL_SYMMETRY", "rotational_symmetry"),
    ],
)
def test_the_exe_refuses_a_feature(tmp_path, var, name):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(F.ENV_PREFIX)
        and k not in {a for f in F.FEATURES.values() for a in f.aliases}
    }
    env[var] = "1"
    out = tmp_path / "out.txt"
    r = subprocess.run(
        [EXE, str(DECK), str(out)], env=env, capture_output=True, text=True, timeout=120
    )
    assert r.returncode == 2
    assert r.stderr == F.EXE_REFUSAL.format(name=name) + "\n"
    assert not out.exists()
    # Off is off: the same call with the variable at 0 answers the deck.
    env[var] = "0"
    r = subprocess.run(
        [EXE, str(DECK), str(out)], env=env, capture_output=True, text=True, timeout=120
    )
    assert r.returncode == 0, r.stderr
    assert out.read_bytes()


@pytest.mark.skipif(
    not EXE, reason="MOMWIRE_RAZOR2P_STANDALONE_EXE does not name a built executable"
)
def test_the_exe_runs_the_features_it_carries(tmp_path):
    # nec5-razor2p's executable carries momwire#1860's levers: each runs,
    # and line 2 names the ones on in registry order, as Python's stamp does
    # (reach 9 covers the drop-in, so no "uncertified" either side).
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(F.ENV_PREFIX)
        and k not in {a for f in F.FEATURES.values() for a in f.aliases}
    }
    out = tmp_path / "out.txt"
    r = subprocess.run(
        [EXE, str(DECK), str(out)], env=env, capture_output=True, text=True, timeout=120
    )
    assert r.returncode == 0, r.stderr
    bare = out.read_bytes().decode("latin-1").splitlines()[1]
    assert "+" not in bare
    for name in ("crossing_sheet_retune", "factored_columns"):
        env[F.FEATURES[name].env] = "1"
    out.unlink()
    r = subprocess.run(
        [EXE, str(DECK), str(out)], env=env, capture_output=True, text=True, timeout=120
    )
    assert r.returncode == 0, r.stderr
    line2 = out.read_bytes().decode("latin-1").splitlines()[1]
    # The basis field gives way to the tail as Python's does (79 columns).
    # factored_columns is on by default, so it is not named (`stamp`).
    tail = " +crossing_sheet_retune"
    assert line2.endswith(tail) and "+factored_columns" not in line2
    assert bare.split()[:2] == line2.split()[:2]
    # A default-on feature turned off is accepted, and not named either.
    for name in ("crossing_sheet_retune", "factored_columns"):
        env[F.FEATURES[name].env] = "0"
    out.unlink()
    r = subprocess.run(
        [EXE, str(DECK), str(out)], env=env, capture_output=True, text=True, timeout=120
    )
    assert r.returncode == 0, r.stderr
    assert out.read_bytes().decode("latin-1").splitlines()[1] == bare


# --- the launchers' warm servers ------------------------------------------------


def test_the_warm_server_keys_carry_the_features_on(no_features):
    # A server inherits its spawning client's environment, so a warm one
    # started with no feature must not answer a call that asks for one.
    import momwire_eznec_client as ez
    import momwire_nec2c_client as n2
    import momwire_serve_client as mech

    k_ez, k_n2 = ez.config_key(None, 900.0), n2.config_key([], 900.0)
    no_features.setenv("MOMWIRE_X_CROSSING_SHEET_RETUNE", "0")
    assert (ez.config_key(None, 900.0), n2.config_key([], 900.0)) == (k_ez, k_n2)
    no_features.setenv("MOMWIRE_X_CROSSING_SHEET_RETUNE", " On ")
    on_ez = ez.config_key(None, 900.0)
    assert on_ez != k_ez and n2.config_key([], 900.0) != k_n2
    no_features.setenv("MOMWIRE_RAZOR_CXX", "1")
    assert ez.config_key(None, 900.0) not in (k_ez, on_ez)
    assert mech.feature_identity() == [
        "feature=crossing_sheet_retune",
        "feature=razor_cxx",
    ]
    # The clients' alias list is the registry's.
    assert mech.FEATURE_ALIASES == {
        a: f.name for f in F.FEATURES.values() for a in f.aliases
    }


def test_the_warm_server_keys_carry_no_retired_feature(no_features):
    # A retired feature's variable is accepted and answers as unset
    # (`_features.RETIRED`), so a call setting it, either way, reaches the
    # server every other call does. The clients' list is the registry's.
    import momwire_eznec_client as ez
    import momwire_nec2c_client as n2
    import momwire_serve_client as mech

    assert mech.FEATURE_RETIRED == set(F.RETIRED)
    base = (ez.config_key(None, 900.0), n2.config_key([], 900.0))
    for r in F.RETIRED.values():
        for value in ("1", " On ", "0", "maybe"):
            no_features.setenv(r.env, value)
            assert (ez.config_key(None, 900.0), n2.config_key([], 900.0)) == base
            assert mech.feature_identity() == []
        no_features.delenv(r.env)


def test_the_warm_server_keys_carry_no_removed_reuse_variable(no_features):
    # The per-family spellings were part of the key while they were read;
    # now they are names no server reads, and at "0" key nothing.
    import momwire_eznec_client as ez
    import momwire_serve_client as mech

    assert not hasattr(mech, "FEATURE_PARTS")
    unset = ez.config_key(None, 900.0)
    for var in ("MOMWIRE_X_OFFSET_REUSE", "MOMWIRE_X_RAZOR_PAIR_REUSE"):
        no_features.setenv(var, "0")
        assert ez.config_key(None, 900.0) == unset, var
        assert mech.feature_identity() == []
        no_features.delenv(var)


def test_the_warm_server_keys_carry_a_default_on_feature_turned_off(no_features):
    # A default-on feature is on in a server started with nothing set, so
    # its "0" (not its "1") is what must key a server of its own.
    import momwire_eznec_client as ez
    import momwire_nec2c_client as n2
    import momwire_serve_client as mech

    assert mech.FEATURE_DEFAULT_ON == {n for n, f in F.FEATURES.items() if f.default}
    base = (ez.config_key(None, 900.0), n2.config_key([], 900.0))
    no_features.setenv("MOMWIRE_X_FACTORED_COLUMNS", "1")
    assert (ez.config_key(None, 900.0), n2.config_key([], 900.0)) == base
    no_features.setenv("MOMWIRE_X_FACTORED_COLUMNS", "")
    assert (ez.config_key(None, 900.0), n2.config_key([], 900.0)) == base
    no_features.setenv("MOMWIRE_X_FACTORED_COLUMNS", "0")
    off = (ez.config_key(None, 900.0), n2.config_key([], 900.0))
    assert off[0] != base[0] and off[1] != base[1]
    assert mech.feature_identity() == ["feature=factored_columns=off"]
    assert mech.FEATURE_ENV_PREFIX == F.ENV_PREFIX


def test_the_warm_server_keys_carry_a_pragma_feature_turned_off(no_features):
    # A deck's pragma card reads as the feature's variable set on, so a
    # server started with the variable unset honours it: the variable's "0",
    # the user's kill switch, must key a server of its own, and its "1" one
    # of its own too, as any feature's.
    import momwire_eznec_client as ez
    import momwire_nec2c_client as n2
    import momwire_serve_client as mech

    assert mech.FEATURE_PRAGMA == {n for n, f in F.FEATURES.items() if f.pragma}
    base = (ez.config_key(None, 900.0), n2.config_key([], 900.0))
    for name in sorted(mech.FEATURE_PRAGMA):
        var = F.FEATURES[name].env
        no_features.setenv(var, "")
        assert (ez.config_key(None, 900.0), n2.config_key([], 900.0)) == base
        no_features.setenv(var, "0")
        off = (ez.config_key(None, 900.0), n2.config_key([], 900.0))
        assert off[0] != base[0] and off[1] != base[1], name
        assert mech.feature_identity() == [f"feature={name}=off"]
        # momwire#2200: line 2 names the value that overrode a deck's card,
        # and a server keeps the value it started under, so each other
        # spelling of off keys a server of its own
        no_features.setenv(var, " off ")
        assert mech.feature_identity() == [f"feature={name}=off=off"]
        assert ez.config_key(None, 900.0) not in (base[0], off[0])
        no_features.setenv(var, "1")
        assert mech.feature_identity() == [f"feature={name}"]
        no_features.delenv(var)


def test_the_warm_server_keys_carry_the_thread_environment(monkeypatch):
    # momwire#1893: a server inherits its spawner's thread variables, so a
    # different thread count must never reach a server started under another.
    import momwire_eznec_client as ez
    import momwire_nec2c_client as n2
    import momwire_serve_client as mech

    for var in mech.THREAD_ENVS:
        monkeypatch.delenv(var, raising=False)
    assert mech.thread_identity() == []
    base = (ez.config_key(None, 900.0), n2.config_key([], 900.0))
    # Empty counts as unset: the key is the key it was.
    monkeypatch.setenv("OMP_NUM_THREADS", "")
    assert (ez.config_key(None, 900.0), n2.config_key([], 900.0)) == base
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    one = (ez.config_key(None, 900.0), n2.config_key([], 900.0))
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    eight = (ez.config_key(None, 900.0), n2.config_key([], 900.0))
    assert len({base[0], one[0], eight[0]}) == 3
    assert len({base[1], one[1], eight[1]}) == 3
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "2")
    both = (ez.config_key(None, 900.0), n2.config_key([], 900.0))
    assert both[0] not in (base[0], one[0], eight[0])
    assert both[1] not in (base[1], one[1], eight[1])
    assert mech.thread_identity() == [
        "threads.OMP_NUM_THREADS=8",
        "threads.OPENBLAS_NUM_THREADS=2",
    ]
