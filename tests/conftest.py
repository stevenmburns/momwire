"""Suite-wide wiring for the OPT-IN parallel run (momwire#400).

The default `pytest tests` is serial and needs nothing from this file. The
fast spelling is

    pytest tests -n auto --dist loadgroup        (~1m52s vs ~4m41s serial)

and this conftest is what makes it correct as well as fast:

* **Per-worker thread pinning.** The C++ accelerator is built `-fopenmp`,
  so without pinning each xdist worker spawns a full-width OpenMP pool and
  the run measures 486 s — 74% SLOWER than serial (thread contention, not
  parallelism). `OMP_NUM_THREADS` is read at the first parallel region,
  which is safely after `pytest_configure`, so the pin below lands in time
  on every worker. `setdefault`, so an explicit environment wins.

* **Group markers.** Under `--dist loadgroup` everything in one group runs
  sequentially on one worker:
  - the portal tests share server sockets and warm caches across modules —
    measured colliding (4 failures) when a fast parallel run interleaves
    them, and passing serially under the same pinning;
  - the memgate residency gates each hold a deliberately large working set,
    so running them CONCURRENTLY would multiply peaks the budgets were
    never certified against (the 8 GB machine rule). One group ⇒ one at a
    time, whatever `-n` says.

Groups are inert outside xdist: a serial run ignores them entirely.
"""

import os
import sys

import momwire_serve_client as _mech
import pytest as _pytest

# AVX-512 off for the whole session (momwire_serve_client.pin_cpu_env), here
# at import, before any test module imports numpy, and in `os.environ` so
# every xdist worker and every subprocess a test starts inherits it: a gate's
# answer must not depend on whether the box running it has AVX-512. On a CPU
# without AVX-512 this sets nothing. tests/test_avx512_off.py checks it took.
if _mech.pin_cpu_env() and "numpy" in sys.modules:
    # Something (a plugin, a root conftest) loaded numpy first: the variables
    # reach subprocesses but not this process, whose in-process gates would
    # then run AVX-512 numpy and OpenBLAS. Loud, not a quiet half-pin.
    raise _pytest.UsageError(
        "numpy was imported before tests/conftest.py could turn AVX-512 off "
        "(momwire_serve_client.pin_cpu_env); export what "
        "momwire_serve_client.cpu_env() names (NPY_DISABLE_CPU_FEATURES, "
        "OPENBLAS_CORETYPE) yourself, or find the early importer"
    )


_SOMM_CACHE_TMP: list = []


_WIDTH_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def _pin_worker_threads(environ=None, modules=None):
    """One OpenMP/BLAS thread per xdist worker, whatever the caller exported.

    momwire#1108: `OMP_NUM_THREADS=8 make test` used to cost 910 s and trip
    the per-test ceiling 14 times, against 236 s with nothing exported,
    because this pin was `setdefault` and an exported width survived into
    every worker (8 workers x 8 threads). Single-process study scripts still
    want a width exported; only the xdist lane is overridden, and loudly.

    The override works only if it lands BEFORE momwire (and so libgomp) is
    imported in the worker: the OpenMP pool reads its width when the runtime
    loads. If momwire is already imported we cannot fix it from here, so
    fail naming the trap rather than run 4x slow and flag unrelated tests.
    """
    environ = os.environ if environ is None else environ
    modules = sys.modules if modules is None else modules
    exported = {
        k: environ[k] for k in _WIDTH_VARS if environ.get(k, "1").strip() != "1"
    }
    if exported and any(m == "momwire" or m.startswith("momwire.") for m in modules):
        raise _pytest.UsageError(
            f"{exported} is exported and momwire was imported in this xdist "
            "worker before tests/conftest.py could pin one thread (momwire#1108): "
            "the OpenMP pool is already full-width. Unset the variable for the "
            "xdist lane, or run with `-p no:xdist -n0`."
        )
    for k in _WIDTH_VARS:
        environ[k] = "1"


def pytest_configure(config):
    # The time-budget report and duration log (tests/time_budget.py; policy
    # there). Registered here rather than via `pytest_plugins`, which a
    # non-root conftest may not use.
    import time_budget

    if not config.pluginmanager.is_registered(time_budget):
        config.pluginmanager.register(time_budget, "momwire_time_budget")

    # The persistent Sommerfeld grid store (momwire#1224) is OFF for the whole
    # session, and pointed at a throwaway directory besides, so no test reads
    # or writes a user's cache. Off rather than merely relocated, because
    # tests monkeypatch the fill itself (`iv_surfaces_direct_below`,
    # `_use_below_accel`, `_acc`) and clear the in-process caches expecting a
    # refill; a shared store would hand one test's patched fill to the next.
    # The store's own tests turn it on, each against its own tmp_path.
    # `os.environ`, not a fixture, so subprocesses a test spawns inherit it.
    import tempfile

    if not _SOMM_CACHE_TMP:
        _SOMM_CACHE_TMP.append(tempfile.mkdtemp(prefix="momwire-somm-cache-"))
    os.environ["MOMWIRE_SOMM_CACHE"] = "0"
    os.environ["MOMWIRE_SOMM_CACHE_DIR"] = _SOMM_CACHE_TMP[0]

    # MOMWIRE_TIMES (per-stage timing) puts measured seconds into the
    # printout's MATRIX TIMING and RUN TIME lines and writes `times:` lines on
    # stderr: a developer who exported it would see every byte gate fail. Off
    # for the session (and so for every subprocess); its own tests set it.
    os.environ.pop("MOMWIRE_TIMES", None)

    # xdist worker detection: only workers carry `workerinput`. The
    # controller and any serial run are left untouched, so the serial
    # lanes keep the threading they were certified with.
    if hasattr(config, "workerinput"):
        _pin_worker_threads()
    else:
        _serialize_warning_imports()


def _serialize_warning_imports():
    """The xdist CONTROLLER decodes a worker's warning in that worker's
    execnet receiver thread (`xdist.workermanage.process_from_remote`), and
    decoding imports the warning's module (`unserialize_warning_message`'s
    `importlib.import_module`). Two workers' first warnings from two
    different momwire modules therefore import momwire in two threads at
    once, and CPython's import locks invert: one thread holds the child's
    lock while it waits for the package's, the other holds the package's
    (running `momwire/__init__`) while it waits for the child's. The deadlock
    detector breaks the cycle by handing one of them a partially initialised
    module, which surfaced as an INTERNALERROR: "cannot import name
    'DistributedRLC' from partially initialized module momwire._wire_loading",
    then `KeyError: 'momwire'` as the other thread finds the package gone.
    tests/test_xdist_warning_import_race.py reproduces it every time without
    this (eight warnings from eight modules), and never with it.

    One lock around the decode makes those imports one at a time. Nothing
    else in the controller imports in those threads, so this is the whole
    race; and it costs nothing, unlike importing momwire in the controller
    up front (which would still leave subpackages a warning can name, and
    other libraries' warnings, to race). A serial run never decodes a
    warning, so the wrapper is idle there."""
    import threading

    try:
        from xdist import workermanage
    except ImportError:
        return
    decode = getattr(workermanage, "unserialize_warning_message", None)
    if decode is None or getattr(decode, "_momwire_serialized", False):
        return
    lock = threading.Lock()

    def serialized(data):
        with lock:
            return decode(data)

    serialized._momwire_serialized = True
    workermanage.unserialize_warning_message = serialized


@_pytest.fixture(autouse=True)
def _fresh_below_sweep_state():
    """momwire#1471: the below/below grid getter switches from exact fills to
    anchor-blended ones once it has seen enough nearby frequencies on one
    soil, and what it has seen is per-process state. Forgotten before every
    test, so a test's numbers depend on its own solves and not on which tests
    xdist happened to run before it in the same worker. A module that was
    never imported has nothing to forget, and is not imported for this."""
    mod = sys.modules.get("momwire._sommerfeld_below")
    if mod is not None:
        mod.reset_sweep_state()
    # momwire#1916 part C: the sinusoidal pair_reuse plans outlive their
    # solver, and a test that patches the census (its key bits, its bands)
    # must find its own, not one an earlier test kept.
    mod = sys.modules.get("momwire._sin_pair_reuse")
    if mod is not None:
        mod.clear_shared_plans()
    yield


def _census_hooks(acc):
    """The pair-reuse census hooks an accelerator module can READ back, as
    (name, read, write, reset). Each is process state that outlives a test.
    The class cap is shared by every basis's census (bs2, razor2p,
    sinusoidal), so a test of one basis that lifts it moves another basis's
    plans. Each reset is the hook's own restore spelling (a negative), which
    two of them need because their 0 only READS (`pair_reuse_cap_compression`,
    `bspline_reuse_length_bits`)."""
    hooks = []
    if hasattr(acc, "pair_reuse_cap_compression"):
        f = acc.pair_reuse_cap_compression
        hooks.append(("pair_reuse_cap_compression", lambda: f(0), f, lambda: f(-1)))
    if hasattr(acc, "bspline_reuse_length_bits"):
        g = acc.bspline_reuse_length_bits
        hooks.append(("bspline_reuse_length_bits", lambda: g(0), g, lambda: g(-1)))
    if hasattr(acc, "bspline_reuse_small_deck_segs"):
        s = acc.bspline_reuse_set_small_deck_segs
        hooks.append(
            (
                "bspline_reuse_small_deck_segs",
                acc.bspline_reuse_small_deck_segs,
                s,
                lambda: s(-1),
            )
        )
    if hasattr(acc, "razor_reuse_small_deck_segs"):
        r = acc.razor_reuse_set_small_deck_segs
        hooks.append(
            (
                "razor_reuse_small_deck_segs",
                lambda: tuple(
                    acc.razor_reuse_small_deck_segs(f) for f in (False, True)
                ),
                lambda v: r(*v),
                lambda: r(-1, -1),
            )
        )
    return hooks


def _loaded_accelerators():
    """The compiled modules this process has imported (the avx2 and sse2
    builds are separate modules, each with its own hook state). One never
    imported has nothing to leak, and is not imported for this."""
    return {
        name: m
        for name, m in list(sys.modules.items())
        if name.startswith("momwire._accelerators") and m is not None
    }


@_pytest.fixture(autouse=True)
def _census_hooks_restored(request):
    """momwire#2184: a census hook a test moves and does not put back reaches
    every later test on its xdist worker, so a gate fails or passes by which
    tests ran before it. `test_bs2_fused_assembly_2166`'s `no_cap` restored
    the cap with 0, which only reads it, and the bs2 reciprocity gate in
    `test_pair_reuse_1809` then served a deck it must decline whenever xdist
    put the two on one worker. This tripwire fails the test that LEAKED a
    readable hook, rather than whichever test meets it later, and puts the
    hook back so the leak stops there.

    The baseline is the hook's value before the test; for a module first
    imported during the test it is the compiled default, which is what a
    fresh import holds (the hook is reset, then read)."""
    before = {
        name: {h[0]: h[1]() for h in _census_hooks(acc)}
        for name, acc in _loaded_accelerators().items()
    }
    yield
    leaked = []
    for name, acc in _loaded_accelerators().items():
        was = before.get(name)
        for hook, read, write, reset in _census_hooks(acc):
            now = read()
            if was is not None and hook in was:
                want = was[hook]
                if now != want:
                    write(want)
            else:
                reset()
                want = read()
            if now != want:
                leaked.append(f"{name}.{hook}: {want!r} -> {now!r}")
    if leaked:
        _pytest.fail(
            f"{request.node.nodeid} left census hooks moved (momwire#2184), "
            "now restored: " + "; ".join(leaked),
            pytrace=False,
        )


# The NEC-2 drop-in's engine globals (`_portal.engine_scope` saves the same
# ones) and what a fresh import holds. `_active_basis` follows the name.
_PORTAL_ENGINE = (
    "_active_basis_name",
    "_active_basis_spelled",
    "_active_layout",
    "_cache_serving",
    "_cache_stats_path",
    "_save_decks_dir",
)
_PORTAL_IMPORT_STATE = ("bs2", None, "nec2c", False, None, None)


@_pytest.fixture(autouse=True)
def _portal_engine_restored(request):
    """The NEC-2 drop-in's `main()` selects its engine process-wide and
    leaves it selected (its docstring; `engine_scope` is the remedy, #587).
    A test that calls it bare hands every later in-process `deck_frame` /
    `run_deck` on its worker the engine it chose: found 12-06 when
    test_nec2_end_cap_2033's `main(prog="momwire-nec2c-sinusoidal")` left
    the sinusoidal basis active and test_portal's IS-card gate, which reads
    the default bs2, came back 0.36 % off on a serial run. Like the census
    tripwire above, this fails the test that leaked and restores the engine.
    A module first imported during the test is held to its import state."""
    mod = sys.modules.get("momwire.dropin.nec2c._portal")
    was = None if mod is None else tuple(getattr(mod, n) for n in _PORTAL_ENGINE)
    yield
    mod = sys.modules.get("momwire.dropin.nec2c._portal")
    if mod is None:
        return
    want = _PORTAL_IMPORT_STATE if was is None else was
    now = tuple(getattr(mod, n) for n in _PORTAL_ENGINE)
    if now == want:
        return
    for name, value in zip(_PORTAL_ENGINE, want, strict=True):
        setattr(mod, name, value)
    mod._active_basis = mod._BASES[want[0]]
    mod._reset_solver_cache()
    moved = [
        f"{n}: {w!r} -> {v!r}"
        for n, w, v in zip(_PORTAL_ENGINE, want, now, strict=True)
        if w != v
    ]
    _pytest.fail(
        f"{request.node.nodeid} left the NEC-2 drop-in's engine selected "
        "(wrap `main()` in `_portal.engine_scope()`), now restored: "
        + "; ".join(moved),
        pytrace=False,
    )


def pytest_unconfigure(config):
    import shutil

    for d in _SOMM_CACHE_TMP:
        shutil.rmtree(d, ignore_errors=True)


# Modules whose tests share portal server state (sockets, cache warmth).
_PORTAL_GROUP_FILES = (
    "test_portal.py",
    "test_portal_shared.py",
    "test_portal_differential.py",
    "test_portal_fixtures.py",
)


# Modules whose SLOW tests share one expensive module-scoped fixture.
#
# Module scope is per-PROCESS, and every xdist worker is its own process — so
# when loadgroup scatters a module's tests across workers, each worker builds
# that module's fixture from scratch. These two build ladders whose own
# docstrings advertise the cost ("Measured ~75 s, which is why every test that
# reads it is `slow`"), and the duplication was visible in the durations: both
# parametrizations of `test_the_ground_adds_no_cross_formulation_gap` paying a
# full setup, 60.9 s + 60.5 s in one module and 38.3 s + 37.8 s in the other.
#
# Measured before this grouping: the two files together ran 102.4 s at `-n 2`
# against 97.6 s at `-n 1` — single-worker was FASTER despite zero parallelism,
# because the duplicated fixture build cost more than the parallelism saved.
#
# ONE GROUP PER MODULE, deliberately, keyed on the file stem rather than a
# single shared name: the point is to stop a module's fixture being built once
# per worker, NOT to serialise these modules against each other. A shared group
# would pin ~200 s of setup onto one worker and make it the critical path.
_FIXTURE_GROUP_FILES = (
    "test_razor_sommerfeld_ground.py",
    "test_razor_refl_coef_ground.py",
    # momwire#838: the sub-1 deg band costs ~2 s to fill, and this module
    # warms it in a module-scoped fixture, so scattering it pays that once per
    # WORKER. Same shape as the two above.
    #
    # `test_below_fills_568.py` joined them at momwire#838 part 2. Before the
    # far annulus existed its one band-touching gate cost ~8 s and was left
    # alone deliberately; with the cap at 4 lambda_m that same gate queries
    # R1 at the cap AND theta at the floor -- the single most expensive cell
    # in the grid -- and ran ~18 s, close enough to the 20 s HARD ceiling on
    # a slow runner to matter. Its module fixture now warms that corner, and
    # this entry is what stops the warm being paid once per worker.
    "test_grazing_band_838.py",
    "test_below_fills_568.py",
    # momwire#935 added a fourth theta band whose nodes cost about twice a
    # mid-band node (7610 tail panels against 3868), and its module fixture
    # warms BOTH grazing bands on two decks. Scattered, each worker pays that
    # fill again -- the same shape as the entry above, with a steeper price.
    "test_grazing_band_lo_935.py",
    # momwire#1064's floor band holds the most expensive nodes in the grid
    # (22,239 tail panels at the floor), and its module fixture warms the
    # inner zone's floor band once. Same shape as the entries above.
    "test_grazing_band_floor_1064.py",
    # momwire#865: the surface-radial anchor's decks are Sommerfeld solves of
    # 5.7 s (N = 4) to 35 s (N = 16), and its assertions share them through a
    # module-level cache. Scattered, each worker re-solved: measured 282 s
    # ungrouped against ~80 s of actual distinct work, with single tests
    # reading 281 s purely from duplication. Same shape as the entries above.
    "test_surface_radials_865.py",
    # The core/binding split's standalone check compiles razor's core TUs at
    # -O3 in its module fixture; scattered, every worker would compile them.
    "test_razor_core_standalone.py",
    # momwire#1029 phase 2b: the sector route's swept gate sweeps three
    # wavenumbers of a buried Sommerfeld deck, and a Sommerfeld grid is built
    # per k. Measured on this file's own deck, one thread: 4.1-5.0 s per NEW
    # k, 0.12-0.15 s once cached. Scattered, each worker rebuilt the grids it
    # needed and three tests read 12.5-15.4 s of pure duplication; grouped,
    # the module fixture builds each grid once and every call phase is
    # milliseconds. Same shape as `test_surface_radials_865.py` above.
    "test_rotational_symmetry_1029.py",
    # momwire#1131: the above-ground route's Sommerfeld cases share one grid
    # through a module fixture (~6 s to build on the laptop, one thread).
    "test_route_above_ground_1131.py",
    # momwire 0.111.0 release prep, from scripts/test_durations.py's
    # setup+teardown tables: each of these builds a module fixture that the
    # per-run module total showed being paid on two or more workers
    # (transmitted_row0 91 s against 44 s for one build).
    "test_transmitted_row0_2215.py",
    "test_refusal_coverage_0800.py",
    "test_mixed_fill_fused_1224.py",
    "test_point_sheet_1224.py",
    "test_sheet_plan_cxx_2289.py",
    "test_transmitted_fills_568.py",
)


# Modules that render the 80-deck EZNEC capture corpus.
#
# `test_eznec_serve.corpus()` / `served()` are `lru_cache`d, and that cache is
# per-PROCESS — so when loadgroup scatters these modules across workers, each
# worker re-renders the decks it needs.  Unlike `_FIXTURE_GROUP_FILES` the
# expensive thing here is shared BETWEEN modules (`test_eznec_reproducibility`
# imports `corpus` from `test_eznec_serve`), so one group per module would
# still pay one full render per module.  Hence a single shared group.
#
# Measured: the two bar tests in `test_eznec_reproducibility` were charged
# 33.7 s + 32.6 s scattered, against 11.29 s + 0.04 s in one process — the
# second is a cache hit.  All ten files together run 39.7 s in ONE process
# against 178.4 s attributed across workers.
#
# The `_FIXTURE_GROUP_FILES` note warns that a shared group can pin ~200 s onto
# one worker and become the critical path.  Measured here it is 40 s, against
# a ~96 s ideal-parallel remainder for everything else, so it is not.
_EZNEC_CORPUS_GROUP_FILES = (
    "test_eznec_serve.py",
    "test_eznec_reproducibility.py",
    "test_eznec_drive_spelling.py",
    "test_eznec_networks.py",
    "test_eznec_one_segment_wire.py",
    "test_eznec_shell.py",
    "test_eznec_printout.py",
    "test_eznec_basis_choice.py",
    "test_eznec_buried_refusal.py",
    "test_razor_nec5_corpus.py",
)


# `reach(N)` (src/momwire/_features.py): a test of an experimental feature
# certified through support level N is skipped on a lane whose
# MOMWIRE_CI_LEVEL is past N. Unset (a dev box, and every lane until the CI
# selector sets it), everything runs.
def _skip_past_reach(items):
    raw = os.environ.get("MOMWIRE_CI_LEVEL", "").strip()
    if not raw:
        return
    level = int(raw)
    for item in items:
        marker = item.get_closest_marker("reach")
        if marker is None:
            continue
        reach = int(marker.args[0])
        if level > reach:
            item.add_marker(
                _pytest.mark.skip(
                    reason=f"reach({reach}): not certified at MOMWIRE_CI_LEVEL={level}"
                )
            )


# tryfirst was LOAD-BEARING under xdist < 3.9 (momwire#403): its worker hook
# rewrote each grouped item's nodeid to "id@group" in its own
# pytest_collection_modifyitems, which ran BEFORE a conftest's plain hookimpl,
# so a group marker added without tryfirst was silently ignored and loadgroup
# degraded to plain load (portal tests spread across every worker; the cliff
# exactness tests reddened). xdist >= 3.9 (the pin, momwire#2328) reads the
# group names in pytest_collection_finish, after every modifyitems hook, so the
# order no longer matters; tryfirst stays, harmless, and
# tests/test_loadgroup_groups.py holds the grouping itself. A file-level
# pytestmark would also work for the portal files, but memgate grouping keys
# on a MARKER, which only a hook can see.
@_pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    _skip_past_reach(items)
    for item in items:
        if item.get_closest_marker("memgate") is not None:
            item.add_marker(_pytest.mark.xdist_group("memgate"))
        elif item.path.name in _PORTAL_GROUP_FILES:
            item.add_marker(_pytest.mark.xdist_group("portal"))
        elif (
            item.path.name in _FIXTURE_GROUP_FILES
            and item.get_closest_marker("nightly") is None
        ):
            # A `nightly` sweep (momwire#1359) is parametrized one deck per
            # case and fills its own deck's bands, so the module fixture is
            # not what it costs; grouped, its six decks queued on one worker
            # (the floor band's sweep was a 27-minute single item that way).
            item.add_marker(_pytest.mark.xdist_group(item.path.stem))
        elif item.path.name in _EZNEC_CORPUS_GROUP_FILES:
            item.add_marker(_pytest.mark.xdist_group("eznec_corpus"))


# --------------------------------------------------------------------------
# Test time budget: REPORT only, plus a per-test duration log
# --------------------------------------------------------------------------
# The hooks and the policy live in `tests/time_budget.py` (registered in
# pytest_configure above), so a test can load them into a throwaway session.
# In one line: CI wall time never gates. Unmarked tests over 5 s (and over
# 20 s) are NAMED, never failed — runners spread ~3x on the same code — and
# lane moves are decided at release by the MEDIAN over many main runs
# (`scripts/test_durations.py`). Speed regressions are judged by paired
# same-machine runs and the pre-tag sweep, never here.


# --------------------------------------------------------------------------
# Plane sheets on the route gates (momwire#1173 Design E phase 2)
# --------------------------------------------------------------------------
# The modules that hold two routes of the crossing fill to the bit (tiled vs
# untiled, product vs grid, the array memo vs the dict reference, the
# inverted-L's product) run each gate twice through this fixture:
#
#   "exact"    the sheets off: the exact machinery's gate, as it always was.
#   "sheets"   the sheets ON, at a quarter of the shipped build weight (planes
#              of 64 or more rows), so the sheets that nearly pay are taken
#              too -- the radials' plane of hub_deck(16) x2 / x4 (which the
#              shipped rule takes as well) and of the inverted-L and its
#              leaning twin, WA7ARK's height sheets -- and the same routes are
#              held to the bit with most of their rows interpolated. The plan
#              is the FILL's, decided before any cut of its rows, which is
#              what makes that possible; phase 1 decided per call and ran
#              these modules with the sheets off. The smallest decks
#              (crossing_deck(1), the detached and fan decks, the sloped
#              radials) plan no sheet even so and are exact-route gates in
#              both modes; the height sheet's cuts are also gated on a
#              miniature Beverage in `test_plane_sheet_1173`. A fill that
#              planned a sheet and served no row from it fails at teardown,
#              so a green "sheets" row cannot be a sheet that never ran.
@_pytest.fixture(params=["exact", "sheets"])
def sheet_modes(request, monkeypatch):
    ni = _pytest.importorskip("momwire._near_interface")
    if request.param == "exact":
        monkeypatch.setattr(ni, "_SHEET", False)
    else:
        monkeypatch.setattr(ni, "_SHEET_BUILD_WEIGHT", ni._SHEET_BUILD_WEIGHT / 4)
        monkeypatch.setattr(ni, "_SHEET_HEIGHT_WEIGHT", ni._SHEET_HEIGHT_WEIGHT / 4)
        monkeypatch.setattr(ni, "_SHEET_MIN_ROWS", 64)
    stats = dict.fromkeys(ni._SHEET_STATS, 0)
    monkeypatch.setattr(ni, "_SHEET_STATS", stats)
    yield request.param
    planned = stats["planes_planned"] + stats["heights_planned"]
    if request.param == "sheets" and planned and ni._use_sheet():
        assert stats["sheet_rows"] > 0, "a fill planned a sheet and served no row"


# The above Sommerfeld grid's outer theta steps before momwire#2525 (10 / 2.5 /
# 10 deg in zones 4 / 5 / 6). The #973 ACA stagnation that
# test_somm_aca_stagnation_973 and test_aca_tol_default_971 measure on
# loops.skyloop_lmatch was a property of the operator on that lattice; the
# SECONDARY tests of the guard against it run there. The primary ones use decks
# that stagnate on the shipped lattice (`_stagnation_decks`, momwire#2543), so
# this fixture can go with the old-lattice route without leaving the fallback
# unexercised. The in-process grid caches are
# emptied around the test so no grid of the other lattice is read (the disk
# store is off in the session, and its key reads these constants anyway).
@_pytest.fixture
def pre_2525_lattice(monkeypatch):
    from momwire import _sommerfeld as som

    saved = (dict(som._GRID_CACHE), dict(som._NORM_CACHE))
    som._GRID_CACHE.clear()
    som._NORM_CACHE.clear()
    monkeypatch.setattr(som, "_SOMM_DTH_NEAR_STEEP_DEG", 10.0)
    monkeypatch.setattr(som, "_SOMM_DTH_FAR_DEG", 2.5)
    monkeypatch.setattr(som, "_SOMM_DTH_FAR_STEEP_DEG", 10.0)
    yield
    som._GRID_CACHE.clear()
    som._NORM_CACHE.clear()
    som._GRID_CACHE.update(saved[0])
    som._NORM_CACHE.update(saved[1])


# The win32 lane gate's measurements (tests/_lane_gate.py, momwire#1371):
# with MOMWIRE_LANE_GATE_LOG set, print each test's worst lanes-vs-walk ratio
# at the end of the run. Inert without the variable, and off Windows (the
# gate logs only there).
def pytest_terminal_summary(terminalreporter):
    import _lane_gate

    _lane_gate.report(terminalreporter)
