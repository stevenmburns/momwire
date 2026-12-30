"""AVX-512 off: momwire's answers must not depend on whether the CPU has it.

`momwire_serve_client.pin_cpu_env` sets NPY_DISABLE_CPU_FEATURES (numpy's
AVX-512 dispatch targets) and OPENBLAS_CORETYPE=Haswell on an AVX-512 CPU,
before numpy is imported, at every entry point momwire owns: the thin
clients, the frozen engine, the resident pool's workers, the standalone
executable's embedded Python, and this test session (tests/conftest.py).

The session checks below hold on EVERY box: on a CPU without AVX-512 numpy
has no AVX-512 target to run and OpenBLAS no AVX-512 core to pick, and on one
with it the pin has turned both off. So a red here on an AVX-512 box means
something imported numpy before the conftest could pin it.
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys

import pytest

import momwire_serve_client as mech

# OpenBLAS's names for its AVX-512 cores, as threadpoolctl reports them.
_AVX512_CORES = {"skylakex", "cooperlake", "sapphirerapids"}


def _numpy_cpu():
    """numpy's dispatch targets and its CPU feature table."""
    try:
        from numpy._core import _multiarray_umath as umath
    except ImportError:  # numpy 1.x
        from numpy.core import _multiarray_umath as umath
    return umath.__cpu_dispatch__, umath.__cpu_features__


def _avx512_targets(dispatch) -> list[str]:
    targets = [n for n in dispatch if "AVX512" in n or n == "X86_V4"]
    if not targets:
        pytest.skip(
            f"this numpy dispatches no AVX-512 target ({sys.platform}, not x86)"
        )
    return targets


def _ours(name: str) -> bool:
    """Whether the session's value of ``name`` is the pin's, i.e. no user
    exported their own (a user's value is respected, so these checks would
    measure their choice rather than the pin). A variable the pin does not
    set here (NPY_DISABLE_CPU_FEATURES where numpy dispatches no AVX-512)
    is ours when it is unset."""
    want = mech.cpu_env({}, avx512=True).get(name)
    return os.environ.get(name, want) == want


def test_numpy_runs_no_avx512_target_in_this_session():
    if not _ours(mech.NPY_DISABLE_ENV) or mech.NPY_ENABLE_ENV in os.environ:
        pytest.skip("NPY_*_CPU_FEATURES exported by the user")
    dispatch, features = _numpy_cpu()
    # The AVX-512 targets this numpy dispatches to. A disabled one reads False
    # (the CPU features beneath it, AVX512F and the rest, still read True:
    # numpy only stops dispatching); on a CPU without AVX-512 none was on.
    targets = _avx512_targets(dispatch)
    on = [n for n in targets if features.get(n)]
    assert on == [], on


def test_openblas_runs_no_avx512_core_in_this_session():
    if not _ours(mech.OPENBLAS_CORETYPE_ENV):
        pytest.skip("OPENBLAS_CORETYPE exported by the user")
    threadpoolctl = pytest.importorskip("threadpoolctl")
    import numpy  # noqa: F401 - loads numpy's OpenBLAS
    import scipy.linalg  # noqa: F401 - loads SciPy's OpenBLAS

    cores = {
        (pool.get("filepath"), str(pool.get("architecture")).lower())
        for pool in threadpoolctl.threadpool_info()
        if pool.get("internal_api") == "openblas"
    }
    if not cores:
        pytest.skip("no OpenBLAS in this process (macOS arm64: Accelerate)")
    assert not {c for c in cores if c[1] in _AVX512_CORES}, cores


def test_nothing_is_set_on_a_cpu_without_avx512():
    assert mech.cpu_env({}, avx512=False) == {}
    environ = {"PATH": "/bin"}
    assert mech.cpu_env(environ, avx512=False) == {}


def test_both_are_set_on_an_avx512_cpu(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    added = mech.cpu_env({}, avx512=True)
    assert added[mech.OPENBLAS_CORETYPE_ENV] == "Haswell"
    assert "X86_V4" in added[mech.NPY_DISABLE_ENV].split() or "AVX512F" in (
        added[mech.NPY_DISABLE_ENV].split()
    )


def test_only_openblas_is_pinned_where_numpy_dispatches_no_avx512(monkeypatch):
    # numpy's Windows wheels (MSVC) dispatch no AVX-512 target from 2.4: an
    # empty value would read as the user's opt-out, and any name as a
    # warning at import, so the variable is left unset.
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(mech, "_numpy_version", lambda: "2.6.0")
    assert mech.cpu_env({}, avx512=True) == {mech.OPENBLAS_CORETYPE_ENV: "Haswell"}


def test_a_user_value_is_never_replaced():
    # An empty NPY_DISABLE_CPU_FEATURES and a named core are how a user asks
    # for the AVX-512 paths back.
    environ = {mech.NPY_DISABLE_ENV: "", mech.OPENBLAS_CORETYPE_ENV: "SkylakeX"}
    assert mech.cpu_env(environ, avx512=True) == {}
    # numpy refuses to start with both DISABLE and ENABLE set.
    added = mech.cpu_env({mech.NPY_ENABLE_ENV: "X86_V3"}, avx512=True)
    assert mech.NPY_DISABLE_ENV not in added


def test_pin_updates_the_environment_it_is_given(monkeypatch):
    monkeypatch.setattr(mech, "cpu_has_avx512", lambda: True)
    monkeypatch.setattr(sys, "platform", "linux")
    environ = {mech.OPENBLAS_CORETYPE_ENV: "Zen"}
    added = mech.pin_cpu_env(environ)
    assert list(added) == [mech.NPY_DISABLE_ENV]
    assert environ == {mech.OPENBLAS_CORETYPE_ENV: "Zen", **added}


_V23 = (
    "AVX512F AVX512CD AVX512_KNL AVX512_KNM AVX512_SKX AVX512_CLX "
    "AVX512_CNL AVX512_ICL AVX512_SPR"
)
_OLD = _V23.removesuffix(" AVX512_SPR")


@pytest.mark.parametrize(
    "version, platform_, names",
    [
        ("2.6.0", "linux", "X86_V4 AVX512_ICL AVX512_SPR"),
        ("2.5.4", "linux", "X86_V4 AVX512_ICL AVX512_SPR"),
        ("2.4.0", "linux", "X86_V4 AVX512_ICL AVX512_SPR"),
        ("2.4.0rc1", "linux", "X86_V4 AVX512_ICL AVX512_SPR"),
        ("3.0.0.dev0+git1", "linux", "X86_V4 AVX512_ICL AVX512_SPR"),
        ("2.6.0", "darwin", "X86_V4 AVX512_ICL"),
        ("2.4.0", "darwin", "X86_V4 AVX512_ICL"),
        ("2.6.0", "win32", ""),
        ("2.4.0", "win32", ""),
        ("2.3.5", "linux", _V23),
        ("2.3.5", "win32", _V23),
        ("2.2.6", "linux", _OLD),
        ("1.26.4", "darwin", _OLD),
    ],
)
def test_numpy_feature_names_follow_the_release(version, platform_, names):
    # The dispatch lists measured from numpy 1.26.4, 2.0.2, 2.2.6, 2.3.5,
    # 2.4.0 and 2.5.4's own __cpu_dispatch__ (Linux), and from the
    # "dispatched optimizations" text inside the 2.4.0, 2.5.5 and 2.6.0
    # wheels for manylinux x86_64, macOS x86_64 and win_amd64: a name a
    # release does not dispatch earns an ImportWarning, a printed UserWarning
    # from numpy 2.6.
    assert mech.numpy_avx512_features(version, platform_) == names


@pytest.mark.parametrize("platform_", ["linux", "darwin", "win32"])
def test_an_unknown_numpy_is_taken_as_a_current_one(platform_):
    assert mech.numpy_avx512_features(None, platform_) == (
        mech.numpy_avx512_features("2.6.0", platform_)
    )


def test_this_numpy_dispatches_every_name_the_pin_gives_it():
    """No warning from the installed numpy: every name the pin would hand it
    is one of its dispatch targets. And none of its AVX-512 targets is left
    out, or the pin would leave it running. The pin is only ever applied on
    an AVX-512 CPU, so on any other machine (arm64 macOS runners) there is
    nothing to check."""
    if platform.machine().lower() not in ("x86_64", "amd64"):
        pytest.skip(f"no AVX-512 on {platform.machine()}")
    import numpy

    dispatch, _ = _numpy_cpu()
    names = mech.numpy_avx512_features(numpy.__version__).split()
    assert set(names) <= set(dispatch), (names, dispatch)
    targets = _avx512_targets(dispatch)
    assert set(targets) <= set(names), (targets, names)


def test_numpy_imports_silently_under_the_pin():
    """The pin as an AVX-512 CPU would get it, handed to the installed numpy
    in a fresh interpreter with every warning an error: numpy 2.6 prints a
    UserWarning for each name it does not dispatch (it was an ignored
    ImportWarning before). Disabling a dispatched target this CPU lacks is
    silent, so the check runs on any x86-64 box."""
    if platform.machine().lower() not in ("x86_64", "amd64"):
        pytest.skip(f"no AVX-512 on {platform.machine()}")
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in mech.CPU_PIN_ENVS and k != "PYTHONWARNINGS"
    }
    env.update(mech.cpu_env({}, avx512=True))
    done = subprocess.run(
        [sys.executable, "-W", "error", "-c", "import numpy"],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert (done.returncode, done.stderr) == (0, ""), env.get(mech.NPY_DISABLE_ENV)


def test_the_pool_hands_its_workers_the_pin(monkeypatch):
    from momwire.serve import _pool

    seen = {}

    class _Stop(Exception):
        pass

    def fake_popen(command, **kwargs):
        seen["env"] = kwargs.get("env")
        raise _Stop

    monkeypatch.setattr(mech, "cpu_has_avx512", lambda: True)
    monkeypatch.delenv(mech.OPENBLAS_CORETYPE_ENV, raising=False)
    monkeypatch.setattr(_pool.subprocess, "Popen", fake_popen)

    class _Log:
        def write(self, _text):
            pass

        def flush(self):
            pass

    pool = _pool.WorkerPool(
        {"factory": "x:y", "kwargs": {}},
        _Log(),
        max_workers=1,
        idle_timeout=1.0,
        cores=1,
        command=[sys.executable, "-c", "pass"],
        env={"MOMWIRE_PROBE": "1"},
    )
    pool._spawn()
    assert seen["env"]["MOMWIRE_PROBE"] == "1"
    assert seen["env"][mech.OPENBLAS_CORETYPE_ENV] == "Haswell"


def test_the_eznec_client_pins_before_anything_else(monkeypatch):
    import momwire_eznec_client

    calls = []
    monkeypatch.setattr(mech, "pin_cpu_env", lambda *a: calls.append(a) or {})
    assert momwire_eznec_client.main(["-version"]) == 0
    assert calls == [()]


def test_the_numpy_version_is_read_without_importing_numpy():
    import numpy

    assert mech._numpy_version() == numpy.__version__
