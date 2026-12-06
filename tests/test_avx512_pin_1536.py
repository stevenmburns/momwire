"""AVX-512 pin follow-ups (momwire#1536 items 1 and 2).

1. ``python -m momwire...`` run by hand is pinned. ``-m`` imports the
   ``momwire`` package before the module it names, and the package loads
   NumPy, so the package's first lines pin, when the module run is momwire's
   own and NumPy is not loaded yet. A plain ``import momwire`` still pins
   nothing.
2. The pin state is in the resident server's key. A server keeps the
   kernels it loaded, so a warm server started unpinned, or under a user's
   opt-out, must not answer a pinned call: each pin variable the environment
   holds is a key element, verbatim, an empty value included.

The subprocess gates pretend to be an AVX-512 CPU through a
``sitecustomize`` that replaces ``cpu_has_avx512`` and records whether NumPy
was loaded when the pin ran. On a box without AVX-512 nothing is pinned for
real, so the pretence is what makes the gate run everywhere.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import momwire_eznec_client as eznec_client
import momwire_nec2c_client as nec2c_client
import momwire_serve_client as mech

# The pin's variables, spelt here rather than read from the module under test.
_PINS = ("NPY_DISABLE_CPU_FEATURES", "NPY_ENABLE_CPU_FEATURES", "OPENBLAS_CORETYPE")

_SITECUSTOMIZE = """
import atexit, json, os, sys
import momwire_serve_client as m

m.cpu_has_avx512 = lambda: True
_real = m.pin_cpu_env
_calls = []


def _spy(environ=None):
    _calls.append("numpy" in sys.modules)
    return _real(environ)


m.pin_cpu_env = _spy


@atexit.register
def _report():
    report = {"calls": _calls, "coretype": os.environ.get("OPENBLAS_CORETYPE")}
    sys.stderr.write("PIN " + json.dumps(report) + "\\n")
"""


def _pin_report(tmp_path: Path, args: list[str]) -> tuple[list[bool], str | None]:
    hook = tmp_path / "hook"
    hook.mkdir(exist_ok=True)
    (hook / "sitecustomize.py").write_text(_SITECUSTOMIZE)
    env = {k: v for k, v in os.environ.items() if k not in _PINS}
    env["PYTHONPATH"] = os.pathsep.join(
        [str(hook), *filter(None, [os.environ.get("PYTHONPATH")])]
    )
    proc = subprocess.run(
        [sys.executable, *args],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
        stdin=subprocess.DEVNULL,
        cwd=tmp_path,
    )
    (line,) = [x for x in proc.stderr.splitlines() if x.startswith("PIN ")]
    report = json.loads(line[len("PIN ") :])
    return report["calls"], report["coretype"]


@pytest.mark.integration
def test_python_dash_m_momwire_pins_before_numpy_loads(tmp_path):
    """The fault item 1 names: the one-shot engine run by hand. Its module
    imports NumPy; the pin must land before it, and once."""
    calls, coretype = _pin_report(tmp_path, ["-m", "momwire.dropin.nec5"])
    assert calls[:1] == [False], calls
    assert coretype == mech.OPENBLAS_CORETYPE


@pytest.mark.integration
def test_a_plain_import_of_momwire_still_pins_nothing(tmp_path):
    """A library user's ``import momwire`` is not a process momwire owns."""
    calls, coretype = _pin_report(tmp_path, ["-c", "import momwire"])
    assert calls == []
    assert coretype is None


@pytest.mark.parametrize(
    ("argv", "module"),
    [
        (["py", "-m", "momwire.dropin.nec5"], "momwire.dropin.nec5"),
        (["py", "-mmomwire.serve._worker"], "momwire.serve._worker"),
        (["py", "-Im", "momwire.x", "-m", "y"], "momwire.x"),
        (["py", "-X", "importtime", "-m", "momwire"], "momwire"),
        (["py", "-Ximporttime", "-W", "error", "-m", "m"], "m"),
        (["py", "-Wd", "-B", "-m", "momwire.x"], "momwire.x"),
        (["py", "--check-hash-based-pycs", "never", "-m", "z"], "z"),
        (["py", "-c", "import momwire", "-m", "momwire"], None),
        (["py", "-Ic", "pass"], None),
        (["py", "script.py", "-m", "momwire"], None),
        (["py", "-", "-m", "momwire"], None),
        (["py"], None),
        (["py", "-m"], None),
    ],
)
def test_the_module_a_command_line_runs(argv, module):
    assert mech.module_run(argv) == module


def test_the_pin_waits_for_a_momwire_module(monkeypatch):
    pinned = []
    monkeypatch.setattr(mech, "pin_cpu_env", lambda: pinned.append(1) or {})
    for argv, modules, pins in (
        (["py", "-m", "momwire.dropin.nec5"], {}, True),
        (["py", "-m", "momwire"], {}, True),
        # NumPy already loaded: too late to pin, so nothing is touched.
        (["py", "-m", "momwire.dropin.nec5"], {"numpy": object()}, False),
        (["py", "-m", "momwire_x"], {}, False),
        (["py", "-m", "antennaknobs.cli"], {}, False),
        (["py", "-c", "pass"], {}, False),
    ):
        pinned.clear()
        mech.pin_module_run(argv, modules)
        assert bool(pinned) == pins, argv


# --------------------------------------------------------------------------
# item 2: the pin state is identity
# --------------------------------------------------------------------------


@pytest.fixture
def unpinned(monkeypatch):
    for name in _PINS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_the_pin_variables_are_numpy_and_openblas_ones():
    assert (
        mech.CPU_PIN_ENVS
        == _PINS
        == (
            mech.NPY_DISABLE_ENV,
            mech.NPY_ENABLE_ENV,
            mech.OPENBLAS_CORETYPE_ENV,
        )
    )
    # Everything pin_cpu_env can set is one of them.
    assert set(mech.cpu_env({}, avx512=True)) <= set(mech.CPU_PIN_ENVS)


def test_nothing_pinned_adds_nothing_to_the_key(unpinned):
    assert mech.cpu_pin_identity() == []


def test_each_pin_variable_is_an_element_verbatim(unpinned):
    unpinned.setenv(mech.OPENBLAS_CORETYPE_ENV, "Haswell")
    unpinned.setenv(mech.NPY_DISABLE_ENV, "")
    assert mech.cpu_pin_identity() == [
        "cpu.NPY_DISABLE_CPU_FEATURES=",
        "cpu.OPENBLAS_CORETYPE=Haswell",
    ]


_STATES = (
    {},
    {mech.OPENBLAS_CORETYPE_ENV: "Haswell"},
    {mech.OPENBLAS_CORETYPE_ENV: "SkylakeX"},
    # The user's opt-out: an empty DISABLE list, AVX-512 back on.
    {mech.NPY_DISABLE_ENV: ""},
    {mech.NPY_DISABLE_ENV: "AVX512F", mech.OPENBLAS_CORETYPE_ENV: "Haswell"},
    {mech.NPY_ENABLE_ENV: "X86_V3"},
)


def _keys(monkeypatch, key) -> list[str]:
    out = []
    for state in _STATES:
        for name in _PINS:
            monkeypatch.delenv(name, raising=False)
        for name, value in state.items():
            monkeypatch.setenv(name, value)
        out.append(key())
    return out


def test_the_eznec_key_differs_with_each_pin_state(unpinned):
    keys = _keys(unpinned, lambda: eznec_client.config_key(None, 900.0))
    assert len(set(keys)) == len(_STATES)


def test_the_nec2c_key_differs_with_each_pin_state(unpinned):
    keys = _keys(unpinned, lambda: nec2c_client.config_key([], 900.0))
    assert len(set(keys)) == len(_STATES)
