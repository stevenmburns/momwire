"""`_py_text.h`'s `py_format_g`, the one C++ spelling of Python's
`format(x, ".Ng")`.

The refusals that quote a number as `{x:.6g}` had their own `snprintf("%.Ng")`
each. Those followed the process's LC_NUMERIC (a comma locale printed `1,5`)
and spelled a negative NaN `-nan`, which Python never does.
"""

from __future__ import annotations

import locale
import math
import os
import random
import shutil
import struct
import subprocess
import sys

import pytest

PRECISIONS = range(1, 18)


@pytest.fixture(scope="module")
def acc():
    from momwire import _accel

    if _accel.acc is None or not hasattr(_accel.acc, "py_format_g_probe"):
        pytest.skip("accelerators not built")
    return _accel.acc


def _values():
    rng = random.Random(1222)
    out = [0.0, math.inf, math.nan, 5e-324, 2.2250738585072014e-308]
    out += [sys.float_info.max, sys.float_info.min]
    # exact powers of ten and their neighbours
    for k in range(-30, 31):
        v = float(f"1e{k}")
        out += [v, math.nextafter(v, 0.0), math.nextafter(v, math.inf)]
    # rounding boundaries, including the ones that carry into the exponent
    for m in ("9.9995", "9.99995", "99.995", "999999.5", "9999995", "0.5", "1.5"):
        for k in range(-8, 9):
            v = float(m) * 10.0**k
            out += [v, math.nextafter(v, 0.0), math.nextafter(v, math.inf)]
    # the fixed/exponential switch, and ties that round half to even
    out += [1e-4, 9.9999e-5, 1e-5, 0.000123456, 2.5, 3.5, 0.125, 1234.5, 100.0]
    for _ in range(3000):  # magnitudes over the whole range
        out.append(rng.uniform(1.0, 10.0) * 10.0 ** rng.randint(-320, 307))
    for _ in range(3000):  # any bit pattern: subnormals and NaNs among them
        out.append(struct.unpack("<d", struct.pack("<Q", rng.getrandbits(64)))[0])
    for _ in range(500):  # subnormals
        out.append(struct.unpack("<d", struct.pack("<Q", rng.getrandbits(52)))[0])
    for _ in range(2000):  # the sizes a refusal quotes
        out.append(rng.uniform(1.0, 10.0) * 10.0 ** rng.randint(-6, 7))
    return out + [-v for v in out]


def _mismatches(acc, values, precisions):
    return [
        (v.hex(), n, got, format(v, f".{n}g"))
        for v in values
        for n in precisions
        if (got := acc.py_format_g_probe(v, n)) != format(v, f".{n}g")
    ]


def test_matches_python(acc):
    values = _values()
    assert len(values) > 10_000
    assert _mismatches(acc, values, PRECISIONS)[:20] == []


def test_precision_zero_and_long(acc):
    values = [0.0, -0.0, 1.0, 9.5, -2.5, 1e22, 0.1, 5e-324, 1e-5]
    assert _mismatches(acc, values, (0, 25, 60, 800)) == []


def test_spellings(acc):
    g = acc.py_format_g_probe
    assert g(100.0, 6) == "100"
    assert g(100.0, 2) == "1e+02"
    assert g(-0.0, 6) == "-0"
    assert g(-math.nan, 6) == "nan"
    assert g(-math.inf, 3) == "-inf"


_COMMA_CHILD = """
import ctypes, ctypes.util, locale, random, sys
from momwire import _accel
try:
    locale.setlocale(locale.LC_NUMERIC, sys.argv[1])
except locale.Error:
    print("NO-LOCALE")
    raise SystemExit(0)
assert locale.localeconv()["decimal_point"] == ","
libc = ctypes.CDLL(None)
buf = ctypes.create_string_buffer(64)
libc.snprintf(buf, 64, b"%.6g", ctypes.c_double(1.5))
assert buf.value == b"1,5", buf.value  # what the old helpers printed
probe = _accel.acc.py_format_g_probe
assert probe(1.5, 6) == "1.5"
rng = random.Random(7)
for _ in range(2000):
    v = rng.uniform(-10.0, 10.0) * 10.0 ** rng.randint(-300, 300)
    for n in (1, 3, 4, 6, 12, 17):
        assert probe(v, n) == format(v, f".{n}g"), (v.hex(), n)
    assert _accel.acc.nec4_float_probe("repr", [v]) == repr(v)
print("OK")
"""


def _installed_comma_locale():
    saved = locale.setlocale(locale.LC_NUMERIC)
    try:
        for name in ("de_DE.UTF-8", "de_DE.utf8", "fr_FR.UTF-8", "nl_NL.UTF-8"):
            try:
                locale.setlocale(locale.LC_NUMERIC, name)
            except locale.Error:
                continue
            if locale.localeconv()["decimal_point"] == ",":
                return name
        return None
    finally:
        locale.setlocale(locale.LC_NUMERIC, saved)


def test_comma_decimal_locale(acc, tmp_path):
    """In a child process whose LC_NUMERIC has a comma, libc's `%.6g` prints
    `1,5` and `py_format_g` still prints Python's text. Uses an installed
    comma locale, else compiles de_DE into `tmp_path` (glibc's `localedef`)."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the child calls libc's snprintf through ctypes: Linux only")
    env = dict(os.environ)
    name = _installed_comma_locale()
    if name is None:
        if shutil.which("localedef") is None:
            pytest.skip("no comma-decimal locale installed and no localedef")
        name = "de_DE.UTF-8"
        subprocess.run(
            ["localedef", "-i", "de_DE", "-f", "UTF-8", str(tmp_path / name)],
            capture_output=True,
            check=False,
        )
        env["LOCPATH"] = str(tmp_path)
    run = subprocess.run(
        [sys.executable, "-c", _COMMA_CHILD, name],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    if run.stdout.strip() == "NO-LOCALE":
        pytest.skip("no comma-decimal locale installed and localedef built none")
    assert run.stdout.strip() == "OK"
