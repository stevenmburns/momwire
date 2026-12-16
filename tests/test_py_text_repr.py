"""`_py_text.h`, the one C++ spelling of Python's `repr()` of a float and a str.

The C++ refusals and argument errors quote numbers and paths the way the
Python route's f-strings do (`{x!r}`), so their text is only Python's if this
header is. Three float copies and two str copies used to stand in for it; the
below/below fill's printed `1e+02` for 100.0 (`%.*g` drops the `.0`), the
remainder's `%.17g` printed every value at 17 digits, and the two other float
copies took the nearest p-digit decimal at a power of two, where the rounding
interval is half as wide below (2**-24 printed 5.9604644775390625e-08, Python
5.960464477539063e-08). nec2c's str copy was ASCII-only and always single-quoted.
"""

from __future__ import annotations

import math
import random
import struct

import pytest

from momwire import _sommerfeld_below as below


@pytest.fixture(scope="module")
def acc():
    from momwire import _accel

    if _accel.acc is None or not hasattr(_accel.acc, "py_str_repr_probe"):
        pytest.skip("accelerators not built")
    return _accel.acc


def _bits(rng):
    return struct.unpack("<d", struct.pack("<Q", rng.getrandbits(64)))[0]


def _float_corpus():
    vals = [
        100.0,
        1.0,
        1e16,
        1e22,
        1e15,
        9999999999999998.0,
        123456789012345678.0,
        0.1,
        1 / 3,
        1e-4,
        1e-5,
        0.016666666666666673,  # the fill's tabulated floor, _SOMM_BELOW_TH_MIN_DEG
        -0.0,
        0.0,
        5e-324,  # the least subnormal
        2.225073858507201e-308,  # the greatest subnormal
        2.2250738585072014e-308,  # the least normal
        1.7976931348623157e308,
        0.30000000000000004,  # 17 digits
        2.0000000000000004,
        math.nan,
        math.inf,
    ]
    vals += [-v for v in vals]
    # every power of two, either side of it too: the asymmetric intervals
    for e in range(-1074, 1024):
        m = 2.0**e
        vals += [m, -m, math.nextafter(m, 0.0), math.nextafter(m, math.inf)]
    rng = random.Random(1215)
    vals += [_bits(rng) for _ in range(20000)]
    vals += [
        rng.randint(-(10**6), 10**6) * 10.0 ** rng.randint(-30, 30) for _ in range(5000)
    ]
    return vals


def test_float_repr_is_pythons(acc):
    bad = [
        (x, got)
        for x in _float_corpus()
        if (got := acc.nec4_float_probe("repr", [x])) != repr(x)
    ]
    assert not bad, bad[:10]


@pytest.mark.parametrize(
    "raw",
    [
        b"plain.nec",
        b"it's.nec",
        b'say "hi".nec',
        b"both ' and \".nec",
        b"back\\slash",
        b"tab\tnl\ncr\r",
        bytes(range(0x20)) + b"\x7f",
        "café ü Ω 中 😀".encode(),
        b"bad\xff\xfe byte",
        b"\xe2\x82",  # a truncated sequence
        b"\xed\xa0\x80",  # an encoded surrogate: strict UTF-8 refuses it
        b"\xc0\xaf",  # overlong
        "\u0085 ­ ​﻿".encode(),
    ],
)
def test_str_repr_is_pythons(acc, raw):
    assert acc.py_str_repr_probe(raw) == repr(raw.decode("utf-8", "surrogateescape"))


@pytest.mark.parametrize(
    "panels, rho, h, r1, theta",
    [
        (24000, 100.0, 0.02, 100.0, 1.0),  # the integral node: was "1e+02"
        (24000, 3.5, 0.0007, 3.5000000700000004, 0.00020000000000000004),
        (24000, 1e16, 1.0, 1e16, 1e-16),
        (24000, 0.25, 1e-5, 0.25000000019999997, 4e-05),
    ],
)
def test_tail_capped_sentence_is_pythons(acc, panels, rho, h, r1, theta):
    with pytest.raises(ValueError) as exc:
        below._refuse_if_capped(False, panels, rho, h, (r1, theta))
    assert acc.below_tail_capped_message(panels, rho, h, r1, theta) == str(exc.value)


class _BelowGrid:
    regime = "below"


@pytest.mark.parametrize("ground_z", [0.0, -0.0, -0.1, 100.0, 2.0**-24, 1e16])
def test_remainder_depth_refusal_is_pythons(acc, ground_z):
    obs = [[0.0, 0.0, ground_z + 0.5]]  # on the wrong side of the interface
    src = [[1.0, 0.0, ground_z - 0.25]]
    t = [[1.0, 0.0, 0.0]]
    with pytest.raises(ValueError) as exc:
        below.remainder_field_proj_below(
            obs, t, src, t, ground_z, 1.0, 1.0, _BelowGrid()
        )
    d_obs = ground_z - obs[0][2]
    d_src = ground_z - src[0][2]
    assert acc.below_remainder_depth_message(ground_z, d_obs, d_src) == str(exc.value)
