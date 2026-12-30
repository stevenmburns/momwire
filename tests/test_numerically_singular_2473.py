"""A numerically singular solve warns a named advisory (momwire#2473).

Decision (Steve, 12-30, reversing the 12-29 refusal): below machine epsilon,
momwire emits a named advisory in place of scipy's bare ``LinAlgWarning``:
the matrix is numerically singular, the feed answer may still hold, and how
to check it. Answers print the same bits as before.

Why not refuse: Sinusoidal-Galerkin on an invented hairpin gives feed Z
221.40+211.55j, 221.23+212.04j, 221.18+212.18j and 221.02+212.66j ohm for
1/3/9/21 bridge segments (rcond 9.7e-7 down to 1.7e-24), a smooth trend; the
#1344 rise fan (rcond 6e-25 to 8e-20) agrees with bspline to about 1e-4. The
near-null direction is one the port drive does not excite, so kappa * eps
overstates the printed answer's error.

What is held:

- the bar is machine epsilon of the solve's dtype, strictly below;
- `NumericallySingular` is a ``LinAlgWarning`` (scipy's filters and
  ``except`` clauses still catch it) and not an `IllConditioned`; its text
  names the condition number, says the feed answer may still hold and how
  to check it, and cites the issue;
- every dense route that estimates warns it, once, with no bare
  ``LinAlgWarning`` beside it; the array-block preconditioner (a factor
  that is not the solve, checked by GMRES's residual) keeps the bare one;
- ``MOMWIRE_CONDITION_CHECK=0``: the factor routes take no rcond and so
  warn nothing; `solve` still warns when its pivot screen flags the
  factors;
- the deck: the 21-segment bridge on sg warns `NumericallySingular` only,
  the 3-segment one `IllConditioned` only, the 1-segment one nothing; the
  printout is the same bytes as with no warning at all; the drop-in shows
  it on stderr in the advisories mode, as `IllConditioned`, and never in
  the printout;
- the #1344 fan warns and keeps its answer (its own tests are untouched).
  The #1971 hairpin is `test_ill_conditioned_2182.py`'s, unchanged.
"""

from __future__ import annotations

import pathlib
import sys
import warnings

import numpy as np
import pytest
import scipy.linalg

from momwire import _lapack
from momwire.array_block import _BlockJacobiAugPrecond
from momwire.dropin.nec5 import _shell

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

EPS = np.finfo(np.float64).eps


@pytest.fixture(autouse=True)
def _condition_default(monkeypatch):
    """The default: unset, the estimate is on."""
    monkeypatch.delenv(_lapack.CONDITION_CHECK_ENV, raising=False)


def _conditioned(kappa, n=40, seed=2473):
    """A complex n x n matrix with 2-norm condition number `kappa`."""
    rng = np.random.default_rng(seed)

    def rand():
        return rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))

    q1, _ = np.linalg.qr(rand())
    q2, _ = np.linalg.qr(rand())
    return np.ascontiguousarray((q1 * np.logspace(0, -np.log10(kappa), n)) @ q2)


def _warned(fn, *args, **kwargs):
    """(result, categories warned) of one call, every warning recorded."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        out = fn(*args, **kwargs)
    return out, [w.category for w in seen], [str(w.message) for w in seen]


# ---- the class and the bar ----------------------------------------------------------


def test_the_class_is_a_linalg_warning_and_not_an_ill_conditioned():
    cls = _lapack.NumericallySingular
    assert issubclass(cls, scipy.linalg.LinAlgWarning)
    assert not issubclass(cls, _lapack.IllConditioned)
    assert not issubclass(_lapack.IllConditioned, cls)
    assert cls.__module__ == "momwire._lapack"
    assert cls.__qualname__ == "NumericallySingular"
    # Built once: the module attribute and what `_warn_ill` raises agree.
    assert _lapack._numerically_singular_class() is cls


def test_importing_momwire_does_not_import_scipy_linalg():
    """The class is built on first use, so the module import stays cheap."""
    import subprocess

    code = (
        "import sys, momwire._lapack as L; "
        "print('scipy.linalg' in sys.modules); "
        "L.NumericallySingular; print('scipy.linalg' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.split() == ["False", "True"]


def test_the_bar_is_machine_epsilon():
    assert _lapack.numerically_singular(0.999 * EPS)
    assert not _lapack.numerically_singular(EPS)
    assert not _lapack.numerically_singular(1.001 * EPS)
    assert not _lapack.numerically_singular(float("nan"))
    eps32 = float(np.finfo(np.float32).eps)
    assert _lapack.numerically_singular(0.5 * eps32, np.complex64)
    assert not _lapack.numerically_singular(0.5 * eps32, np.complex128)
    below = _warned(_lapack._warn_ill, 0.999 * EPS, np.complex128, None)[1]
    at = _warned(_lapack._warn_ill, EPS, np.complex128, None)[1]
    assert below == [_lapack.NumericallySingular]
    assert at == [_lapack.IllConditioned]


@pytest.mark.parametrize("rcond", [0.999 * EPS, 1e-24, 0.0])
def test_below_the_bar_one_named_advisory_and_the_value_back(rcond):
    x = object()
    out, cats, _ = _warned(_lapack._warn_ill, rcond, np.complex128, x)
    assert out is x
    assert cats == [_lapack.NumericallySingular]


def test_the_text_names_the_condition_the_feed_and_the_check():
    _, _, (text,) = _warned(_lapack._warn_ill, 1.67e-24, np.complex128, None)
    assert text.startswith("the matrix is numerically singular")
    assert "condition number about 6e+23" in text
    assert "answer at the feed may still hold" in text
    assert "near-null direction that the drive does not excite" in text
    assert "refining the mesh" in text
    assert "lengthening or removing the short segment" in text
    assert "segment much shorter than its wire radius" in text
    assert "momwire#2473" in text
    assert "refused" in text and "nothing is remeshed or refused" in text


def test_ill_conditioned_no_longer_calls_the_digits_noise():
    _, _, (text,) = _warned(_lapack._warn_ill, 2.6e-11, np.complex128, None)
    assert "noise" not in text
    assert "may move" in text
    assert "refining the mesh" in text


# ---- every route that estimates ------------------------------------------------------


def _routes():
    b = np.ones((40, 2), dtype=np.complex128)
    return {
        "solve": lambda a: _lapack.solve(a, b),
        "solve_transposed": lambda a: _lapack.solve_transposed(a, b),
        "factor_and_solve C": lambda a: _lapack.factor_and_solve(a, b),
        "factor_and_solve F": lambda a: _lapack.factor_and_solve(
            np.asfortranarray(a), b, overwrite_a=True
        ),
        "lu_factor_strict": lambda a: _lapack.lu_factor_strict(a),
        "lu_factor_kept": lambda a: _lapack.lu_factor_kept(a),
    }


def _bits(out):
    parts = out if isinstance(out, tuple) else (out,)
    return b"".join(np.asarray(p).tobytes() for p in parts)


@pytest.mark.parametrize("route", list(_routes()))
def test_each_dense_route_warns_once_and_answers_the_same_bits(route):
    fn = _routes()[route]
    a = _conditioned(1e20)
    out, cats, _ = _warned(fn, a.copy())
    assert cats == [_lapack.NumericallySingular]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        quiet = fn(a.copy())
    assert _bits(out) == _bits(quiet)


def test_an_error_filter_on_linalg_warning_still_catches_it():
    """A scipy user's ``error::LinAlgWarning`` filter turns it into the
    exception it always did."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", scipy.linalg.LinAlgWarning)
        with pytest.raises(scipy.linalg.LinAlgWarning, match="numerically singular"):
            _routes()["solve"](_conditioned(1e20))


def test_the_array_preconditioner_keeps_the_bare_warning():
    """Its blocks are not the solve: GMRES checks the answer by its residual,
    so a numerically singular block warns scipy's bare warning, as before."""
    block = _conditioned(1e20, n=6)

    class Block:
        n = 6
        groups = [np.arange(6)]
        shape_of_elem = np.zeros(1, dtype=np.int64)
        shape_blocks = [block]

    _, cats, msgs = _warned(_BlockJacobiAugPrecond, Block, None)
    assert cats == [scipy.linalg.LinAlgWarning]
    assert msgs[0].startswith("An ill-conditioned matrix detected")


@pytest.mark.parametrize(
    "route", ["factor_and_solve C", "lu_factor_strict", "lu_factor_kept"]
)
def test_turned_off_the_factor_routes_have_no_rcond_and_no_advisory(route, monkeypatch):
    """MOMWIRE_CONDITION_CHECK=0: no estimate, so neither advisory; the bits
    are the same as with the check on."""
    a = _conditioned(1e20)
    on, _, _ = _warned(_routes()[route], a.copy())
    monkeypatch.setenv(_lapack.CONDITION_CHECK_ENV, "0")
    off, cats, _ = _warned(_routes()[route], a.copy())
    assert cats == []
    assert _bits(off) == _bits(on)


def test_turned_off_solve_still_warns_through_the_pivot_screen(monkeypatch):
    monkeypatch.setenv(_lapack.CONDITION_CHECK_ENV, "0")
    a = _conditioned(1e20)
    assert _lapack._pivots_suspect(scipy.linalg.lu_factor(a)[0])
    assert _warned(_routes()["solve"], a)[1] == [_lapack.NumericallySingular]


# ---- the deck -------------------------------------------------------------------------


def _hairpin_deck(bridge_segments, gap=0.002, radius=0.001):
    """Invented: two 10 m wires `gap` apart joined by a bridge in
    `bridge_segments` segments, fed near the middle of the first, at a 20 m
    wavelength (the #2182 census probe)."""
    return f"""CM invented hairpin (momwire#2473)
CE
GW 1,21,0.,-5.,8.,0.,5.,8.,{radius}
GW 2,{bridge_segments},0.,5.,8.,{gap},5.,8.,{radius}
GW 3,21,{gap},5.,8.,{gap},-5.,8.,{radius}
GE 0,-1
FR 0,1,0,0,14.9896229
GN -1
EX 4,1,11,0,1.,0.
XQ 0
EN
"""


def _rconds(monkeypatch):
    seen = []
    real = _lapack._warn_ill

    def spy(rcond, dtype, x, stacklevel=4, bare=False):
        seen.append(float(rcond))
        return real(rcond, dtype, x, stacklevel=stacklevel + 1, bare=bare)

    monkeypatch.setattr(_lapack, "_warn_ill", spy)
    return seen


#: The condition estimate's warnings; the deck's other advisories (its short
#: segments, say) are not this file's subject.
_CONDITION = {"NumericallySingular", "IllConditioned", "LinAlgWarning"}


def _render(deck, basis="sg"):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        out = _shell.render(deck, basis=basis)
    return out, sorted({w.category.__name__ for w in seen} & _CONDITION)


def _render_unwarned(deck, monkeypatch, basis="sg"):
    """The printout with the estimate's warnings taken out entirely: what
    main printed, whose estimate never touched a value either."""
    with monkeypatch.context() as m:
        m.setattr(_lapack, "_warn_ill", lambda rcond, dtype, x, *a, **k: x)
        return _render(deck, basis)


def test_sg_warns_the_21_segment_bridge_by_name(monkeypatch):
    """Measured on Rocketlake: rcond 1.7e-24 (kappa about 6e23)."""
    rconds = _rconds(monkeypatch)
    out, warned = _render(_hairpin_deck(21))
    assert warned == ["NumericallySingular"]
    assert len(rconds) == 1 and rconds[0] < 1e-20
    assert "NEC ERROR" not in out
    # The feed impedance #2473 reported for 21 segments.
    assert "2.2102E+02" in out and "2.1266E+02" in out


@pytest.mark.parametrize(
    ("bridge", "warned"),
    [(21, ["NumericallySingular"]), (3, ["IllConditioned"]), (1, [])],
    ids=["21 segments", "3 segments", "1 segment"],
)
def test_the_answers_are_the_same_bits_with_or_without_the_advisory(
    bridge, warned, monkeypatch
):
    """rcond 1.7e-24 / 2.6e-11 / 9.7e-7: one named advisory, the other, or
    none; every printout the bytes of the same solve with no warning."""
    out, got = _render(_hairpin_deck(bridge))
    assert got == warned
    quiet, none = _render_unwarned(_hairpin_deck(bridge), monkeypatch)
    assert none == []
    assert out == quiet


def test_the_1344_fan_warns_and_keeps_its_answer():
    """rcond 6e-25 to 8e-20, and an answer bspline agrees with to 1.7e-4
    (`test_sg_fan_rise_free_space_1344.py`, untouched)."""
    from test_sg_fan_rise_free_space_1344 import SG_4, _free

    from momwire.sinusoidal_galerkin import SinusoidalGalerkinSolver

    z, cats, _ = _warned(
        lambda: complex(SinusoidalGalerkinSolver(**_free()).compute_impedance()[0])
    )
    assert _lapack.NumericallySingular in cats
    assert scipy.linalg.LinAlgWarning not in cats
    assert z == pytest.approx(SG_4, abs=1e-3)


@pytest.mark.integration
def test_the_launcher_shows_it_on_stderr_as_it_shows_ill_conditioned(tmp_path):
    """The drop-in printout never carries an advisory; in the advisories
    mode the launcher writes it to stderr, one line, the way it writes
    `IllConditioned`. Off (the default), stderr is silent for both. A
    subprocess, because pytest's own recorder would take the warnings
    before the launcher's display could."""
    import os
    import subprocess

    lines, printouts = {}, {}
    for name, bridge in (("singular", 21), ("ill", 3)):
        src = tmp_path / f"{name}.nec"
        src.write_text(_hairpin_deck(bridge))
        for mode in ("deck", "off"):
            dst = tmp_path / f"{name}-{mode}.out"
            code = (
                "import sys; from momwire.dropin.nec5 import _shell; "
                f"sys.exit(_shell.main([{str(src)!r}, {str(dst)!r}], basis='sg'))"
            )
            env = {**os.environ, _shell.ADVISORIES_ENV: mode}
            env.pop(_lapack.CONDITION_CHECK_ENV, None)
            run = subprocess.run(
                [sys.executable, "-c", code], capture_output=True, text=True, env=env
            )
            assert run.returncode == 0, run.stderr
            lines[name, mode] = [
                ln for ln in run.stderr.splitlines() if ": the matrix is" in ln
            ]
            printouts[name, mode] = dst.read_bytes()
    (singular,) = lines["singular", "deck"]
    (ill,) = lines["ill", "deck"]
    assert singular.startswith("NumericallySingular: the matrix is numerically")
    assert ill.startswith("IllConditioned: the matrix is ill-conditioned")
    assert lines["singular", "off"] == lines["ill", "off"] == []
    for name in ("singular", "ill"):
        assert printouts[name, "deck"] == printouts[name, "off"]
        assert b"numerically singular" not in printouts[name, "deck"]
