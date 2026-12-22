"""The first retirement in the feature registry: `crossing_table` (momwire#1878).

`crossing_table` (momwire#1860 L5) was OPT-IN: its on path (one table per
frequency for the crossing rows) is deleted and every caller gets the default
answer, the off one. It is kept in `_features.RETIRED` so that no old way of
asking for it fails. What is held here:

- the registry's shape: a retired name has no `FEATURES` entry, its variable
  and keyword are the ones it had, and the notice is one sentence;
- the keyword on (through the production seam: the drop-in's own solver
  construction) prints the notice and answers bit for bit as off and unset,
  on both formulations that honoured it (bs2, razor2p);
- the variable on does the same, once a process; "0" is quiet;
- a caller naming it to `requested` / `enabled` / `check` / `default_on` gets
  the default, and line 2 never names it.

The executable (`tests/test_standalone_nopython.py`,
`test_a_retired_feature_runs_as_unset`) and the warm-server keys
(`tests/test_features_registry.py`, `tests/test_eznec_client_c.py`) are held
where their neighbours are.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from momwire import _features as F
from momwire import _lapack
from momwire.bspline import BSplineSolver
from momwire.razor import RazorSolver

NAME = "crossing_table"
RETIRED = F.RETIRED[NAME]
NOTE = (
    "crossing_table was retired in 0.110.0 (momwire#1878); the option is "
    "ignored and the default crossing evaluation is used"
)

# The synthetic EFHW-like inverted L of momwire#1860 (not a user's model): a
# 3 m rod under a 10 m vertical, the deck whose crossing rows the table read.
EFHW = """CM EFHW-like inverted L, buried 3 m rod, 4 m counterpoise at 1 cm, GN 2 average ground
CM efhw_lo 141 segs
CE
GW 1 30 0 0 0 0 0 10 0.001
GW 2 9 0 0 0 0 0 -3 0.008
GW 3 90 0 0 10 30 0 10 0.001
GW 4 12 -0.02 0 0.01 -4 0 0.01 0.001
GE -1
GN 2 0 0 0 13 0.005
FR 0 1 0 0 3.6 0
EX 0 1 1 0 1 0
XQ
EN
"""

CLASSES = {"bs2": BSplineSolver, "razor2p": RazorSolver}


@pytest.fixture
def unset(monkeypatch):
    """Every feature variable unset, and the once-a-process notes re-armed."""
    for f in F.FEATURES.values():
        for var in (f.env, *f.aliases):
            monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv(RETIRED.env, raising=False)
    monkeypatch.setattr(F, "_removed_env_warned", False)
    monkeypatch.setattr(F, "_retired_env_noted", False)
    return monkeypatch


def test_the_registry_shape():
    assert set(F.RETIRED).isdisjoint(F.FEATURES)
    with pytest.raises(TypeError):
        F.RETIRED["x"] = RETIRED  # type: ignore[index]
    for name, r in F.RETIRED.items():
        assert r.name == name
        assert r.env == F.ENV_PREFIX + name.upper()
        assert r.kwarg in (None, name)
        assert r.release.count(".") == 2 and r.issue > 0 and r.path
    assert (RETIRED.release, RETIRED.issue, RETIRED.answer) == ("0.110.0", 1878, False)
    assert F.retired_note(NAME) == NOTE


def _render(basis, monkeypatch, *, env=None, kwarg=None):
    """The drop-in's printout of EFHW and its first factored Z, with the
    variable set to `env` and every `basis` solver the drop-in constructs
    handed ``crossing_table=kwarg`` (None: neither)."""
    from momwire.dropin.nec5 import _shell

    with monkeypatch.context() as m:
        if env is not None:
            m.setenv(RETIRED.env, env)
            m.setattr(F, "_removed_env_warned", False)
            m.setattr(F, "_retired_env_noted", False)
        if kwarg is not None:
            cls = CLASSES[basis]
            real_init = cls.__init__

            def init(self, *a, **k):
                k[NAME] = kwarg
                real_init(self, *a, **k)

            m.setattr(cls, "__init__", init)
        Z = []
        real = _lapack.lu_factor

        def keep(a, *x, **k):
            Z.append(np.array(a, copy=True))
            return real(a, *x, **k)

        m.setattr(_lapack, "lu_factor", keep)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            text = _shell.render(EFHW, basis=basis, dialect="nec5")
    notes = [str(w.message) for w in seen if issubclass(w.category, FutureWarning)]
    assert Z, "no factor ran"
    return text, Z[0], notes


@pytest.mark.integration  # five drop-in printouts a basis: 7-11 s on Rocketlake
@pytest.mark.parametrize("basis", sorted(CLASSES))
def test_on_answers_as_off_with_one_notice(unset, basis):
    text, z, notes = _render(basis, unset)
    assert notes == []
    assert "ANTENNA INPUT PARAMETERS" in text
    # The keyword, through the drop-in's own construction.
    k_text, k_z, k_notes = _render(basis, unset, kwarg=True)
    assert k_text == text and k_z.tobytes() == z.tobytes()
    assert k_notes and set(k_notes) == {NOTE}
    k_text, k_z, k_notes = _render(basis, unset, kwarg=False)
    assert (k_text, k_z.tobytes(), k_notes) == (text, z.tobytes(), [])
    # The variable: on draws the note, once a process; "0" is quiet.
    e_text, e_z, e_notes = _render(basis, unset, env="1")
    assert e_text == text and e_z.tobytes() == z.tobytes()
    assert e_notes == [NOTE]
    e_text, e_z, e_notes = _render(basis, unset, env="0")
    assert (e_text, e_z.tobytes(), e_notes) == (text, z.tobytes(), [])
    # Line 2 names no feature either way.
    assert "+" not in text.splitlines()[1]


def test_bind_accepts_the_keyword_and_binds_nothing(unset):
    wire = [[[0.0, -2.5, 10.0], [0.0, 2.5, 10.0]]]
    kw = dict(wires=wire, n_per_edge_per_wire=[[21]], wire_radius=1e-3)
    plain = BSplineSolver(**kw)
    with pytest.warns(FutureWarning, match=r"crossing_table was retired in 0\.110\.0"):
        on = BSplineSolver(**kw, crossing_table=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        off = BSplineSolver(**kw, crossing_table=False)
    assert NAME not in plain.features_bound
    assert on.features_bound == plain.features_bound == off.features_bound


def test_a_caller_naming_it_gets_the_default(unset):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        # Nothing asked: None, the default decides (the docstring's contract).
        assert F.requested(NAME) is None
        assert F.requested(NAME, False) is False
        assert F.enabled(NAME) is False
        assert F.enabled(NAME, False) is False
        assert F.default_on(NAME) is False
        F.check(NAME)  # nothing to refuse
    with pytest.warns(FutureWarning, match="option is ignored"):
        assert F.enabled(NAME, True) is False
    unset.setenv(RETIRED.env, "on")
    unset.setattr(F, "_removed_env_warned", False)
    unset.setattr(F, "_retired_env_noted", False)
    with pytest.warns(FutureWarning, match="option is ignored"):
        assert F.active() == []
    assert F.stamp() == "" and NAME not in F.stamped()


def test_requested_answers_only_when_something_asked(unset):
    assert F.requested(NAME) is None
    unset.setenv(RETIRED.env, "0")
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        assert F.requested(NAME) is False  # asked off: quiet
    unset.setenv(RETIRED.env, "1")
    unset.setattr(F, "_removed_env_warned", False)
    unset.setattr(F, "_retired_env_noted", False)
    with pytest.warns(FutureWarning, match="option is ignored"):
        assert F.requested(NAME) is False
    unset.delenv(RETIRED.env)
    with pytest.warns(FutureWarning, match="option is ignored"):
        assert F.requested(NAME, True) is False


def test_every_registry_query_has_a_retired_answer(unset):
    """A retired name never raises KeyError: no family honours it or has a
    row for it, it is never withheld, and it is "certified" everywhere,
    because what every caller gets is the default path, which runs
    everywhere. It is never active, so never stamped; deferring it to `bind`
    is a TypeError that names it retired."""
    for solver in F.SOLVERS:
        assert F.honours(NAME, solver) is False
        assert F.family(NAME, solver) is None
        assert F.withheld(NAME, True, solver=solver) is False
        assert F.certified(NAME, solver=solver) is True
    assert F.certified(NAME, "exe", basis="nec42-sinusoidal") is True
    assert F._certified_as_run(NAME, None, "python") is True
    unset.setenv(RETIRED.env, "1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        assert NAME not in F.stamped() and NAME not in F.active()
    with pytest.raises(TypeError, match="crossing_table is retired"):
        F.bind(object(), "bspline", deferred=(NAME,))


DECK = (
    Path(__file__).parent
    / "fixtures"
    / "razor_printout_3a"
    / "node_gap_two_sources.nec"
)


@pytest.mark.parametrize(
    ("value", "noted"), [("1", True), (" On ", True), ("0", False), (None, False)]
)
def test_the_routed_launcher_prints_the_note_on_stderr(
    unset, capfd, tmp_path, value, noted
):
    """Through the launcher entry as a process runs it (`_shell.main`,
    advisories routed, MOMWIRE_ADVISORIES unset so they go to a sink): the
    note is the shell's own line on the real stderr, once, as the
    executables print it; "0" and unset print nothing."""
    from momwire.dropin.nec5 import _shell

    unset.delenv(_shell.ADVISORIES_ENV, raising=False)
    if value is not None:
        unset.setenv(RETIRED.env, value)
    out = tmp_path / "out.txt"
    assert _shell.main([str(DECK), str(out)]) == 0
    assert "ANTENNA INPUT PARAMETERS" in out.read_text(encoding="latin-1")
    err = capfd.readouterr().err
    assert err.count(NOTE) == (1 if noted else 0), err
    if noted:
        assert f"{NOTE}\n" in err
    # Once a process: a second deck in it prints nothing more.
    assert _shell.main([str(DECK), str(out)]) == 0
    assert NOTE not in capfd.readouterr().err


def test_the_thin_client_reads_the_note_as_the_registry_does(unset):
    import momwire_serve_client as mech

    assert set(mech.RETIRED_NOTES) == set(F.RETIRED) == mech.FEATURE_RETIRED
    for name, (var, answer, note) in mech.RETIRED_NOTES.items():
        r = F.RETIRED[name]
        assert (var, answer, note) == (r.env, r.answer, F.retired_note(name))
    for value in ("1", " On ", "TRUE", "0", "", "maybe", None):
        env = {} if value is None else {RETIRED.env: value}
        with unset.context() as m:
            if value is not None:
                m.setenv(RETIRED.env, value)
            assert mech.retired_env_notes(env) == F.retired_env_notes()
