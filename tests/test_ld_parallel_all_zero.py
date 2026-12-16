"""An all-zero parallel RLC load (``LD 1`` with R = L = C = 0) refuses by name,
in every dialect and on every route (owner decision, 12-15).

Every element absent leaves a parallel RLC with Y = 0 and no impedance. nec2c,
NEC-4.2 and NEC-5 all print NaN currents and a NaN feed impedance for it;
momwire's readers used to drop the card as a zero-valued no-op (a short), and
`LoadSpec.impedance` answered an open. Neither is a reference answer, so the
card is refused in one sentence, `deck._cards.ld_rlc_refusal`, which the C++
readers (`_nec5_deck_core.cpp`'s `ld_rlc_refusal`) copy word for word.

What does NOT move: a series RLC with every element zero is a short and stays
a dropped no-op, and a parallel RLC with only some elements zero keeps its
meaning (an absent element drops out of its branch).

The decks are invented and live in `tests/fixtures/ld_parallel_all_zero/`,
where every fixture sweep (the C++ readers against Python's, the Python-free
chain drivers and `scripts/core_split/exe_compare.py` against the launchers)
reaches them too.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from momwire.deck import DeckError, parse
from momwire.deck._cards import ld_rlc_refusal
from momwire.deck._nec5 import parse_nec5
from momwire.deck.model import LoadSpec

OWN = Path(__file__).resolve().parent / "fixtures" / "ld_parallel_all_zero"

SENTENCE = (
    "LD 1 with R = L = C = 0 is a parallel load with every element zero, which "
    "has no defined impedance; this engine refuses it rather than read it as a "
    "short or an open"
)

# deck -> the dialects it is written for
REFUSED = {
    "ld1_all_zero_dipole_nec2.nec": ("nec2", "nec4"),
    "ld1_all_zero_vertical_nec42.nec": ("nec2", "nec4"),
    "ld1_all_zero_monopole_nec5.nec": ("nec5",),
}
SERVED = {
    "ld0_all_zero_and_partial_ld1.nec": ("nec2", "nec4"),
    "ld0_all_zero_and_partial_ld1_nec5.nec": ("nec5",),
}


def _text(name: str) -> str:
    return (OWN / name).read_text()


def _parse(text: str, dialect: str):
    return parse_nec5(text) if dialect == "nec5" else parse(text, dialect=dialect)


def _specs(text: str, dialect: str) -> list[LoadSpec]:
    loads = _parse(text, dialect).loads
    return [ld.spec if dialect == "nec5" else ld[2] for ld in loads]


def test_the_sentence_is_the_shared_one():
    assert ld_rlc_refusal("parallel", 0.0, 0.0, 0.0) == SENTENCE
    assert ld_rlc_refusal("parallel", -0.0, 0.0, -0.0) == SENTENCE
    assert ld_rlc_refusal("series", 0.0, 0.0, 0.0) is None
    for r, l, c in ((50.0, 0.0, 0.0), (0.0, 1e-6, 0.0), (0.0, 0.0, 1e-11)):
        assert ld_rlc_refusal("parallel", r, l, c) is None


# --- the readers ------------------------------------------------------------


@pytest.mark.parametrize(
    "name, dialect", [(n, d) for n, ds in REFUSED.items() for d in ds]
)
def test_every_reader_refuses_the_card(name, dialect):
    with pytest.raises(DeckError) as exc:
        _parse(_text(name), dialect)
    assert str(exc.value) == SENTENCE


@pytest.mark.parametrize(
    "name, dialect", [(n, d) for n, ds in SERVED.items() for d in ds]
)
def test_the_series_short_drops_and_the_partial_loads_read(name, dialect):
    # the all-zero LD 0 is dropped; the four partial parallel cards read as
    # written
    assert _specs(_text(name), dialect) == [
        LoadSpec("parallel", r=220.0),
        LoadSpec("parallel", l=2.2e-6),
        LoadSpec("parallel", c=4.7e-11),
        LoadSpec("parallel", l=1.0e-6, c=1.2e-10),
    ]


def test_the_cxx_readers_say_the_same_words():
    from momwire import _accel

    acc = _accel.acc
    if acc is None or not hasattr(acc, "nec4_deck_dump"):
        pytest.skip("no accelerator with the C++ deck readers loaded")
    for name, dialects in REFUSED.items():
        raw = _text(name).encode("latin-1")
        for dialect in dialects:
            dump = (
                acc.nec5_deck_dump(raw, "parse")
                if dialect == "nec5"
                else acc.nec4_deck_dump(raw, dialect)
            )
            head = dump.split("\n", 1)[0]
            assert head.startswith("parse !"), (name, dialect, head)
            message = bytes.fromhex(head.split(" ", 3)[3]).decode("utf-8")
            assert message == SENTENCE, (name, dialect)


# --- the API ------------------------------------------------------------------


def test_a_load_spec_cannot_hold_it():
    with pytest.raises(DeckError) as exc:
        LoadSpec("parallel")
    assert str(exc.value) == SENTENCE
    with pytest.raises(DeckError):
        LoadSpec("parallel", r=0.0, l=-0.0, c=0.0)


def test_partial_zeros_keep_their_meaning():
    """An absent element drops out of its branch, as before: each value is
    the one `LoadSpec.impedance` returned at 14.2 MHz on main (4c9e7227),
    to the last bit."""
    f = 14.2e6
    assert LoadSpec("series").impedance(f) == 0j
    assert LoadSpec("parallel", r=50.0).impedance(f) == complex(50.0, 0.0)
    assert LoadSpec("parallel", l=2e-6).impedance(f) == 178.44246272390026j
    assert LoadSpec("parallel", c=5e-11).impedance(f) == -224.16189167872582j
    z = LoadSpec("parallel", l=1e-6, c=1.2e-10).impedance(f)
    assert z == 1993.8318001867704j


# --- the launchers ------------------------------------------------------------


def _nec2c(text: str, basis: str) -> str:
    import io

    from momwire.dropin.nec2c import _portal

    with _portal.engine_scope():
        _portal.configure_engine(["--basis", basis], io.StringIO())
        return _portal.file_printout(text)


def _nec42(text: str, basis: str) -> str:
    from momwire.dropin.nec5 import _nec4

    return _nec4.render(text, basis=basis)


def _nec5(text: str, basis: str) -> str:
    from momwire.dropin.nec5._shell import render

    return render(text, basis=basis)


LAUNCHERS = {
    "nec2c-bs2": (_nec2c, "bs2", "ld1_all_zero_dipole_nec2.nec"),
    "nec2c-sinusoidal": (_nec2c, "sinusoidal", "ld1_all_zero_dipole_nec2.nec"),
    "nec42-bs2": (_nec42, "bs2", "ld1_all_zero_vertical_nec42.nec"),
    "nec42-sinusoidal": (_nec42, "sinusoidal", "ld1_all_zero_vertical_nec42.nec"),
    "nec5-bs2": (_nec5, "bs2", "ld1_all_zero_monopole_nec5.nec"),
    "nec5-razor2p": (_nec5, "razor2p", "ld1_all_zero_monopole_nec5.nec"),
}


@pytest.mark.parametrize("launcher", sorted(LAUNCHERS))
def test_every_launcher_prints_the_refusal(launcher):
    run, basis, name = LAUNCHERS[launcher]
    out = run(_text(name), basis)
    assert "INTERNAL ERROR" not in out
    assert SENTENCE in out
    assert "CURRENTS AND LOCATION" not in out


SEAMS = {"razor2p": "nec5_razor_seam", "bs2": "nec5_bspline_seam"}


@pytest.mark.parametrize("basis", sorted(SEAMS))
def test_the_cxx_seams_print_the_python_refusal(basis):
    from momwire import _accel

    acc = _accel.acc
    if acc is None or not hasattr(acc, SEAMS[basis]):
        pytest.skip("no accelerator with the C++ seams loaded")
    answer = getattr(acc, SEAMS[basis])(
        (OWN / "ld1_all_zero_monopole_nec5.nec").read_bytes()
    )
    assert answer["route"] == "refused", answer["route"]
    assert answer["message"] == SENTENCE
