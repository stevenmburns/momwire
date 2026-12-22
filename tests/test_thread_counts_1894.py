"""Table builds and the times line take the thread count that was asked for
(momwire#1894). A thread count may change scheduling only."""

from __future__ import annotations

import numpy as np
import pytest

from momwire import _near_interface as ni
from momwire import _times


@pytest.fixture
def physical(monkeypatch):
    """A 16-core box, whatever this one is."""
    monkeypatch.setattr(ni, "_physical_cpu_count", lambda: 16)


@pytest.mark.parametrize(
    ("env", "want"),
    [
        (None, 16),
        ("", 16),
        ("junk", 16),
        ("0", 16),
        ("-3", 16),
        ("1", 1),
        ("2", 2),
        ("8", 8),
        ("64", 16),
    ],
)
def test_the_table_thread_count_is_held_to_the_request(
    monkeypatch, physical, env, want
):
    if env is None:
        monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    else:
        monkeypatch.setenv("OMP_NUM_THREADS", env)
    assert ni._table_threads() == want


def test_the_column_twin_asks_for_the_requested_workers(monkeypatch, physical):
    """The crossing fill's column twin (`_twin_columns`) is handed the
    requested count. (It held the retired crossing table's build to it until
    0.110.0, momwire#1878.)"""
    seen = []

    def spy(*args, **kw):
        seen.append(args[9])  # the n_threads slot of near_interface_six_columns
        return np.zeros((1, ni.N_KEYS), dtype=complex)

    monkeypatch.setattr(ni._nia, "near_interface_six_columns", spy, raising=False)
    k_p = 2.0 * np.pi * 3.6e6 / 299792458.0
    offsets = np.array([0, 1], dtype=np.intp)
    for env, want in (("2", 2), ("1", 1)):
        monkeypatch.setenv("OMP_NUM_THREADS", env)
        ni._twin_columns(
            k_p,
            complex(0.5, -0.1),
            np.array([0.5]),
            offsets,
            np.array([0.1]),
            np.array([-0.1]),
            ni._LAM_MULT,
        )
        assert seen[-1] == want
    assert len(seen) == 2


def test_the_times_line_reports_the_fill_threads(monkeypatch):
    monkeypatch.delenv("MOMWIRE_THREADS", raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    assert _times.fill_threads() == 3
    with _times.answering("test") as t:
        line = t.line()
    assert " threads=3 " in line
