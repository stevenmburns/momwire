"""`--dist loadgroup` really groups: the items of one xdist_group share a worker.

The default lane runs `-n auto --dist loadgroup` (pyproject addopts), and the
groups are load-bearing twice over: tests/conftest.py's hook puts the portal
files on one worker because they share server state (momwire#403), and the
module-fixture files on one worker so their fixture is paid once, not once
per worker.

Grouping can lapse with no failure anywhere. pytest 9.2.0 (2026-10-27) moved a
node's id to ``_id``, so pytest-xdist 3.8.0's ``item._nodeid = "<id>@<group>"``
set a dead attribute and loadgroup degraded to plain load: the PR lane's
`test` job ran ~19 min where it had run ~9, with the summed call time flat,
because four workers each compiled test_razor_core_standalone's ~80 C++
objects at once in its module fixture (pytest-dev/pytest-xdist#1386).

pytest-xdist 3.9.0 (2026-12-11) stopped rewriting node ids at all: a worker
sends the controller its group names beside the ids ("pytest owns test node
IDs", xdist/remote.py), so an id carrying ``@group`` is no longer the mark of
a grouped item and this file no longer reads one (momwire#2328). It holds the
two halves that can still lapse instead:

* the worker's side: every item tests/conftest.py's hook meant to group
  carries its ``xdist_group`` marker, which is what xdist reads the name from;
* the controller's side, behaviourally: a throwaway session under
  ``-n 2 --dist loadgroup`` runs a grouped set of slow items and every one
  must land on one worker. Under plain ``load`` they spread over both.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

# Grouped itself, so the check is never vacuous: run alone, it still holds
# the marker on its own item; in the lane it also holds every item
# tests/conftest.py's hook grouped.
pytestmark = pytest.mark.xdist_group("loadgroup_tripwire")


def _groups(item) -> str:
    names = {
        str(m.args[0] if m.args else m.kwargs.get("name", "default"))
        for m in item.iter_markers("xdist_group")
    }
    return "_".join(sorted(names))


def test_every_item_meant_for_a_group_carries_its_marker(request):
    grouped = [(item, _groups(item)) for item in request.session.items]
    grouped = [(item, g) for item, g in grouped if g]
    assert request.node in [item for item, _ in grouped]
    assert _groups(request.node) == "loadgroup_tripwire"


_SESSION = textwrap.dedent(
    """
    import os, pathlib, time
    import pytest

    OUT = pathlib.Path(os.environ["TRIPWIRE_OUT"])

    @pytest.mark.parametrize("k", range(6))
    @pytest.mark.xdist_group("g")
    def test_grouped(k):
        time.sleep(0.25)
        (OUT / f"grouped{k}").write_text(os.environ["PYTEST_XDIST_WORKER"])

    @pytest.mark.parametrize("k", range(6))
    def test_loose(k):
        (OUT / f"loose{k}").write_text(os.environ["PYTEST_XDIST_WORKER"])
        # wait (bounded) until both workers have taken a loose item, so a
        # busy box that starts one worker late cannot hand one all of them
        end = time.time() + 20
        while time.time() < end:
            seen = {p.read_text() for p in OUT.glob("loose*")}
            if len(seen) == 2:
                break
            time.sleep(0.05)
    """
)


def test_the_controller_keeps_a_group_on_one_worker(tmp_path):
    # A fresh session in its own rootdir, so none of this repo's addopts,
    # conftest or markers reach it: only xdist's own scheduling is measured.
    (tmp_path / "test_session.py").write_text(_SESSION)
    out = tmp_path / "out"
    out.mkdir()
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-c",
            "/dev/null",
            "--rootdir",
            str(tmp_path),
            "-n",
            "2",
            "--dist",
            "loadgroup",
            str(tmp_path / "test_session.py"),
        ],
        cwd=tmp_path,
        env={**os.environ, "TRIPWIRE_OUT": str(out)},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    grouped = {(out / f"grouped{k}").read_text() for k in range(6)}
    loose = {(out / f"loose{k}").read_text() for k in range(6)}
    assert len(grouped) == 1, (
        f"the six items of one xdist_group ran on workers {sorted(grouped)}: "
        "--dist loadgroup is scheduling them as plain load (the pytest 9.2.0 / "
        "pytest-xdist 3.8.0 lapse, pytest-dev/pytest-xdist#1386)"
    )
    # the control: ungrouped items of the same cost do spread over the pair,
    # so "one worker" above is the group's doing and not a lone worker's
    assert len(loose) == 2, f"ungrouped items ran only on {sorted(loose)}"
