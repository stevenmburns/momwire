"""One deck through a C++ standalone executable and through its Python
launcher, for the deck-semantics fixtures of momwire#1814, #2239 and #1457.

The NEC-4.2 executables need nothing here: tests/test_standalone_nec42.py
reads every fixture deck. The nec2c executable (stdin form) and the NEC-5
razor2p executable (two-path form) are held to each new fixture by name, so
a fixture the C++ route answers differently fails rather than passes by
being missed. Each runs only where its executable's variable names one.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

NEC2C_EXE = os.environ.get("MOMWIRE_NEC2C_SIN_STANDALONE_EXE")
RAZOR2P_EXE = os.environ.get("MOMWIRE_RAZOR2P_EXE")
NOT_SERVED = b"not served by this build"
_FILL = re.compile(rb"^( {31}FILL: )\d+( msec  FACTOR: )\d+( msec)\r?$", re.M)

needs_nec2c = pytest.mark.skipif(
    not NEC2C_EXE, reason="MOMWIRE_NEC2C_SIN_STANDALONE_EXE names no built executable"
)
needs_razor2p = pytest.mark.skipif(
    not RAZOR2P_EXE, reason="MOMWIRE_RAZOR2P_EXE does not name a built momwire-razor2p"
)


def _launcher(name: str) -> str:
    found = shutil.which(name) or str(Path(sys.executable).parent / name)
    assert Path(found).exists(), found
    return found


def assert_nec2c_parity(deck: Path, tmp_path: Path) -> None:
    """The deck on stdin: the executable's printout is the launcher's, the
    FILL/FACTOR timing masked."""
    env = dict(os.environ, MOMWIRE_THREADS="1")
    exe, ref = (
        subprocess.run(
            [prog],
            input=deck.read_bytes(),
            cwd=tmp_path,
            env=env,
            capture_output=True,
            check=False,
            timeout=600,
        )
        for prog in (NEC2C_EXE, _launcher("momwire-nec2c-sinusoidal"))
    )
    assert NOT_SERVED not in exe.stdout, exe.stdout[-500:]
    assert exe.returncode == ref.returncode
    mask = rb"\1<t>\2<t>\3"
    assert _FILL.sub(mask, exe.stdout) == _FILL.sub(mask, ref.stdout)


def assert_razor2p_parity(deck: Path, tmp_path: Path) -> None:
    """``<deck> <printout>``, each program in its own directory: the same
    printout bytes."""
    outs = []
    for name, prog in (
        ("exe", RAZOR2P_EXE),
        ("launcher", _launcher("momwire-nec5-razor2p")),
    ):
        d = tmp_path / name
        d.mkdir()
        shutil.copy(deck, d / "m.nec")
        r = subprocess.run(
            [prog, "m.nec", "m.out"],
            cwd=d,
            env=dict(os.environ, MOMWIRE_THREADS="1"),
            capture_output=True,
            check=False,
            timeout=600,
        )
        assert r.returncode == 0, r
        outs.append((d / "m.out").read_bytes())
    assert NOT_SERVED not in outs[0], outs[0][-500:]
    assert outs[0] == outs[1]
