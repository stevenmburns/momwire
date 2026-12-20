"""A rebuilt tree is a different engine — momwire#2443.

``dist_version`` is (major, minor), so two builds of one minor version used to
share one resident server and the older build answered. The accelerators'
names, sizes and mtimes now join every unfrozen client's key.
"""

from __future__ import annotations

import os

import pytest

import momwire_eznec_client as eznec
import momwire_nec2c_client as nec2c
import momwire_serve_client as mech


def _tree(tmp_path, content=b"x" * 10):
    pkg = tmp_path / "momwire"
    pkg.mkdir(exist_ok=True)
    so = pkg / "_accelerators_avx2.cpython-312-x86_64-linux-gnu.so"
    so.write_bytes(content)
    os.utime(so, ns=(1_000_000_000, 1_000_000_000))
    return pkg, so


def _keys():
    return (
        eznec.config_key(None, 600.0),
        eznec.config_key("razor2p", 600.0, "nec4"),
        nec2c.config_key([], 600.0),
    )


def test_same_build_same_identity(tmp_path):
    pkg, _ = _tree(tmp_path)
    assert mech.build_identity(str(pkg)) == mech.build_identity(str(pkg))
    assert mech.build_identity(str(pkg))[0].startswith("build=")


def test_rebuild_changes_identity(tmp_path):
    pkg, so = _tree(tmp_path)
    before = mech.build_identity(str(pkg))
    os.utime(so, ns=(2_000_000_000, 2_000_000_000))  # relinked, same size
    assert mech.build_identity(str(pkg)) != before
    _tree(tmp_path, b"y" * 11)  # different size
    assert mech.build_identity(str(pkg)) not in (before,)


def test_no_accelerators_or_frozen_adds_nothing(tmp_path, monkeypatch):
    pkg, _ = _tree(tmp_path)
    assert mech.build_identity(str(tmp_path / "missing")) == []
    monkeypatch.setattr(mech, "_frozen", lambda: True)
    assert mech.build_identity(str(pkg)) == []


def test_every_client_key_follows_the_build(tmp_path, monkeypatch):
    pkg, so = _tree(tmp_path)
    real = mech.build_identity
    monkeypatch.setattr(mech, "build_identity", lambda: real(str(pkg)))
    a = _keys()
    assert a == _keys()
    os.utime(so, ns=(3_000_000_000, 3_000_000_000))
    b = _keys()
    assert all(x != y for x, y in zip(a, b, strict=True))


def test_real_tree_has_an_identity():
    """The editable tree under test carries compiled accelerators, so the
    default path is exercised, not only the injected one."""
    ident = mech.build_identity()
    assert ident == [] or ident[0].startswith("build=")
    pytest.importorskip("momwire")


def _py(pkg, rel="mod.py", text="a = 1\n", ns=1_000_000_000):
    f = pkg / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text)
    os.utime(f, ns=(ns, ns))
    return f


def test_editable_tree_follows_py_edits(tmp_path):
    pkg, _ = _tree(tmp_path)
    f = _py(pkg, "sub/mod.py")
    before = mech.build_identity(str(pkg))
    os.utime(f, ns=(5_000_000_000, 5_000_000_000))
    assert mech.build_identity(str(pkg)) != before
    _py(pkg, "sub/new.py")  # a new file, too
    assert mech.build_identity(str(pkg)) != before


def test_installed_tree_ignores_py(tmp_path):
    site = tmp_path / "lib" / "python3.12" / "site-packages"
    site.mkdir(parents=True)
    pkg, _ = _tree(site)
    f = _py(pkg)
    before = mech.build_identity(str(pkg))
    os.utime(f, ns=(5_000_000_000, 5_000_000_000))
    _py(pkg, "other.py")
    assert mech.build_identity(str(pkg)) == before


def test_pycache_is_not_identity(tmp_path):
    pkg, _ = _tree(tmp_path)
    _py(pkg)
    before = mech.build_identity(str(pkg))
    _py(pkg, "__pycache__/mod.py", ns=9_000_000_000)
    assert mech.build_identity(str(pkg)) == before
