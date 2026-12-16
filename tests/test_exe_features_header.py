"""The executables' feature tables are the registry, regenerated.

`standalone/exe_features.h` is written by `scripts/gen_exe_features_header.py`
from `momwire._features`: the aliases, the removed variables, the carried
features with their reach and default, the basis-only and ignored rows, and
the pragma features. A header that is not that script's output, byte for
byte, is stale: a promotion in the registry would not reach the executables.
What each table means to the executables is held in
test_features_registry.py, test_feature_solvers_1980.py and
test_deck_pragma.py, against the header.
"""

import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _generator():
    spec = importlib.util.spec_from_file_location(
        "gen_exe_features_header", ROOT / "scripts" / "gen_exe_features_header.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_header_is_the_registry_regenerated():
    header = ROOT / "standalone" / "exe_features.h"
    assert header.read_text(encoding="utf-8") == _generator().render()


def test_the_main_reads_the_tables_from_the_header_only():
    # one copy: the main includes the header and restates no table
    main = (ROOT / "standalone" / "momwire_razor2p.cpp").read_text(encoding="utf-8")
    assert main.count('#include "exe_features.h"') == 1
    for decl in (
        "FEATURE_ALIASES[]",
        "REMOVED_ENV[]",
        "struct ExeFeature",
        "EXE_FEATURES[] =",
        "EXE_FEATURE_BASES[]",
        "EXE_IGNORED[]",
        "PRAGMA_FEATURES[] =",
    ):
        assert decl not in main, decl
