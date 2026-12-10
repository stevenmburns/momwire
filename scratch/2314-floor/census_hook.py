"""momwire#2314 corpus census: loaded by a .pth only when MW2314_CENSUS names
a directory. Wraps `_below_interface._binding_crossing_nodes` and logs, for
every multi-node crossing deck any process checks, the old verdict
(closest pair < 0.02 m) beside the new one (some pair < its own floor)."""

import json
import os
import sys


def _install():
    out = os.environ.get("MW2314_CENSUS")
    if not out:
        return
    import importlib.abc

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "momwire._below_interface":
                return None
            for f in sys.meta_path:
                if f is self or not hasattr(f, "find_spec"):
                    continue
                spec = f.find_spec(name, path, target)
                if spec is not None:
                    break
            else:
                return None
            loader = spec.loader
            orig_exec = loader.exec_module

            def exec_module(module):
                orig_exec(module)
                _wrap(module, out)

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())


def _wrap(mod, out):
    import numpy as np

    orig = mod._binding_crossing_nodes

    def wrapped(crossing, groups, polylines, radii):
        res = orig(crossing, groups, polylines, radii)
        sep, a, floor, _i, _j, pts = res
        iu, ju = np.triu_indices(len(pts), 1)
        seps = np.hypot(pts[iu, 0] - pts[ju, 0], pts[iu, 1] - pts[ju, 1])
        old = bool(seps.min() < mod.MIN_CROSSING_NODE_SEPARATION_M)
        new = bool(sep < floor)
        rec = {
            "old_refuse": old,
            "new_refuse": new,
            "min_sep": float(seps.min()),
            "bind_sep": sep,
            "bind_a": a,
            "max_a": float(max(radii)),
            "n_nodes": len(crossing),
            "test": os.environ.get("PYTEST_CURRENT_TEST", ""),
            "argv": " ".join(sys.argv)[:300],
        }
        with open(os.path.join(out, f"c{os.getpid()}.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        return res

    mod._binding_crossing_nodes = wrapped


_install()
