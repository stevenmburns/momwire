# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
"""The drawn-gap answer (x3 mesh, 2 radii) of the designs in ak_top.txt."""

import json
import warnings
import importlib

warnings.simplefilter("ignore")
import numpy as np
import drawnref as D

D.install()
D.use(2.0, 3)
import antennaknobs.web.examples  # noqa
from antennaknobs.web import adapter

with open("ak_ref.jsonl", "w") as fh:
    for name in open("ak_top.txt").read().split():
        r = dict(design=name)
        try:
            cls = importlib.import_module(f"{adapter.DESIGNS_PKG}.{name}").Builder
            e = adapter._make_momwire_engine(
                {"momwire_model": "bs2", "model_options": {"feed_break": True}}, cls()
            )
            r["z"] = [
                [complex(v).real, complex(v).imag] for v in np.atleast_1d(e.impedance())
            ]
        except Exception as ex:
            r["error"] = f"{type(ex).__name__}: {str(ex)[:150]}"
        fh.write(json.dumps(r) + "\n")
        fh.flush()
