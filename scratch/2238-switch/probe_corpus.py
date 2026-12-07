"""momwire#2238: `partial_rotational_symmetry` over momwire's nec_portal
corpus (tests/fixtures/nec_portal, invented and catalog decks).

    python probe_corpus.py MODE [bs2|sinusoidal]

MODE "dense" (no variable), "rot" (MOMWIRE_X_ROTATIONAL_SYMMETRY=1) or
"partial" (MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY=1). One JSON line per deck:
the sha256 prefix of the first group's port admittance and coefficients (or
of the refusal), the reading the route took, and Y itself for the
comparison. Run "dense" and "rot" on the base commit and on the branch with
PYTHONPATH selecting the tree: the switch off, they must be identical. Run
"partial" on the branch and compare its Y with "dense" (`summarise_corpus`
in the same file, `python probe_corpus.py compare A.jsonl B.jsonl`)."""

import hashlib
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "tests" / "fixtures" / "nec_portal"
ENVS = {
    "dense": {},
    "rot": {"MOMWIRE_X_ROTATIONAL_SYMMETRY": "1"},
    "partial": {"MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY": "1"},
}


def one(path, basis):
    from momwire.deck import build_solver, parse

    text = path.read_text()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = build_solver(parse(text, dialect="nec2"), basis=basis).solver
            ps = s.compute_port_solution()
    except Exception as exc:  # noqa: BLE001 - a refusal is a result here
        msg = f"{type(exc).__name__}: {exc}"
        return {"refused": hashlib.sha256(msg.encode()).hexdigest()[:16]}
    smap = getattr(s, "_rotational_map", None)
    reading = None
    if smap is not None:
        reading = (
            f"mirror {smap.group.name}"
            if smap.group is not None
            else f"split {smap.n_sectors}"
            if getattr(smap, "split", None) is not None
            else f"harmonic {smap.n_sectors}"
        )
    y = np.ascontiguousarray(ps.y)
    x = np.ascontiguousarray(ps.coeffs)
    return {
        "sha": hashlib.sha256(y.tobytes() + x.tobytes()).hexdigest()[:16],
        "reading": reading,
        "y": [[v.real, v.imag] for v in y.ravel()],
    }


def main():
    if sys.argv[1] == "compare":
        a = {json.loads(ln)["deck"]: json.loads(ln) for ln in open(sys.argv[2])}
        b = {json.loads(ln)["deck"]: json.loads(ln) for ln in open(sys.argv[3])}
        worst, served = 0.0, []
        for k in sorted(a):
            if "y" not in a[k] or "y" not in b[k]:
                continue
            ya = np.array([complex(*v) for v in a[k]["y"]])
            yb = np.array([complex(*v) for v in b[k]["y"]])
            d = float(np.max(np.abs(ya - yb)) / np.max(np.abs(yb)))
            if b[k].get("reading") or a[k].get("reading"):
                served.append((k, a[k].get("reading"), b[k].get("reading"), d))
            worst = max(worst, d)
        for row in served:
            print(json.dumps(row))
        print(json.dumps({"decks": len(a), "served": len(served), "worst_dY": worst}))
        return
    mode, basis = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "bs2")
    for k in [k for f in ENVS.values() for k in f]:
        os.environ.pop(k, None)
    os.environ.update(ENVS[mode])
    for path in sorted(CORPUS.glob("*.deck")):
        out = {"deck": path.stem, "mode": mode, "basis": basis, **one(path, basis)}
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
