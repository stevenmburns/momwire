"""Z fingerprints over invented decks (b12 byte-identity harness).

usage: python fingerprint.py OUT.jsonl [--far-only|--no-far]

Each case: one deck x environment flags (nec2_far_approx, pair_reuse) x
route (fused fill, or `_FILL_ROWS_ACCEL = False`, the two-pass band). Writes
one line per case: the sha256 of the assembled Z's bytes and of Zin's.
"""

import hashlib
import json
import os
import sys
import numpy as np
from momwire import sinusoidal as sn
from momwire.deck import build_solver, parse_nec2
from momwire.deck._nec4 import parse_nec4

WIRES = """GW 1 41 0 0 -5 0 0 5 0.001
GW 2 23 1 0 -5 1 0 5 0.003
GW 3 60 2 0 -6 2 3 6 0.002
"""


def lift(w, dz):
    out = []
    for ln in w.strip().splitlines():
        f = ln.split()
        f[5] = repr(float(f[5]) + dz)
        f[8] = repr(float(f[8]) + dz)
        out.append(" ".join(f))
    return "\n".join(out) + "\n"


GROUNDS = {
    "free": ("GE 0\n", WIRES),
    "pec": ("GE 1\nGN 1\n", lift(WIRES, 7.0)),
    "fresnel": ("GE 1\nGN 0 0 0 0 13 0.005\n", lift(WIRES, 7.0)),
    "somm": ("GE 1\nGN 2 0 0 0 13 0.005\n", lift(WIRES, 7.0)),
}
# A junction with a radius step, so the NEC-4 dialect's junction (and its
# kernel) is live.
JWIRES = """GW 1 41 0 0 -5 0 0 5 0.001
GW 2 23 0 0 5 1.5 0 5 0.003
GW 3 60 0 0 -5 2 3 -6 0.002
"""
ARRAY = "".join(
    f"GW {i + 1} 120 {1.3 * i} 0 -6 {1.3 * i} 0.4 6 {0.001 + 0.0005 * (i % 2)}\n"
    for i in range(4)
)
ARRAY_G = {
    "free": ("GE 0\n", ARRAY),
    "pec": ("GE 1\nGN 1\n", lift(ARRAY, 8.0)),
}


def deck(ge, wires, ek=False, kh=None, freq=30.0):
    s = "CM b12 fingerprint deck (invented)\nCE\n" + wires + ge
    if ek:
        s += "EK 0\n"
    if kh is not None:
        s += f"KH 0 0 0 0 {kh}\n"
    s += f"EX 0 1 5 0 1 0\nFR 0 1 0 0 {freq} 0\nXQ\nEN\n"
    return s


def run(name, text, env, fused=True, dialect="nec2"):
    for k in ("MOMWIRE_X_NEC2_FAR_APPROX", "MOMWIRE_X_PAIR_REUSE"):
        os.environ.pop(k, None)
    os.environ.update(env)
    sn._FILL_ROWS_ACCEL = fused
    try:
        model = (parse_nec4 if dialect == "nec4" else parse_nec2)(text)
        s = build_solver(model, basis="sinusoidal").solver
        geom = s._build_geometry()
        G, _ = s._assemble_Z(geom, s.k)
        zin, cur = s.compute_impedance()
        z = np.concatenate(
            [
                np.atleast_1d(np.asarray(zin, dtype=complex)),
                np.asarray(cur, dtype=complex).ravel(),
            ]
        )
        rec = {
            "case": name,
            "z": hashlib.sha256(np.ascontiguousarray(G).tobytes()).hexdigest()[:16],
            "zin": hashlib.sha256(np.ascontiguousarray(z).tobytes()).hexdigest()[:16],
            "zin0": str(complex(z.ravel()[0])),
            "nec4": bool(s._nec4_live(geom)),
            "reuse": getattr(s, "pair_reuse_declined", "n/a"),
        }
    except Exception as e:  # noqa: BLE001 — a refusal is recorded as its own fingerprint
        rec = {"case": name, "error": f"{type(e).__name__}: {e}"[:160]}
    finally:
        sn._FILL_ROWS_ACCEL = True
    return rec


cases = []
mode = sys.argv[2] if len(sys.argv) > 2 else ""
for g, (ge, w) in GROUNDS.items():
    for ek in (False, True):
        for fused in (True, False):
            tag = f"{g}-{'ek' if ek else 'rk'}-{'fused' if fused else 'band'}"
            if mode != "--far-only":
                cases.append((f"off-{tag}", deck(ge, w, ek), {}, fused, "nec2"))
            if mode != "--no-far":
                cases.append(
                    (
                        f"far-{tag}",
                        deck(ge, w, ek, kh=0.3),
                        {"MOMWIRE_X_NEC2_FAR_APPROX": "1"},
                        fused,
                        "nec2",
                    )
                )
    if mode != "--far-only" and g in ("free", "pec"):
        for fused in (True, False):
            jw = JWIRES if g == "free" else lift(JWIRES, 7.0)
            cases.append(
                (
                    f"nec4-{g}-{'fused' if fused else 'band'}",
                    deck(ge, jw),
                    {},
                    fused,
                    "nec4",
                )
            )
    if mode != "--far-only" and g == "somm":
        cases.append(("nec4-somm", deck(ge, lift(JWIRES, 7.0)), {}, True, "nec4"))
for g, (ge, w) in ARRAY_G.items():
    for ek in (False, True):
        for far in (False, True):
            if (far and mode == "--no-far") or (not far and mode == "--far-only"):
                continue
            env = {"MOMWIRE_X_PAIR_REUSE": "1"}
            if far:
                env["MOMWIRE_X_NEC2_FAR_APPROX"] = "1"
            cases.append(
                (
                    f"reuse-{'far' if far else 'off'}-{g}-{'ek' if ek else 'rk'}",
                    deck(ge, w, ek, kh=0.3 if far else None, freq=60.0),
                    env,
                    True,
                    "nec2",
                )
            )
            env2 = dict(env, MOMWIRE_X_PAIR_REUSE="0")
            cases.append(
                (
                    f"noreuse-{'far' if far else 'off'}-{g}-{'ek' if ek else 'rk'}",
                    deck(ge, w, ek, kh=0.3 if far else None, freq=60.0),
                    env2,
                    True,
                    "nec2",
                )
            )
with open(sys.argv[1], "w") as fh:
    for c in cases:
        rec = run(*c)
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
print(len(cases), "cases")
