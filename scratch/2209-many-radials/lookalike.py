"""Amendment 6: the invented look-alike (`specs.l_deck`) through production at
the change, per deck: Z, whether the plan clamped, Z with the sub-floor pairs
zeroed on top (P5, `g1.zero_sub_floor`), and Z with `GRAZING_CLAMP` off (or
the refusal).

    python lookalike.py --basis razor2p --out F.json [--names A;B]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time
import warnings
from pathlib import Path

import momwire

import g1
import specs


def solve(text, basis, *, zero=False, clamp=True):
    from momwire import _below_interface as bi
    from momwire import razor
    from momwire.deck._nec5 import parse_nec5
    from momwire.dropin.nec5 import _serve

    seen = []
    orig_r = razor.RazorSolver._below_plane_grazing_refusal
    orig_sp = bi.serve_plan

    def rz(self, *a, **k):
        out = orig_r(self, *a, **k)
        seen.append(bool(getattr(self, "_grazing_clamped", False)))
        return out

    def sp(*a, **k):
        plan = orig_sp(*a, **k)
        seen.append(bool(plan.get("grazing_clamped", False)))
        return plan

    g1.COUNT.clear()
    g1.COUNT.update(plan_clamps=0, domain_clips=0, zeroed_pairs=0)
    with warnings.catch_warnings(), contextlib.ExitStack() as st:
        warnings.simplefilter("ignore")
        razor.RazorSolver._below_plane_grazing_refusal = rz
        bi.serve_plan = sp
        st.callback(setattr, razor.RazorSolver, "_below_plane_grazing_refusal", orig_r)
        st.callback(setattr, bi, "serve_plan", orig_sp)
        if not clamp:
            st.callback(setattr, bi, "GRAZING_CLAMP", bi.GRAZING_CLAMP)
            bi.GRAZING_CLAMP = False
        if zero:
            st.enter_context(g1.zero_sub_floor())
        try:
            z = complex(
                _serve.serve(parse_nec5(text), basis=basis).sources[0].impedance
            )
            why = None
        except Exception as e:  # noqa: BLE001 — a refusal is a recorded outcome
            z, why = None, f"{type(e).__name__}: {str(e)[:120]}"
    return z, why, any(seen), dict(g1.COUNT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--basis", default="razor2p")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--names", default=None)
    ap.add_argument("--no-variants", action="store_true")
    ap.add_argument("--lc", action="store_true")
    args = ap.parse_args()
    names = specs.l_names()
    if args.lc:
        names = {}
        for sb in (10, 33):
            names[f"LC n=32 slope=1.8 segb={sb} m=1"] = (32, 1.8, sb, 1, True)
            names[f"LCfree n=32 slope=1.8 segb={sb} m=1"] = (32, 1.8, sb, 1, False)
    if args.names:
        names = {k: names[k] for k in args.names.split(";")}
    meta = dict(momwire_file=momwire.__file__, basis=args.basis)
    print(meta, flush=True)
    rows = []
    for name, a in names.items():
        text = specs.lc_deck(*a) if args.lc else specs.l_deck(*a)
        rec = dict(name=name, sha=specs.sha(text))
        t0 = time.time()
        z, why, clamped, _ = solve(text, args.basis)
        rec.update(z=repr(z), why=why, clamped=clamped, secs=time.time() - t0)
        line = f"{name:<32s} {args.basis} {why or f'{z:.3f}'} clamped={clamped}"
        if not args.no_variants and z is not None:
            zz, _w, _c, cnt = solve(text, args.basis, zero=True)
            zo, wo, _c2, _ = solve(text, args.basis, clamp=False)
            rec.update(
                z_zero=repr(zz), zero_count=cnt, z_noclamp=repr(zo), noclamp_why=wo
            )
            line += (
                f" | |Z-Z_P5|={abs(z - zz):.4f} zeroed={cnt.get('zeroed_pairs')} "
                f"min_th={cnt.get('min_theta_deg', float('nan')):.4f} | clamp off: "
                + (wo[:60] if wo else f"{zo:.3f}")
            )
        rows.append(rec)
        print(line + f" ({time.time() - t0:.0f}s)", flush=True)
        args.out.write_text(json.dumps(dict(meta=meta, rows=rows), indent=1))
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
