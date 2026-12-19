import json
import sys

for f in sys.argv[1:]:
    rows = json.load(open(f))
    print(f"== {f}")
    prev = None
    for r in rows:
        bo, bn = r["off"][1], r["on"][1]
        d = bn - bo
        step_on = None if prev is None else bn - prev[1]
        step_off = None if prev is None else bo - prev[0]
        print(
            f"  n={r['n']:4d} h/a={r['h_over_a']:7.2f} half h/a={r['h_over_a'] / 2:6.2f}  B_off={bo:+.5e} B_on={bn:+.5e}  dB(on-off)={d:+.3e}"
            + ("" if prev is None else f"  step off {step_off:+.2e} on {step_on:+.2e}")
        )
        prev = (bo, bn)
