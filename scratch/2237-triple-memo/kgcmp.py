"""Target 2's hard gate over keygate.sh's output: head `on` (TripleKeyMap)
against head `on_py` (the numpy route) and base 45cfbe28 `on`; head `off`
against base `off`."""

import json
import sys

head = [json.loads(line) for line in open(sys.argv[1])]
base = [json.loads(line) for line in open(sys.argv[2])]
H = {(r["deck"], r["mode"]): r for r in head}
B = {(r["deck"], r["mode"]): r for r in base}
bad = 0
for deck in dict.fromkeys(r["deck"] for r in head):
    on, py, off = H[(deck, "on")], H[(deck, "on_py")], H[(deck, "off")]
    bon, boff = B[(deck, "on")], B[(deck, "off")]
    checks = {
        "on=py Z": on["Z"] == py["Z"],
        "on=py stats": on["stats"] == py["stats"],
        "on=py reps": on["urep_chain"] == py["urep_chain"]
        and on["designed_calls"] == py["designed_calls"],
        "on=base Z": on["Z"] == bon["Z"],
        "on=base stats": on["stats"] == bon["stats"],
        "on=base reps": on["urep_chain"] == bon["urep_chain"],
        "off=base Z": off["Z"] == boff["Z"],
        "zin": on["zin"] == py["zin"] == bon["zin"] and off["zin"] == boff["zin"],
    }
    ok = all(checks.values())
    bad += not ok
    keyed = on["routes"].get("keyed_main_splits", 0)
    print(
        f"{deck:24s} {'SAME' if ok else 'DIFF ' + str([k for k, v in checks.items() if not v])}"
        f"  keyed={keyed} declined={on['routes'].get('keyed_declined', 0)}"
        f"  classes={on['stats']['classes']} merged={on['stats']['merged']}"
        f"  fill on {bon['fill_s']:.2f} -> {on['fill_s']:.2f} s"
    )
print("decks", len(dict.fromkeys(r["deck"] for r in head)), "BAD", bad)
