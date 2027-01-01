"""momwire#2407: the candidate rules (rules.py) on invented antennas, each x1
answer against its own case's refined mesh. Ports stay at fixed PLACES: odd
multipliers keep each on a segment centre, and from x3 on two ports that were
neighbours at x1 are three segments apart, where every rule but `off` breaks
both, so the reference favours none of them. A load run has a second reading,
the one NEC's LD range means: one load per segment of whatever mesh, total
fixed (`spread`), whose limit is a distributed load.

  python study.py [case substring]   -> study.jsonl, a table on stdout
"""

import json
import sys

from rules import RULES, np, solve, zin

A = 0.5e-3
SOIL = dict(ground_z=0.0, ground_eps=(13.0, 0.005), ground_model="sommerfeld")
OUT = "study.jsonl"


def line(*p):
    return np.array(p, float)


def dip(L, z=0.0):
    return [line((0, -L / 2, z), (0, L / 2, z))]


# name: wires, counts, f, a, ports [(wire, segment at x1)] feed first,
# loads {port: ohms}, driven ports, solver keywords, finest multiplier
def case(w, n, f, ports, loads=None, drive=(0,), a=A, top=27, **kw):
    return dict(w=w, n=n, f=f, p=ports, zl=loads or {}, d=drive, a=a, top=top, kw=kw)


FW, HW = 28.2e6, 14.2e6  # a 10 m dipole near full and half wave
ENV = {
    "fw": (dip(10), [[21]], FW, {}, 27),
    "hw": (dip(10), [[21]], HW, {}, 27),
    "soil": (dip(10, 2.0), [[21]], FW, SOIL, 9),
    "buried": (dip(10, -0.5), [[21]], 7.1e6, SOIL, 9),
}
CASES = {}
for e, (w, n, f, kw, top) in ENV.items():

    def add(tag, *c, _w=w, _n=n, _f=f, _kw=kw, _t=top, _e=e, **k):
        CASES[f"{_e}/{tag}"] = case(_w, _n, _f, *c, top=_t, **k, **_kw)  # fmt: skip

    add("alone", [(0, 10)])
    add("0V next", [(0, 10), (0, 11)])
    add("50 ohm next", [(0, 10), (0, 11)], {1: 50})
    add("1k+j2k next", [(0, 10), (0, 11)], {1: 1000 + 2000j})
    add("both driven", [(0, 10), (0, 11)], None, (0, 1))
    add("0V one apart", [(0, 10), (0, 12)])
    add("0V both sides", [(0, 10), (0, 9), (0, 11)])
    add("trap pair, feed away", [(0, 10), (0, 4), (0, 5)], {1: 1500j, 2: 1500j})
    add("trap, 20 ohm beside", [(0, 10), (0, 4), (0, 5)], {1: 3000j, 2: 20})
    add(
        "run 3 clear",
        [(0, 10), (0, 3), (0, 4), (0, 5)],
        {k: 20 + 20j for k in (1, 2, 3)},
    )
    add(
        "run 3 beside feed",
        [(0, 10), (0, 11), (0, 12), (0, 13)],
        {k: 20 + 20j for k in (1, 2, 3)},
    )
    add(
        "run 10 clear",
        [(0, 15)] + [(0, k) for k in range(2, 12)],
        {k: 10 + 10j for k in range(1, 11)},
    )
    add(
        "run all",
        [(0, 10)] + [(0, k) for k in range(21) if k != 10],
        {k: 5 + 5j for k in range(21)},
    )
    add(
        "run all 100",
        [(0, 10)] + [(0, k) for k in range(21) if k != 10],
        {k: 100 for k in range(21)},
    )
    # a loading coil spread over 2, 3, 5, 10 segments: the same total, so the
    # high impedance a run can have
    for n_c in (2, 3, 5, 10):
        add(
            f"coil {n_c} segs clear",
            [(0, 15)] + [(0, k) for k in range(3, 3 + n_c)],
            {k: 3000j / n_c for k in range(1, n_c + 1)},
        )
for z, kw, tag, top in ((0.0, {}, "", 27), (-0.5, SOIL, " buried", 9)):
    f = FW if not kw else 7.1e6
    bend = [line((0, -5, z), (0, 0, z), (5, 0, z))]
    for nm, (w, n, p) in {
        "open end": (dip(10, z), [[21]], [(0, 0), (0, 1)]),
        "end seg fed 2nd": (dip(10, z), [[21]], [(0, 1), (0, 0)]),
        "bend, across it": (bend, [[11, 11]], [(0, 10), (0, 11)]),
        "bend, before it": (bend, [[11, 11]], [(0, 10), (0, 9)]),
    }.items():
        CASES[nm + tag + "/alone"] = case(w, n, f, p[:1], top=top, **kw)
        CASES[nm + tag + "/0V next"] = case(w, n, f, p, top=top, **kw)
    tee = [
        line((0, 0, z), (0, 5, z)),
        line((0, 0, z), (0, -5, z)),
        line((0, 0, z), (3, 0, z)),
    ]
    for t, p in (("alone", [(0, 0)]), ("0V next", [(0, 0), (0, 1)])):
        CASES["3-wire joint" + tag + "/" + t] = case(
            tee, [[11], [11], [7]], f, p, top=top, **kw
        )


def arc(w, npe, seg):
    e = np.sqrt((np.diff(w, axis=0) ** 2).sum(1))
    h = np.concatenate([np.full(n, x / n) for n, x in zip(npe, e)])
    return float(h[:seg].sum() + h[seg] / 2)


def run(c, rule, m, spread=False, cond=False):
    npe = [[k * m for k in e] for e in c["n"]]
    ports, zl, loads, drv = [], [], {}, []
    for i, (w, s) in enumerate(c["p"]):
        z = c["zl"].get(i, 0)
        if spread and i in c["zl"]:
            subs = [(s * m + k, z / m) for k in range(m)]
        else:
            subs = [(s * m + (m - 1) // 2, z)]
        for sg, zz in subs:
            v = complex(i in c["d"] and sg == s * m + (m - 1) // 2)
            if v:
                drv.append(len(ports))
            if zz:
                loads[len(ports)] = zz
            ports.append((w, arc(c["w"][w], npe[w], sg), v))
            zl.append(zz)
    # the feed must be port 0 when it carries a load of its own
    k = drv[0]
    Y, nb, nu, cd = solve(
        rule, c["w"], npe, ports, c["f"], c["a"], loads, drv, cond, **c["kw"]
    )
    o = [k] + [j for j in range(len(ports)) if j != k]
    d = [o.index(j) for j in drv]
    return zin(Y[np.ix_(o, o)], [zl[j] for j in o], d), nb, nu, cd


if __name__ == "__main__":
    want = sys.argv[1] if len(sys.argv) > 1 else ""
    with open(OUT, "a") as fh:
        for name, c in CASES.items():
            if want not in name:
                continue
            row = dict(case=name)
            ref = {r: run(c, r, c["top"])[0] for r in ("off", "all")}
            row["ref"] = {k: [v.real, v.imag] for k, v in ref.items()}
            if ("run" in name or "coil" in name) and c["top"] >= 9:
                sp = {r: run(c, r, 9, True)[0] for r in ("off", "all")}
                row["spread"] = {k: [v.real, v.imag] for k, v in sp.items()}
            else:
                sp = None
            print(f"\n{name}: refined x{c['top']} broken {ref['all']:.2f} unbroken {ref['off']:.2f}"
                  + (f"; spread x9 broken {sp['all']:.2f} unbroken {sp['off']:.2f}" if sp else ""))  # fmt: skip
            for r in RULES:
                z, nb, nu, cd = run(c, r, 1, cond=True)
                row[r] = [z.real, z.imag, nb, nu, cd]
                e = [abs(z - t) / abs(t) for t in ref.values()]
                if sp:
                    e += [abs(z - t) / abs(t) for t in sp.values()]
                print(f"  {r:8s} {z:22.3f} breaks {nb:2d} n {nu:3d} cond {cd:7.1e} err% "
                      + " ".join(f"{100 * x:7.3f}" for x in e), flush=True)  # fmt: skip
            fh.write(json.dumps(row) + "\n")
            fh.flush()
