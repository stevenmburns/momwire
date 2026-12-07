"""Invented turned LPDAs on RazorSolver: the cost rule's verdict
(momwire#2047). python probe_razor.py"""

import math
import random
import time
import warnings

import numpy as np

from momwire import razor
from momwire._accel import acc
from momwire.razor import RazorSolver

warnings.simplefilter("ignore")


def turned(k, n=30, tau=0.93, seed=2061):
    rng = random.Random(seed + k)
    t = set(rng.sample(range(n), k))
    wires, L, x = [], 1.5, 0.0
    for i in range(n):
        if i in t:
            th, ph = rng.uniform(0.2, 1.4), rng.uniform(0.0, 2 * math.pi)
            d = np.array(
                [math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)]
            )
        else:
            d = np.array([0.0, 1.0, 0.0])
        c = np.array([x, 0.0, 0.0])
        wires.append(np.array([c - 0.5 * L * d, c + 0.5 * L * d]))
        x += 2 * 0.06 * L
        L *= tau
    return wires


if __name__ == "__main__":
    for k in (0, 6, 8, 9, 10, 11):
        for nsegs in (15, 21, 31):
            acc.razor_reuse_cache_clear()
            s = RazorSolver(
                wires=turned(k),
                nsegs=nsegs,
                wire_radius=0.003,
                wavelength=2.0,
                nec5_quadrature=True,
                extended_kernel=True,
                pair_reuse=True,
            )
            t0 = time.perf_counter()
            s.compute_port_solution()
            st = razor._PAIR_REUSE_STATS[0]
            P = 30 * nsegs
            P *= P
            print(
                k,
                nsegs,
                round(time.perf_counter() - t0, 3),
                s.pair_reuse_declined,
                st
                and (
                    round(st["classes"] / P, 3),
                    round(st["rep_evals"] / P, 3),
                    st["groups"],
                ),
            )
