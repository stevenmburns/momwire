"""cProfile of one bs2 solve (momwire#2316), the second in its process.

Usage: python prof.py DECK off|rot|partial
"""

import cProfile
import os
import pstats
import sys
import warnings

CFG = sys.argv[2]
if CFG == "rot":
    os.environ["MOMWIRE_X_ROTATIONAL_SYMMETRY"] = "1"
elif CFG == "partial":
    os.environ["MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY"] = "1"


def main():
    # imported here: the features bind from the environment set above
    from momwire.deck import build_solver, parse

    warnings.simplefilter("ignore")
    text = open(sys.argv[1]).read()
    # the first solve warms the process's caches (the Sommerfeld stores)
    build_solver(parse(text), basis="bs2").solver.compute_port_solution()
    solver = build_solver(parse(text), basis="bs2").solver
    pr = cProfile.Profile()
    pr.enable()
    solver.compute_port_solution()
    pr.disable()
    pstats.Stats(pr).sort_stats("cumulative").print_stats(r"momwire", 45)


main()
