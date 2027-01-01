# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
import os
import glob
import sys

os.environ["MOMWIRE_X_FEED_GAP"] = sys.argv[1]
from momwire.dropin.nec5 import _shell
import corpuszs

for n in (11, 33, 99, 297):
    t = open(glob.glob(f"../../tests/data/bend_exact_kernel_2494/sw_{n}.*")[0]).read()
    print(sys.argv[1], n, corpuszs.zs(_shell.render(t, basis="bs2", dialect="nec5")))
