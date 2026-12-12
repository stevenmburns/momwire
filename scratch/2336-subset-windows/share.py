"""share.py PROF... : seconds (at 100 Hz) of py-spy raw stacks holding the subset
lookup frame (`_bases_touching`, or `_support_lookup`'s `touching` (the subset lookup,
before and after momwire#2336), against all samples and against the stacks
under `_accumulate_Z_subset_chunked`."""

import sys

for path in sys.argv[1:]:
    tot = look = sub = 0
    for line in open(path):
        stack, _, n = line.rstrip("\n").rpartition(" ")
        n = int(n)
        tot += n
        frames = stack.split(";")
        names = [f.split(" ", 1)[0] for f in frames]
        if any(
            f.endswith(("._bases_touching", "_support_lookup.<locals>.touching"))
            for f in names
        ):
            look += n
        if "BSplineSolver._accumulate_Z_subset_chunked" in names:
            sub += n
    print(
        f"{path}: total {tot / 100:.1f} s, subset fill {sub / 100:.1f} s, lookup {look / 100:.2f} s"
    )
