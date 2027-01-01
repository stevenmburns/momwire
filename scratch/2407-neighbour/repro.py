"""Which full-wave dipole gives 4852 - 288j alone and 4406 + 1428j beside a
0 V port on the next segment (the brief's numbers)."""

from rules import np, solve, zin

for L, f in (
    (0.94, 299792458.0),
    (4.8, 60e6),
    (10.0, 28e6),
    (10.0, 30e6),
    (10.0, 29e6),
    (10, 14.2e6 * 2),
):
    for a in (2e-5, 1e-4, 2e-4, 5e-4, 1e-3):
        if L > 1:
            a *= 1
        h = L / 21
        w = [np.array([(0, -L / 2, 0.0), (0, L / 2, 0)])]
        z = [zin(solve("shipped", w, [[21]], fd, f, a)[0], [0] * len(fd))
             for fd in ([(0, L / 2, 1.0)], [(0, L / 2, 1.0), (0, L / 2 + h, 0.0)])]  # fmt: skip
        print(L, f / 1e6, a, *(f"{x:.1f}" for x in z))
