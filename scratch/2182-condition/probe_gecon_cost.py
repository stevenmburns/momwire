"""momwire#2182: what gecon (and lange) cost beside getrf/getrs, by order n,
at 1 and 8 BLAS threads. Median of 5 on a random complex matrix shaped like a
MoM Z (dominant diagonal). Rocketlake is shared: read ratios, not absolutes."""

import time

import numpy as np
import scipy.linalg
from threadpoolctl import threadpool_limits

rng = np.random.default_rng(2182)


def med(f, reps=5):
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


for threads in (1, 8):
    with threadpool_limits(limits=threads):
        for n in (100, 300, 1000, 2000, 4392):
            a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
            a += n * np.eye(n)
            a = np.asfortranarray(a)
            b = np.ones((n, 1), dtype=complex, order="F")
            getrf, getrs, gecon, lange = scipy.linalg.get_lapack_funcs(
                ("getrf", "getrs", "gecon", "lange"), (a,)
            )
            t_lange = med(lambda lange=lange, a=a: lange("1", a))
            anorm = lange("1", a)
            reps = 3 if n > 2000 else 5
            t_getrf = med(
                lambda getrf=getrf, a=a: getrf(a.copy(order="F"), overwrite_a=True),
                reps,
            )
            lu, ipiv, _ = getrf(a.copy(order="F"))
            t_getrs = med(
                lambda getrs=getrs, lu=lu, ipiv=ipiv, b=b: getrs(
                    lu, ipiv, b.copy(order="F")
                ),
                reps,
            )
            t_gecon = med(
                lambda gecon=gecon, lu=lu, anorm=anorm: gecon(lu, anorm, norm="1"), reps
            )
            print(
                f"threads={threads} n={n:5d} getrf={t_getrf:.4f} getrs={t_getrs:.5f} "
                f"lange={t_lange:.5f} gecon={t_gecon:.5f} "
                f"(lange+gecon)/getrf={(t_lange + t_gecon) / t_getrf:.3f}",
                flush=True,
            )
