"""momwire#2309 reference: the six above-ground Sommerfeld lambda-integrals at
high precision, written for this issue and independent of the evaluator under
test (no momwire import, no shared quadrature, no shared Bessel functions).

Definitions (only these are shared with momwire, from `_sommerfeld`'s
docstring): gamma(lam, k) = sqrt(lam^2 - k^2) with cuts running down from +k
(spelled sqrt(-i(lam-k)) sqrt(i(lam+k))), the kernel pair in its textbook
two-term form

    D1 = 2/(g1+g2) - 2 k2^2 / (g2 (k1^2+k2^2))
    D2 = 2/(k1^2 g2 + k2^2 g1) - 2 / (g2 (k1^2+k2^2))

(evaluated at `dps` digits, so the cancellation the issue is about costs the
reference nothing), and the six integrands over x = lam rho

    0: D2 e lam^3 (J1/x - J0)     1: D2 g2^2 e J0 lam    2: D2 g2 e J1 lam^2
    3: -D2 e lam^3 J1/x           4: D2 e J0 lam         5: D1 e J0 lam

with e = exp(-g2 h), integrated over lam from 0 to infinity.

Contour (not the evaluator's fig-13/14 machines):
  0 -> (1+i) d -> L + i d -> L          above both downward cuts
  then the real axis L -> infinity, past every branch point: for h > 0 the
  envelope e^{-lam h} ends it (Gauss-Legendre chunks one J0 half-period
  long); at h = 0 the decay is algebraic and mp.quadosc sums the periods.
d and L are knobs; `--check` runs two contours and two precisions per point.

usage: python ref_mp.py points.json out.json [dps] [--check]
points.json: {"eps_t": [re, im], "k2": k2, "pts": [[rho, h], ...]}
out.json:    {"dps":.., "rows": [{"rho","h","six": [[re, im] x6], "check": ..}]}
"""

import json
import sys

import mpmath as mp


def gamma(lam, k):
    return mp.sqrt(-1j * (lam - k)) * mp.sqrt(1j * (lam + k))


def make_f(rho, h, k1, k2, kind):
    """kind: 'J' (J0, J1), 'H1' (H1/2), 'H2' (H2/2)."""
    k1s, k2s = k1 * k1, k2 * k2
    memo = {}

    def six(lam):
        key = (lam.real, lam.imag) if isinstance(lam, mp.mpc) else (lam, 0)
        hit = memo.get(key)
        if hit is not None:
            return hit
        lam = mp.mpc(lam)
        g1 = gamma(lam, k1)
        g2 = gamma(lam, k2)
        d1 = 2 / (g1 + g2) - 2 * k2s / (g2 * (k1s + k2s))
        d2 = 2 / (k1s * g2 + k2s * g1) - 2 / (g2 * (k1s + k2s))
        e = mp.exp(-g2 * h)
        x = lam * rho
        if kind == "J":
            if abs(x) < mp.mpf(10) ** (-mp.mp.dps // 2):
                b0 = 1 - x * x / 4
                b1 = x / 2 - x**3 / 16
            else:
                b0 = mp.besselj(0, x)
                b1 = mp.besselj(1, x)
        elif kind == "H1":
            b0 = mp.hankel1(0, x) / 2
            b1 = mp.hankel1(1, x) / 2
        else:
            b0 = mp.hankel2(0, x) / 2
            b1 = mp.hankel2(1, x) / 2
        b1x = b1 / x if x != 0 else mp.mpf(1) / 2
        c = d2 * e
        l2 = lam * lam
        l3 = l2 * lam
        out = (
            c * (b1x - b0) * l3,
            c * g2 * g2 * b0 * lam,
            c * g2 * b1 * l2,
            -c * b1x * l3,
            c * b0 * lam,
            d1 * e * b0 * lam,
        )
        memo[key] = out
        return out

    return six


_NODES = {}


def _gl(degree):
    """Gauss-Legendre nodes on [-1, 1] at the working precision (cached)."""
    key = (degree, mp.mp.prec)
    if key not in _NODES:
        from mpmath.calculus.quadrature import GaussLegendre

        _NODES[key] = GaussLegendre(mp.mp).calc_nodes(degree, mp.mp.prec + 20)
    return _NODES[key]


def _rule(g, a, b, degree):
    """(int g, int |g|) over a -> b by one Gauss-Legendre rule."""
    mid = (a + b) / 2
    half = (b - a) / 2
    acc = [mp.mpc(0)] * 6
    l1 = [mp.mpf(0)] * 6
    for x, w in _gl(degree):
        v = g(mid + half * x)
        for i in range(6):
            acc[i] += w * v[i]
            l1[i] += w * abs(v[i])
    return [half * s for s in acc], [abs(half) * s for s in l1]


def segment(g, a, b, tol, depth=30):
    """int_a^b of the 6-vector g (a, b real or complex): 48- vs 96-node
    Gauss-Legendre, bisecting where they disagree, per component, by more
    than tol times that component's int |g| over the piece (an L1 criterion,
    so an oscillation that cancels inside a piece cannot force depth)."""
    lo, _ = _rule(g, a, b, 5)
    hi, l1 = _rule(g, a, b, 6)
    ok = all(abs(p - q) <= tol * s for p, q, s in zip(lo, hi, l1))
    if ok or depth == 0:
        if not ok:
            print(f"warning: depth exhausted at {a}..{b}", file=sys.stderr)
        return hi
    m = (a + b) / 2
    left = segment(g, a, m, tol, depth - 1)
    right = segment(g, m, b, tol, depth - 1)
    return [p + q for p, q in zip(left, right)]


def path_integral(six, pts, tol):
    tot = [mp.mpc(0)] * 6
    for a, b in zip(pts[:-1], pts[1:]):
        v = segment(six, a, b, tol)
        tot = [p + q for p, q in zip(tot, v)]
    return tot


def ray_breaks(t_end, step):
    out = [mp.mpf(0)]
    s = step / 64
    while out[-1] + s < step:
        out.append(out[-1] + s)
        s *= 2
    while out[-1] < t_end:
        out.append(out[-1] + step)
    return out


def evaluate(eps_t, k2, rho, h, dfac=0.5, lfac=3.0):
    k2 = mp.mpf(k2)
    k1 = k2 * mp.sqrt(mp.mpc(*eps_t))
    if mp.im(k1) > 0:
        k1 = mp.conj(k1)
    rho = mp.mpf(rho)
    h = mp.mpf(h)
    kmax = max(abs(k1), k2)
    d = dfac * k2
    L = lfac * kmax + 1 / rho
    fJ = make_f(rho, h, k1, k2, "J")
    # horizontal run, geometric breaks from the branch-point scale out to L
    xs = [mp.mpf(0)]
    x = d
    while x < L:
        xs.append(x)
        x *= 1.5
    pts = [mp.mpc(0), mp.mpc(d, d)] + [mp.mpc(v, d) for v in xs[2:]]
    pts += [mp.mpc(L, d), mp.mpc(L, 0)]
    # The kernel pair is evaluated in its two-term form, which loses up to
    # 2 log10(lam/k) digits (~16 at lam ~ 1e7): run at dps >= 40, so that
    # what survives is still past this fixed per-piece target.
    tol = mp.mpf("1e-18")
    head = path_integral(fJ, pts, tol)
    # the real-axis tail [L, inf): past every branch point, J only.
    if h > 0:
        # e^{-g2 h} ~ e^{-lam h}: chunk by the J0 half-period and stop where
        # the envelope is below 10^-(dps+5).
        end = L + 25 * mp.log(10) / h
        step = mp.pi / rho
        n = int(mp.ceil((end - L) / step))
        brk = [L + i * step for i in range(n + 1)]
        tail = path_integral(fJ, [mp.mpc(v) for v in brk], tol)
    else:
        # h = 0: algebraic, oscillatory decay -- quadosc (series acceleration
        # over the J0 periods), one component at a time on the memoised f.
        tail = [
            mp.quadosc(lambda t, i=i: fJ(mp.mpc(t))[i], [L, mp.inf], omega=rho)
            for i in range(6)
        ]
    rays = tail
    return [head[i] + rays[i] for i in range(6)]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    check = "--check" in sys.argv
    src, dst = args[0], args[1]
    dps = int(args[2]) if len(args) > 2 else 40
    spec = json.load(open(src))
    rows = []
    for rho, h in spec["pts"]:
        mp.mp.dps = dps
        six = evaluate(spec["eps_t"], spec["k2"], rho, h)
        row = {"rho": rho, "h": h, "six": [[float(v.real), float(v.imag)] for v in six]}
        if check:
            # a second contour at a second precision: the agreement bounds the
            # reference's own error.
            mp.mp.dps = dps + 8
            alt = evaluate(spec["eps_t"], spec["k2"], rho, h, dfac=0.3, lfac=5.0)
            row["check"] = max(
                float(abs(a - b) / abs(b)) if b != 0 else float(abs(a))
                for a, b in zip(six, alt)
            )
        rows.append(row)
        print(json.dumps({"rho": rho, "h": h, "check": row.get("check")}), flush=True)
    json.dump(
        {"dps": dps, "eps_t": spec["eps_t"], "k2": spec["k2"], "rows": rows},
        open(dst, "w"),
    )


if __name__ == "__main__":
    main()
