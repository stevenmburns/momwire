"""momwire#2253: the column twin's cached calls on any deck, counted.

    python deck_probe.py DECK.nec

Run from anywhere with the momwire venv's python (no argument but the deck;
OMP_NUM_THREADS and every MOMWIRE_* variable act as they do on `serve`).
Serves the deck through the bs2 NEC-5 drop-in (`serve(..., basis="bspline")`)
and prints, to stdout, one JSON line per `near_interface_six_columns` call
that carries a column cache, then one `summary` line. Counting only: every
call is passed through unchanged and no value, switch or cache is touched.

Per call (`call`):
  columns       non-empty columns handed to the twin
  far           of those, steepest-descent columns (never cached)
  keys          distinct cache keys (rho, a_head, lam_top) over the rest
  shared        columns whose key another column of the call also has
  misses, hits  the cache's counters, this call's increments
  fresh_peak    the cache's `fresh_peak` after the call (bytes; the most
                fresh head + mid bytes ONE call has held, so far)
  dropped       the cache's `dropped`, this call's increment
  evictions     the cache's evictions, this call's increment
  entries, bytes  the cache's entries and bytes after the call
  max_K         the largest column rule (nodes), head + mid + tail
  max_hm_bytes  the largest head + mid entry, 16 K_hm doubles

The keys, far flags and K are a Python mirror of the C++ rule
(`column_extents`, `column_head_mid`, `column_tail`, `far_column`), checked
equal to `_near_interface._column_rule`'s length; the counters are the
cache's own. The summary adds totals, the call count and the peak RSS.
"""

from __future__ import annotations

import json
import math
import resource
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

KILL = 60.0
RAYS_FROM_HEAD = 1.0
SDP_KR_MIN, SDP_KRHO_MIN, SDP_SPREAD = 30.0, 20.0, 2.0


def _sub_seed_count(edges, rho):
    lat = 2.0 * math.pi / rho if rho > 0 else math.inf
    n, lo = 0, edges[0]
    for e in edges[1:]:
        while True:
            step = min(e - lo, lat)
            if lo > 0.0:
                step = min(step, lo)
            if lo + step >= e:
                break
            lo += step
            n += 1
        lo = e
        n += 1
    return n


def _extents(rho, k_p, k_m, s_min, lam_mult):
    kk = max(k_p, abs(k_m))
    a_head = 1.1 * kk
    lam_top = lam_mult * kk
    if s_min > 0.0 and KILL / s_min < lam_top:
        lam_kill = KILL / s_min
        a_head = max(2.2 * k_p, min(a_head, lam_kill))
        lam_top = max(1.5 * a_head, lam_kill)
    if rho > 0.0 and rho * a_head >= RAYS_FROM_HEAD:
        lam_top = a_head
    return a_head, lam_top


def _counts(rho, k_p, k_m, s_min, lam_mult, p, ng):
    """(K_head + K_mid, K) of one column's rule."""
    a_head, lam_top = _extents(rho, k_p, k_m, s_min, lam_mult)
    e = {0.0, a_head} | {a_head * i / 7.0 for i in range(1, 7)}
    for m in (k_p, abs(k_m.real)):
        for w in (0.0, -0.15, 0.15, -0.4, 0.4):
            v = m * (1.0 + w)
            if 0.0 < v < a_head:
                e.add(v)
    n_hm = _sub_seed_count(sorted(e), rho)
    if lam_top > a_head:
        n_hm += _sub_seed_count([a_head, lam_top], rho)
    scale = math.sqrt(2.0) / (s_min + rho)
    step = min(0.25 * scale, lam_top)
    x, nt = 0.0, 0
    while x < KILL * scale:
        x += step
        step *= 2.0
        nt += 1
    pan = 1 << p
    k_hm = n_hm * pan * ng
    return k_hm, k_hm + nt * pan * 16 * (2 if rho > 0 else 1), (a_head, lam_top)


def _far(rho, z, k_p):
    if not (rho > 0.0) or k_p * rho < SDP_KRHO_MIN or z.size == 0:
        return False
    kr = k_p * float(np.min(np.hypot(rho, z)))
    if kr < SDP_KR_MIN:
        return False
    t = np.arctan2(rho, z)
    return not ((t.max() - t.min()) * 0.5 * math.sqrt(kr) > SDP_SPREAD)


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    text = Path(sys.argv[1]).read_bytes().decode("latin-1")
    from momwire import _near_interface as ni
    from momwire.deck._nec5 import parse_nec5
    from momwire.dropin.nec5._serve import serve

    nia = ni._nia
    orig = nia.near_interface_six_columns
    tot = Counter()
    peak = {"fresh_peak": 0, "max_K": 0, "max_hm_bytes": 0, "max_shared": 0}

    def probe(k_p, k_m, rho, off, z, zp, lam_mult, p, detour, nt, gx, gw, **kw):
        cache = kw.get("cache")
        if cache is None:
            return orig(
                k_p, k_m, rho, off, z, zp, lam_mult, p, detour, nt, gx, gw, **kw
            )
        sdp = kw.get("sdp", True)
        r_a, o_a = np.asarray(rho, dtype=float), np.asarray(off)
        z_a, zp_a = np.asarray(z, dtype=float), np.asarray(zp, dtype=float)
        keys, n_far, n_col, max_k, max_hm = [], 0, 0, 0, 0
        for c in range(r_a.size):
            lo, hi = int(o_a[c]), int(o_a[c + 1])
            if hi == lo:
                continue
            n_col += 1
            r = float(r_a[c])
            if sdp and _far(r, z_a[lo:hi], float(k_p)):
                n_far += 1
                continue
            s_min = float(np.min(z_a[lo:hi] - zp_a[lo:hi]))
            k_hm, k, ext = _counts(
                r, float(k_p), complex(k_m), s_min, float(lam_mult), int(p), len(gx)
            )
            keys.append((r, *ext))
            max_k, max_hm = max(max_k, k), max(max_hm, 128 * k_hm)
        before = (cache.misses, cache.hits, cache.dropped, cache.evictions)
        out = orig(k_p, k_m, rho, off, z, zp, lam_mult, p, detour, nt, gx, gw, **kw)
        n_key = Counter(keys)
        rec = dict(
            call=tot["calls"],
            columns=n_col,
            far=n_far,
            keys=len(n_key),
            shared=sum(v for v in n_key.values() if v > 1),
            misses=cache.misses - before[0],
            hits=cache.hits - before[1],
            fresh_peak=cache.fresh_peak,
            dropped=cache.dropped - before[2],
            evictions=cache.evictions - before[3],
            entries=cache.entries,
            bytes=cache.bytes,
            max_K=max_k,
            max_hm_bytes=max_hm,
        )
        print(json.dumps(rec), flush=True)
        tot["calls"] += 1
        for k in (
            "columns",
            "far",
            "keys",
            "shared",
            "misses",
            "hits",
            "dropped",
            "evictions",
        ):
            tot[k] += rec[k]
        peak["fresh_peak"] = max(peak["fresh_peak"], rec["fresh_peak"])
        peak["max_K"] = max(peak["max_K"], max_k)
        peak["max_hm_bytes"] = max(peak["max_hm_bytes"], max_hm)
        peak["max_shared"] = max(peak["max_shared"], rec["shared"])
        return out

    nia.near_interface_six_columns = probe
    warnings.simplefilter("ignore")
    serve(parse_nec5(text), basis="bspline")
    print(
        json.dumps(
            dict(
                summary=True,
                **tot,
                **peak,
                peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >> 10,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
