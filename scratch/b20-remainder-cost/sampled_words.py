"""The sinusoidal sampled-decline sentences on invented LPDAs (B20 check
that the hash sort in pair_reuse::sample leaves the count unchanged)."""

import sys

sys.path.insert(0, "tests")
import test_reuse_cost_rule_2047 as t  # noqa: E402 -- the test module's decks

t.acc.sin_pair_reuse_set_cost_rule(True)
for n, segs, tau in ((45, 11, 0.95), (60, 9, 0.96), (40, 15, 0.94), (80, 7, 0.97)):
    t.pr.clear_shared_plans()
    _, s = t.sin_fill(t.lpda(n=n, segs=segs, tau=tau), True)
    print(n, segs, tau, s.pair_reuse_declined)
