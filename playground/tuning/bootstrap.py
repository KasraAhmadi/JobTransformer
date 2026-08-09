#!/usr/bin/env python3
"""Confidence intervals on the sweep, by resampling PAIRS with replacement.

Twelve pairs is a small sample. A cell that looks like a peak on the point
estimate can easily be one pair behaving oddly, and setting a shipped default on
that would be overfitting the corpus. Resampling the pairs -- not the individual
comparisons, which are correlated within a pair -- gives an honest interval.

Also reports a paired comparison for the decisions that matter: since every
strategy is evaluated on the SAME pairs with the SAME random control, the
difference between two strategies can be bootstrapped directly, which is far
more sensitive than comparing two overlapping intervals.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
data = json.loads((HERE / "budget_results.json").read_text())
COLS = data["raw_columns"]
GRID, STRATS = data["grid"], data["strategies"]
ORDERS = sorted({r[COLS.index("order")] for r in data["raw"]})
B = 4000
rng = np.random.default_rng(11)

idx = {c: i for i, c in enumerate(COLS)}
by_pair = defaultdict(list)
for r in data["raw"]:
    by_pair[r[idx["pair"]]].append(r)
pairs = sorted(by_pair)
P = len(pairs)
draws = rng.integers(0, P, size=(B, P))


def ratio_ci(match, label_width=0):
    """Pooled ratio + 95% CI for rows satisfying `match`."""
    tops = np.zeros(P)
    ctls = np.zeros(P)
    for pi, p in enumerate(pairs):
        for r in by_pair[p]:
            if match(r):
                tops[pi] += r[idx["d_top"]]
                ctls[pi] += r[idx["d_ctl"]]
    if ctls.sum() <= 0:
        return float("nan"), float("nan"), float("nan"), tops, ctls
    point = tops.sum() / ctls.sum()
    bt = tops[draws].sum(1) / np.maximum(ctls[draws].sum(1), 1e-12)
    return point, np.percentile(bt, 2.5), np.percentile(bt, 97.5), tops, ctls


print("=" * 92)
print(f"BOOTSTRAP over {P} pairs, {B:,} resamples, 95% CI")
print("=" * 92)

print("\n1. STRATEGY, per side")
strat_vec = {}
for side in ("resume", "jd"):
    print(f"\n   --- {side} ---")
    print(f"   {'strategy':12s}{'ratio':>8s}{'95% CI':>18s}")
    for s in STRATS:
        pt, lo, hi, t, c = ratio_ci(
            lambda r, s=s, side=side: r[idx["strategy"]] == s and r[idx["side"]] == side)
        strat_vec[(side, s)] = (t, c)
        print(f"   {s:12s}{pt:>8.3f}   [{lo:>5.3f}, {hi:>5.3f}]")

print("\n2. PAIRED strategy differences vs `density` (same pairs, same controls)")
print("   positive = density is better; CI excluding 0 = a real difference")
for side in ("resume", "jd"):
    print(f"\n   --- {side} ---")
    t_d, c_d = strat_vec[(side, "density")]
    for s in STRATS:
        if s == "density":
            continue
        t_s, c_s = strat_vec[(side, s)]
        d = (t_d[draws].sum(1) / np.maximum(c_d[draws].sum(1), 1e-12)
             - t_s[draws].sum(1) / np.maximum(c_s[draws].sum(1), 1e-12))
        pt = t_d.sum() / c_d.sum() - t_s.sum() / c_s.sum()
        lo, hi = np.percentile(d, [2.5, 97.5])
        sig = "*" if lo > 0 or hi < 0 else " "
        print(f"   density - {s:12s}{pt:>+8.3f}   [{lo:>+6.3f}, {hi:>+6.3f}] {sig}")

print("\n3. min_words x order, per side, strategy=density")
for side in ("resume", "jd"):
    print(f"\n   --- {side} ---")
    print(f"   {'min_words':>10s}" + "".join(f"{o[:14]:>26s}" for o in ORDERS)
          + f"{'med words':>11s}")
    for mw in GRID:
        line = f"   {mw:>10d}"
        words = None
        for o in ORDERS:
            pt, lo, hi, _, _ = ratio_ci(
                lambda r, mw=mw, o=o, side=side: (
                    r[idx["strategy"]] == "density" and r[idx["side"]] == side
                    and r[idx["min_words"]] == mw and r[idx["order"]] == o))
            rows = [r for r in data["raw"]
                    if r[idx["side"]] == side and r[idx["min_words"]] == mw
                    and r[idx["order"]] == o]
            if rows:
                words = np.median([r[idx["median_span_words"]] for r in rows])
            line += f"{pt:>10.3f} [{lo:>5.2f},{hi:>5.2f}]"
        print(line + f"{words:>11.0f}")

print("\n4. ORDER, paired difference (paragraph_first - sentence_first), density")
for side in ("resume", "jd"):
    vecs = {}
    for o in ORDERS:
        _, _, _, t, c = ratio_ci(
            lambda r, o=o, side=side: (r[idx["strategy"]] == "density"
                                       and r[idx["side"]] == side
                                       and r[idx["order"]] == o))
        vecs[o] = (t, c)
    tp, cp = vecs["paragraph_first"]
    ts, cs = vecs["sentence_first"]
    d = (tp[draws].sum(1) / np.maximum(cp[draws].sum(1), 1e-12)
         - ts[draws].sum(1) / np.maximum(cs[draws].sum(1), 1e-12))
    pt = tp.sum() / cp.sum() - ts.sum() / cs.sum()
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"   {side:8s}{pt:>+8.3f}   [{lo:>+6.3f}, {hi:>+6.3f}] "
          f"{'*' if lo > 0 or hi < 0 else ''}")
