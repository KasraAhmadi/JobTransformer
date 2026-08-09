#!/usr/bin/env python3
"""Read budget_results.json: the granularity-fair comparison."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
data = json.loads((HERE / "budget_results.json").read_text())
rows = data["results"]
GRID, STRATS = data["grid"], data["strategies"]
ORDERS = sorted({r["order"] for r in rows})
sel = lambda **kw: [r for r in rows if all(r[k] == v for k, v in kw.items())]


def pooled(rs):
    if not rs:
        return float("nan")
    return (sum(r["delta_top"] * r["n"] for r in rs)
            / max(sum(r["delta_ctl"] * r["n"] for r in rs), 1e-12))


def eff(rs, key):
    return sum(r[key] * r["n"] for r in rs) / max(sum(r["n"] for r in rs), 1)


bar = lambda v, lo, hi, w=20: "#" * max(0, min(w, round((v - lo) / (hi - lo) * w)))

print("=" * 90)
print(f"EQUAL-BUDGET FAITHFULNESS  ({data['budget']:.0%} of tokens removed, "
      f"{data['n_pairs']} pairs, 4 aspects)")
print("  ratio = |dscore| removing the TOP-RANKED {b:.0%} / removing a RANDOM {b:.0%}"
      .format(b=data["budget"]))
print("=" * 90)

print("\n1. RANKING STRATEGY (pooled over thresholds, orders, sides)")
print(f"   {'strategy':12s}{'ratio':>8s}{'d_top':>9s}{'d_rand':>9s}")
ranked = []
for s in STRATS:
    rs = sel(strategy=s)
    r = pooled(rs)
    ranked.append((r, s))
    print(f"   {s:12s}{r:>8.3f}{eff(rs,'delta_top'):>9.4f}{eff(rs,'delta_ctl'):>9.4f}"
          f"   {bar(r,1.0,2.0)}")
ranked.sort(reverse=True)
best_strategy = ranked[0][1]
print(f"   -> {best_strategy} ({ranked[0][0]:.3f}); "
      f"spread {ranked[0][0]-ranked[-1][0]:.3f} across all six")

print("\n2. STRATEGY PER SIDE (the two sides need not agree)")
print(f"   {'strategy':12s}" + "".join(f"{s:>22s}" for s in ("resume", "jd")))
for s in STRATS:
    vals = [pooled(sel(strategy=s, side=side)) for side in ("resume", "jd")]
    print(f"   {s:12s}" + "".join(f"{v:>12.3f}{bar(v,1.0,2.0,9):>10s}" for v in vals))

print("\n3. min_words x ORDER, per side, at the best strategy per side")
best = {}
for side in ("resume", "jd"):
    side_best = max(STRATS, key=lambda s: pooled(sel(strategy=s, side=side)))
    print(f"\n   --- {side}  (strategy={side_best}) ---")
    print(f"   {'min_words':>10s}" + "".join(f"{o[:9]:>12s}" for o in ORDERS)
          + f"{'spans':>8s}{'med words':>11s}")
    table = {}
    for mw in GRID:
        cells = {o: pooled(sel(strategy=side_best, side=side, min_words=mw, order=o))
                 for o in ORDERS}
        rs = sel(strategy=side_best, side=side, min_words=mw)
        table[mw] = cells
        print(f"   {mw:>10d}" + "".join(f"{cells[o]:>12.3f}" for o in ORDERS)
              + f"{eff(rs,'median_spans'):>8.0f}{eff(rs,'median_span_words'):>11.0f}"
              + f"   {bar(max(cells.values()),1.0,2.2,16)}")
    win_mw = max(table, key=lambda m: max(table[m].values()))
    win_order = max(table[win_mw], key=table[win_mw].get)
    best[side] = (win_mw, win_order, side_best, table[win_mw][win_order])
    print(f"   -> min_words={win_mw}  order={win_order}  "
          f"ratio={table[win_mw][win_order]:.3f}")

print("\n4. ORDER, marginalised over thresholds")
for side in ("resume", "jd"):
    for o in ORDERS:
        r = pooled(sel(side=side, order=o))
        print(f"   {side:8s}{o:18s}{r:>8.3f}   {bar(r,1.0,2.0)}")

print("\n" + "=" * 90)
print("RECOMMENDATION")
print("=" * 90)
for side in ("resume", "jd"):
    mw, o, s, r = best[side]
    rs = sel(side=side, min_words=mw, order=o, strategy=s)
    print(f"   {side:8s} min_words={mw:<4d} order={o:16s} strategy={s:10s} "
          f"ratio={r:.3f}  ~{eff(rs,'median_spans'):.0f} spans of ~"
          f"{eff(rs,'median_span_words'):.0f} words")
print("\n   plateau check (neighbouring thresholds at the chosen order/strategy):")
for side in ("resume", "jd"):
    mw, o, s, r = best[side]
    i = GRID.index(mw)
    for j in (i - 1, i + 1):
        if 0 <= j < len(GRID):
            v = pooled(sel(strategy=s, side=side, min_words=GRID[j], order=o))
            print(f"     {side:8s} {GRID[j]:>3d} -> {v:.3f}  ({v-r:+.3f})")
