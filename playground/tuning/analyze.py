#!/usr/bin/env python3
"""Read sweep_results.json and pick the defaults."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
data = json.loads((HERE / "sweep_results.json").read_text())
rows = data["results"]
GRID = data["grid"]
STRATS = data["strategies"]
ORDERS = sorted({r["order"] for r in rows})


def sel(**kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def pooled(rs):
    """Ratios are ratios of sums, so re-pool through delta_top / delta_ctl."""
    if not rs:
        return float("nan")
    top = sum(r["delta_top"] * r["n"] for r in rs)
    ctl = sum(r["delta_ctl"] * r["n"] for r in rs)
    return top / max(ctl, 1e-12)


bar = lambda v, lo, hi, w=22: "#" * max(0, min(w, round((v - lo) / (hi - lo) * w)))

print("=" * 88)
print("1. RANKING STRATEGY  (pooled over every threshold, order and side)")
print("   ratio = |dscore| deleting the top span / deleting a LENGTH-MATCHED span")
print("=" * 88)
print(f"   {'strategy':12s}{'ratio':>8s}{'d_top':>9s}{'d_ctl':>9s}   {'':22s}  per-aspect ratio")
scored = []
for s in STRATS:
    rs = sel(strategy=s)
    r = pooled(rs)
    pa = np.average([x["ratio_per_aspect"] for x in rs], axis=0,
                    weights=[x["n"] for x in rs])
    dt = sum(x["delta_top"] * x["n"] for x in rs) / sum(x["n"] for x in rs)
    dc = sum(x["delta_ctl"] * x["n"] for x in rs) / sum(x["n"] for x in rs)
    scored.append((r, s))
    print(f"   {s:12s}{r:>8.3f}{dt:>9.4f}{dc:>9.4f}   {bar(r,1.0,2.2):22s}  "
          + " ".join(f"{v:.2f}" for v in pa))
scored.sort(reverse=True)
best_strategy = scored[0][1]
print(f"\n   -> best: {best_strategy}  ({scored[0][0]:.3f}), "
      f"next {scored[1][1]} ({scored[1][0]:.3f})")

print("\n" + "=" * 88)
print("2. SPLIT ORDER  (at the best strategy)")
print("=" * 88)
for side in ("resume", "jd"):
    for o in ORDERS:
        r = pooled(sel(strategy=best_strategy, order=o, side=side))
        print(f"   {side:8s}{o:18s}{r:>8.3f}   {bar(r,1.0,2.2)}")

print("\n" + "=" * 88)
print(f"3. min_words PER SIDE  (strategy={best_strategy})")
print("=" * 88)
best = {}
for side in ("resume", "jd"):
    print(f"\n   --- {side} ---")
    print(f"   {'min_words':>10s}" + "".join(f"{o[:9]:>11s}" for o in ORDERS)
          + f"{'best':>8s}{'top span':>10s}{'spans':>7s}")
    table = {}
    for mw in GRID:
        cells = {}
        for o in ORDERS:
            rs = sel(strategy=best_strategy, order=o, side=side, min_words=mw)
            cells[o] = pooled(rs)
        rs_all = sel(strategy=best_strategy, side=side, min_words=mw)
        words = np.median([r["median_top_words"] for r in rs_all])
        spans = np.median([r["median_spans"] for r in rs_all])
        top = max(cells.values())
        table[mw] = (cells, top, words, spans)
        print(f"   {mw:>10d}" + "".join(f"{cells[o]:>11.3f}" for o in ORDERS)
              + f"{top:>8.3f}{words:>10.0f}{spans:>7.0f}   {bar(top,1.0,2.4,18)}")
    win_mw = max(table, key=lambda m: table[m][1])
    win_order = max(table[win_mw][0], key=table[win_mw][0].get)
    best[side] = (win_mw, win_order, table[win_mw][1])
    print(f"   -> {side}: min_words={win_mw} order={win_order} ratio={table[win_mw][1]:.3f}")

print("\n" + "=" * 88)
print("4. STRATEGY x min_words INTERACTION  (does the winner depend on granularity?)")
print("=" * 88)
for side in ("resume", "jd"):
    mw_best, order_best, _ = best[side]
    print(f"\n   --- {side}, order={order_best} ---")
    print(f"   {'strategy':12s}" + "".join(f"{m:>7d}" for m in GRID))
    for s in STRATS:
        vals = [pooled(sel(strategy=s, side=side, min_words=m, order=order_best))
                for m in GRID]
        mark = " <-" if s == best_strategy else ""
        print(f"   {s:12s}" + "".join(f"{v:>7.2f}" for v in vals) + mark)

print("\n" + "=" * 88)
print("5. RECOMMENDED DEFAULTS")
print("=" * 88)
for side in ("resume", "jd"):
    mw, o, r = best[side]
    print(f"   {side:8s} min_words={mw:<4d} order={o:16s} ratio={r:.3f}")
print(f"   strategy = {best_strategy}")

# Sensitivity: how flat is the optimum? A sharp peak on 12 pairs is noise.
print("\n   sensitivity (how much ratio is lost by moving one grid step):")
for side in ("resume", "jd"):
    mw, o, r = best[side]
    i = GRID.index(mw)
    for j in (i - 1, i + 1):
        if 0 <= j < len(GRID):
            v = pooled(sel(strategy=best_strategy, side=side, min_words=GRID[j], order=o))
            print(f"     {side:8s} {GRID[j]:>3d} -> {v:.3f}  ({v-r:+.3f})")
