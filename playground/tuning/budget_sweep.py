#!/usr/bin/env python3
"""Granularity-fair version of the faithfulness test: EQUAL DELETION BUDGET.

sweep.py deletes the single top-ranked span. That measurement is confounded
across granularities: at min_words=8 the top span is ~6 words, so the
length-matched control is also ~6 words, both deltas shrink, and the ratio
inflates for free. Fine granularity wins on arithmetic rather than on merit.

Here every configuration removes the SAME FRACTION OF TOKENS (default 15%),
taking spans greedily in rank order until the budget is met. A config with
6-word spans deletes ~6 of them; a config with 40-word spans deletes ~1. Both
remove 15% of the document, so the numerator and denominator are on the same
scale and granularities are directly comparable.

The control removes randomly chosen spans up to the same token budget, averaged
over several draws, so the comparison isolates WHICH text was chosen.

Run:  training/.venv/bin/python playground/tuning/budget_sweep.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from corpus import PAIRS  # noqa: E402
from inference import Phase5Explainer  # noqa: E402
from segment import ORDERS, count_words, segment_spans  # noqa: E402
from sweep import MERGE_BELOW, MIN_WORDS_GRID, STRATEGIES, score_batch, span_score  # noqa: E402

BUDGET = 0.15          # fraction of the side's tokens to remove
N_CONTROL_DRAWS = 3
MIN_SPANS = 5
SIDES = ("resume", "jd")


def pick_until_budget(order_idx, span_tokens, budget_tokens):
    """Take spans in the given order until the token budget is reached."""
    chosen, total = [], 0
    for i in order_idx:
        chosen.append(i)
        total += span_tokens[i]
        if total >= budget_tokens:
            break
    return tuple(sorted(chosen))


def apply_deletion(text, spans, chosen):
    """Remove the chosen char spans. Back to front, so offsets stay valid."""
    out = text
    for i in sorted(chosen, reverse=True):
        start, end = spans[i]
        out = out[:start] + out[end:]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "budget_results.json"))
    ap.add_argument("--budget", type=float, default=BUDGET)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    engine = Phase5Explainer()
    engine.load()
    aspects = engine.config["aspects"]
    n_aspects = len(aspects)
    rng = np.random.default_rng(20260809)
    t0 = time.time()
    configs = [(mw, order) for order in ORDERS for mw in MIN_WORDS_GRID]

    print(f"[1/3] enumerating deletions at budget={args.budget:.0%}", flush=True)
    baseline, needed, plan = {}, {}, []

    for pair in PAIRS:
        resume, jd = pair["resume"], pair["jd"]
        inputs, sequence_ids, token_names, offsets = engine._encode(resume, jd)
        scores, r_mask, j_mask, a_resume, a_jd = engine._forward_explain(**inputs)
        baseline[pair["id"]] = scores[0].float().clamp(1, 5).cpu()
        assert int(inputs["attention_mask"].sum()) < int(engine.config["max_len"])

        for side_idx, side in enumerate(SIDES):
            text = resume if side == "resume" else jd
            attn = (a_resume if side == "resume" else a_jd)[0].float().cpu()
            n_side = int((r_mask if side == "resume" else j_mask).sum())
            budget_tokens = max(1, int(round(args.budget * n_side)))

            for mw, order in configs:
                spans = segment_spans(text, min_words=mw, merge_below_words=MERGE_BELOW,
                                      order=order)
                buckets = engine._bucket_tokens(spans, offsets, sequence_ids, side_idx)
                live = [i for i, b in enumerate(buckets) if b]
                if len(live) < MIN_SPANS:
                    continue
                span_tokens = {i: len(buckets[i]) for i in live}

                def register(chosen):
                    # Key on the CHAR SPANS, not the span indices. Index tuple
                    # (0,1,2) means different text under different segmentation
                    # configs, so an index key makes configs read each other's
                    # cached scores.
                    key = (pair["id"], side, tuple(spans[i] for i in chosen))
                    if key not in needed:
                        cut = apply_deletion(text, spans, chosen)
                        needed[key] = (cut, jd) if side == "resume" else (resume, cut)
                    return key

                # Controls do not depend on the strategy: the budget is fixed, so
                # a random selection is the right null for every strategy at once.
                ctl_keys = []
                for _ in range(N_CONTROL_DRAWS):
                    shuffled = list(rng.permutation(live))
                    ctl_keys.append(register(pick_until_budget(shuffled, span_tokens,
                                                               budget_tokens)))

                for strategy in STRATEGIES:
                    for k in range(n_aspects):
                        vals = {i: span_score([float(attn[k, t]) for t in buckets[i]],
                                              strategy) for i in live}
                        if max(vals.values()) <= 0:
                            continue
                        ranked = sorted(live, key=lambda i: (-vals[i], i))
                        top_key = register(pick_until_budget(ranked, span_tokens,
                                                             budget_tokens))
                        plan.append((side, mw, order, strategy, k, top_key, ctl_keys,
                                     len(live),
                                     float(np.median([count_words(text[spans[i][0]:spans[i][1]])
                                                      for i in live]))))

    print(f"      {len(needed):,} unique deletions, {len(plan):,} comparisons "
          f"({time.time()-t0:.0f}s)", flush=True)

    print(f"[2/3] scoring (batch {args.batch_size})", flush=True)
    keys = list(needed)
    deltas = {}
    for i in range(0, len(keys), 512):
        block = keys[i:i + 512]
        got = score_batch(engine, [needed[k] for k in block], args.batch_size)
        for k, y in zip(block, got):
            deltas[k] = (y - baseline[k[0]]).abs()
        print(f"      {min(i+512, len(keys)):,}/{len(keys):,}  {time.time()-t0:.0f}s",
              flush=True)

    print("[3/3] aggregating", flush=True)
    cells = defaultdict(lambda: {"top": 0.0, "ctl": 0.0, "n": 0, "spans": [], "words": []})
    raw = []
    for side, mw, order, strategy, k, top_key, ctl_keys, n_live, med_words in plan:
        d_top = deltas[top_key][k].item()
        d_ctl = float(np.mean([deltas[ck][k].item() for ck in ctl_keys]))
        c = cells[(side, mw, order, strategy)]
        c["top"] += d_top
        c["ctl"] += d_ctl
        c["n"] += 1
        c["spans"].append(n_live)
        c["words"].append(med_words)
        # Per-comparison records, so bootstrap.py can resample over PAIRS and put
        # a confidence interval on every cell. Without this a single-cell spike
        # is indistinguishable from a real optimum.
        raw.append([top_key[0], side, mw, order, strategy, k,
                    round(d_top, 6), round(d_ctl, 6), n_live, med_words])

    out = []
    for (side, mw, order, strategy), c in cells.items():
        out.append({
            "side": side, "min_words": mw, "order": order, "strategy": strategy,
            "ratio": c["top"] / max(c["ctl"], 1e-12),
            "delta_top": c["top"] / c["n"], "delta_ctl": c["ctl"] / c["n"],
            "median_spans": float(np.median(c["spans"])),
            "median_span_words": float(np.median(c["words"])),
            "n": c["n"],
        })

    Path(args.out).write_text(json.dumps(
        {"aspects": aspects, "grid": MIN_WORDS_GRID, "strategies": list(STRATEGIES),
         "budget": args.budget, "n_pairs": len(PAIRS), "results": out,
         "raw_columns": ["pair", "side", "min_words", "order", "strategy", "aspect",
                         "d_top", "d_ctl", "n_spans", "median_span_words"],
         "raw": raw}, indent=2))
    print(f"\nwrote {args.out}  ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
