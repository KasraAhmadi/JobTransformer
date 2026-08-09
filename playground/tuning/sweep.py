#!/usr/bin/env python3
"""Judge the segmentation threshold, the split order, and the ranking strategy.

THE CRITERION.  A span highlight is good if deleting it moves the score more
than deleting a span the model considered less important.  That is measurable:

    ratio = mean |y(doc without top span) - y(doc)|
            ----------------------------------------
            mean |y(doc without control span) - y(doc)|

THE CONTROL IS LENGTH-MATCHED, and that is the whole trick.  Deleting more text
moves the score more regardless of where attention went, so an uncontrolled test
hands the win to whichever strategy prefers long spans -- i.e. to `mass`, by
construction, telling us nothing.  Each top span is therefore compared against
the spans closest to it in TOKEN COUNT, so length cancels and only the choice of
span is under test.

Deletion, not [MASK].  The Phase 4 faith2.py experiment established that [MASK]
is itself out of distribution: it perturbs every contextualised hidden state, so
masking random tokens already moves the prediction a lot and the denominator
inflates.  Removing the span leaves a document that is merely shorter.

EFFICIENCY.  A deletion's score depends only on which span was removed -- not on
the aspect, not on the strategy, and not on the config that proposed it.  So all
required deletions across the whole grid are enumerated first, deduplicated by
(pair, side, char span), scored in batches once, and then reused everywhere.

Run:  training/.venv/bin/python playground/tuning/sweep.py
"""
from __future__ import annotations

import argparse
import json
import math
import os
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

MIN_WORDS_GRID = (8, 12, 16, 20, 25, 30, 40, 55, 75)
MERGE_BELOW = 3
STRATEGIES = ("mass", "density", "sqrt", "log", "max_token", "top3_mean")
N_CONTROLS = 3
MIN_SPANS = 5          # below this a "top vs control" comparison is meaningless
SIDES = ("resume", "jd")


def span_score(weights: list[float], strategy: str) -> float:
    """Rank value for one span, from the attention weights of its tokens."""
    n = len(weights)
    if n == 0:
        return 0.0
    total = float(sum(weights))
    if strategy == "mass":
        return total
    if strategy == "density":
        return total / n
    if strategy == "sqrt":                       # BM25-style partial normalisation
        return total / math.sqrt(n)
    if strategy == "log":
        return total / math.log(1.0 + n)
    if strategy == "max_token":                  # one decisive token carries the span
        return max(weights)
    if strategy == "top3_mean":                  # robust version of max_token
        return float(sum(sorted(weights, reverse=True)[:3])) / min(3, n)
    raise ValueError(strategy)


@torch.no_grad()
def score_batch(engine, pairs, batch_size=8):
    """Scores only, batched. pairs = [(resume, jd), ...] -> (N, 4) float tensor."""
    out = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i + batch_size]
        enc = engine.tokenizer(
            [r for r, _ in chunk], [j for _, j in chunk],
            truncation="longest_first", max_length=int(engine.config["max_len"]),
            padding=True, return_tensors="pt",
        )
        ids = enc["input_ids"].to(engine.device)
        am = enc["attention_mask"].to(engine.device)
        out.append(engine.model(ids, am).float().clamp(1, 5).cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "sweep_results.json"))
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    engine = Phase5Explainer()
    engine.load()
    aspects = engine.config["aspects"]
    n_aspects = len(aspects)
    t0 = time.time()

    configs = [(mw, order) for order in ORDERS for mw in MIN_WORDS_GRID]

    # ---------------------------------------------------------------- pass 1
    # Baselines, attention maps, and the per-span token weights for every config.
    print(f"[1/3] baselines + attention for {len(PAIRS)} pairs", flush=True)
    baseline = {}
    per_span_weights = {}       # (pair, side, mw, order) -> list[(span, [w...])]
    needed = {}                 # (pair, side, start, end) -> modified (resume, jd)

    for pair in PAIRS:
        resume, jd = pair["resume"], pair["jd"]
        inputs, sequence_ids, token_names, offsets = engine._encode(resume, jd)
        scores, r_mask, j_mask, a_resume, a_jd = engine._forward_explain(**inputs)
        baseline[pair["id"]] = scores[0].float().clamp(1, 5).cpu()

        # Truncation would leave unrankable tail spans and confound the study.
        n_tok = int(inputs["attention_mask"].sum())
        assert n_tok < int(engine.config["max_len"]), \
            f"{pair['id']} hit the {engine.config['max_len']}-token limit ({n_tok})"

        for side_idx, side in enumerate(SIDES):
            text = resume if side == "resume" else jd
            attn = (a_resume if side == "resume" else a_jd)[0].float().cpu()
            for mw, order in configs:
                spans = segment_spans(text, min_words=mw, merge_below_words=MERGE_BELOW,
                                      order=order)
                buckets = engine._bucket_tokens(spans, offsets, sequence_ids, side_idx)
                rows = []
                for (start, end), idxs in zip(spans, buckets):
                    if not idxs:
                        continue
                    weights = [[float(attn[k, i]) for i in idxs] for k in range(n_aspects)]
                    rows.append(((start, end), len(idxs), weights))
                    key = (pair["id"], side, start, end)
                    if key not in needed:
                        cut = text[:start] + text[end:]
                        needed[key] = ((cut, jd) if side == "resume" else (resume, cut))
                per_span_weights[(pair["id"], side, mw, order)] = rows

    print(f"      {len(needed):,} unique span deletions to score "
          f"({time.time()-t0:.0f}s)", flush=True)

    # ---------------------------------------------------------------- pass 2
    print(f"[2/3] scoring deletions (batch {args.batch_size})", flush=True)
    keys = list(needed)
    deltas = {}
    for i in range(0, len(keys), 200):
        block = keys[i:i + 200]
        got = score_batch(engine, [needed[k] for k in block], args.batch_size)
        for k, y in zip(block, got):
            deltas[k] = (y - baseline[k[0]]).abs()
        print(f"      {min(i+200, len(keys)):,}/{len(keys):,}  "
              f"{time.time()-t0:.0f}s", flush=True)

    # ---------------------------------------------------------------- pass 3
    print("[3/3] aggregating", flush=True)
    # Pooled ratio: sum of top-span deltas over sum of length-matched control
    # deltas. Pooling beats averaging per-pair ratios, which blow up whenever a
    # control delta lands near zero.
    results = defaultdict(lambda: {
        "top": np.zeros(n_aspects), "ctl": np.zeros(n_aspects),
        "n": 0, "top_words": [], "top_tokens": [], "n_spans": [],
    })

    for pair in PAIRS:
        for side in SIDES:
            text = pair["resume"] if side == "resume" else pair["jd"]
            for mw, order in configs:
                rows = per_span_weights[(pair["id"], side, mw, order)]
                if len(rows) < MIN_SPANS:
                    continue
                for strategy in STRATEGIES:
                    for k in range(n_aspects):
                        vals = [span_score(w[k], strategy) for _, _, w in rows]
                        best = int(np.argmax(vals))
                        if vals[best] <= 0:
                            continue
                        n_best = rows[best][1]
                        # length-matched controls: nearest token counts, best excluded
                        order_by_len = sorted(
                            (i for i in range(len(rows)) if i != best),
                            key=lambda i: (abs(rows[i][1] - n_best), i),
                        )[:N_CONTROLS]
                        if not order_by_len:
                            continue
                        span_best = rows[best][0]
                        d_top = deltas[(pair["id"], side, *span_best)][k].item()
                        d_ctl = float(np.mean([
                            deltas[(pair["id"], side, *rows[i][0])][k].item()
                            for i in order_by_len
                        ]))
                        cell = results[(side, mw, order, strategy)]
                        cell["top"][k] += d_top
                        cell["ctl"][k] += d_ctl
                        if k == 0:
                            cell["n"] += 1
                            s, e = span_best
                            cell["top_words"].append(count_words(text[s:e]))
                            cell["top_tokens"].append(n_best)
                            cell["n_spans"].append(len(rows))

    out = []
    for (side, mw, order, strategy), cell in results.items():
        if cell["n"] == 0:
            continue
        per_aspect = cell["top"] / np.maximum(cell["ctl"], 1e-9)
        out.append({
            "side": side, "min_words": mw, "order": order, "strategy": strategy,
            "ratio": float(cell["top"].sum() / max(cell["ctl"].sum(), 1e-9)),
            "ratio_per_aspect": per_aspect.tolist(),
            "delta_top": float(cell["top"].sum() / (cell["n"] * n_aspects)),
            "delta_ctl": float(cell["ctl"].sum() / (cell["n"] * n_aspects)),
            "median_top_words": float(np.median(cell["top_words"])),
            "median_spans": float(np.median(cell["n_spans"])),
            "n": cell["n"],
        })

    payload = {"aspects": aspects, "grid": MIN_WORDS_GRID, "strategies": list(STRATEGIES),
               "n_pairs": len(PAIRS), "merge_below_words": MERGE_BELOW,
               "n_controls": N_CONTROLS, "results": out}
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {args.out}  ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
