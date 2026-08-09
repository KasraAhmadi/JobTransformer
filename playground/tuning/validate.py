#!/usr/bin/env python3
"""Confirm the chosen defaults on REAL held-out test pairs.

The sweep corpus was written for this study, so it could be biased toward the
answer without anyone intending it. This replays the same equal-budget test on
strict_eval rows from the actual test split and checks that the two decisions
that matter -- density over the alternatives, paragraph_first over
sentence_first -- survive on data nobody wrote for the occasion.

Pairs are filtered to those that fit inside max_len. Truncation would make the
tail of a document unrankable and would also change what the encoder sees when
an earlier span is deleted, which is a different experiment.

Run:  training/.venv/bin/python playground/tuning/validate.py
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from budget_sweep import BUDGET, N_CONTROL_DRAWS, apply_deletion, pick_until_budget  # noqa: E402
from inference import Phase5Explainer  # noqa: E402
from segment import count_words, segment_spans  # noqa: E402
from sweep import MERGE_BELOW, STRATEGIES, score_batch, span_score  # noqa: E402

# Sides are independent here -- deleting a resume span cannot interact with the
# JD segmentation -- so one grid value is applied to both sides and each side's
# column is read separately. That halves the compute versus a full cross product.
GRID = (12, 16, 20, 25, 30, 40, 55, 75)
CONFIGS = [(f"{mw:>2d} {order.split('_')[0]:9s}", mw, mw, order)
           for order in ("paragraph_first", "sentence_first") for mw in GRID]
SIDES = ("resume", "jd")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-pairs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    engine = Phase5Explainer()
    engine.load()
    aspects = engine.config["aspects"]
    n_aspects = len(aspects)
    max_len = int(engine.config["max_len"])
    rng = np.random.default_rng(4242)
    t0 = time.time()

    table = pq.ParquetFile(Path(engine.config["data_dir"]) / "test.parquet").read(
        columns=["resume_text", "jd_text", "strict_eval"])
    strict = table.column("strict_eval").to_numpy(zero_copy_only=False).astype(bool)
    pool = np.where(strict)[0]
    rng.shuffle(pool)

    pairs, seen = [], 0
    for i in pool:
        seen += 1
        resume = table.column("resume_text")[int(i)].as_py()
        jd = table.column("jd_text")[int(i)].as_py()
        n = len(engine.tokenizer(resume, jd, truncation="longest_first",
                                 max_length=max_len)["input_ids"])
        if n < max_len:                       # untruncated only
            pairs.append((f"row{i}", resume, jd))
        if len(pairs) >= args.n_pairs:
            break
    print(f"[data] {len(pairs)} untruncated strict_eval pairs "
          f"(scanned {seen}; {100*len(pairs)/seen:.0f}% fit in {max_len} tokens)",
          flush=True)

    baseline, needed, plan = {}, {}, []
    for pid, resume, jd in pairs:
        inputs, sequence_ids, token_names, offsets = engine._encode(resume, jd)
        scores, r_mask, j_mask, a_resume, a_jd = engine._forward_explain(**inputs)
        baseline[pid] = scores[0].float().clamp(1, 5).cpu()

        for side_idx, side in enumerate(SIDES):
            text = resume if side == "resume" else jd
            attn = (a_resume if side == "resume" else a_jd)[0].float().cpu()
            n_side = int((r_mask if side == "resume" else j_mask).sum())
            budget = max(1, int(round(BUDGET * n_side)))

            for label, r_mw, j_mw, order in CONFIGS:
                mw = r_mw if side == "resume" else j_mw
                spans = segment_spans(text, min_words=mw, merge_below_words=MERGE_BELOW,
                                      order=order)
                buckets = engine._bucket_tokens(spans, offsets, sequence_ids, side_idx)
                live = [i for i, b in enumerate(buckets) if b]
                if len(live) < 5:
                    continue
                tok = {i: len(buckets[i]) for i in live}

                def register(chosen):
                    # Key on CHAR SPANS: an index tuple means different text
                    # under different configs and would collide in the cache.
                    key = (pid, side, tuple(spans[i] for i in chosen))
                    if key not in needed:
                        cut = apply_deletion(text, spans, chosen)
                        needed[key] = (cut, jd) if side == "resume" else (resume, cut)
                    return key

                ctl = [register(pick_until_budget(list(rng.permutation(live)), tok, budget))
                       for _ in range(N_CONTROL_DRAWS)]
                for strategy in STRATEGIES:
                    for k in range(n_aspects):
                        vals = {i: span_score([float(attn[k, t]) for t in buckets[i]],
                                              strategy) for i in live}
                        if max(vals.values()) <= 0:
                            continue
                        ranked = sorted(live, key=lambda i: (-vals[i], i))
                        plan.append((label, side, strategy, k,
                                     register(pick_until_budget(ranked, tok, budget)), ctl,
                                     len(live),
                                     np.median([count_words(text[spans[i][0]:spans[i][1]])
                                                for i in live])))

    print(f"[plan] {len(needed):,} deletions, {len(plan):,} comparisons "
          f"({time.time()-t0:.0f}s)", flush=True)

    keys = list(needed)
    deltas = {}
    for i in range(0, len(keys), 512):
        block = keys[i:i + 512]
        for k, y in zip(block, score_batch(engine, [needed[k] for k in block],
                                           args.batch_size)):
            deltas[k] = (y - baseline[k[0]]).abs()
        print(f"       {min(i+512, len(keys)):,}/{len(keys):,}  {time.time()-t0:.0f}s",
              flush=True)

    acc = defaultdict(lambda: {"top": 0.0, "ctl": 0.0, "n": 0, "spans": [], "words": []})
    raw = []
    for label, side, strategy, k, top_key, ctl_keys, n_live, med_w in plan:
        d_top = deltas[top_key][k].item()
        d_ctl = float(np.mean([deltas[ck][k].item() for ck in ctl_keys]))
        for key in ((label, side, strategy), (label, "both", strategy)):
            c = acc[key]
            c["top"] += d_top
            c["ctl"] += d_ctl
            c["n"] += 1
            c["spans"].append(n_live)
            c["words"].append(med_w)
        raw.append([top_key[0], label, side, strategy, k, round(d_top, 6),
                    round(d_ctl, 6), n_live, float(med_w)])

    r = lambda label, side, s: (acc[(label, side, s)]["top"]
                                / max(acc[(label, side, s)]["ctl"], 1e-12))

    print("\n" + "=" * 100)
    print(f"REAL TEST PAIRS ({len(pairs)}) -- equal-budget ratio "
          f"({BUDGET:.0%} of tokens removed)")
    print("=" * 100)
    for side in ("resume", "jd"):
        print(f"\n--- {side} ---")
        print(f"{'config':16s}" + "".join(f"{s[:9]:>11s}" for s in STRATEGIES)
              + f"{'spans':>7s}{'med w':>7s}")
        for label, _, _, _ in CONFIGS:
            cell = acc[(label, side, "density")]
            if cell["n"] == 0:
                continue
            best = max(STRATEGIES, key=lambda s: r(label, side, s))
            print(f"{label:16s}"
                  + "".join(f"{r(label, side, s):>11.3f}" for s in STRATEGIES)
                  + f"{np.mean(cell['spans']):>7.0f}{np.mean(cell['words']):>7.0f}"
                  + ("   density" if best == "density" else f"   {best}"))

    import json
    Path(HERE / "validate_raw.json").write_text(json.dumps({
        "n_pairs": len(pairs), "budget": BUDGET, "strategies": list(STRATEGIES),
        "grid": list(GRID),
        "columns": ["pair", "config", "side", "strategy", "aspect", "d_top", "d_ctl",
                    "n_spans", "median_span_words"],
        "raw": raw}, indent=2))
    print(f"\nwrote validate_raw.json  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
