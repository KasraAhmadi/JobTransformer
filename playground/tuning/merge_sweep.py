#!/usr/bin/env python3
"""Tune merge_below_words -- the one knob the main sweep held fixed.

Observed failure mode at the shipped default: on the ML fixture, the JD span
"About the role" (3 words, 4 tokens) ranked SECOND by attention-per-token. A
3-word heading survives the merge (the rule fires strictly below the threshold)
and then wins on density with almost no evidence behind it. Density's weakness is
exactly short spans, so the merge threshold matters more for it than for mass.

Sweeps merge_below_words at the chosen configuration on real test pairs, and
additionally reports how often the top-ranked span is a very short one -- the
quantity the failure mode is actually about, which a pooled ratio can hide.

Run:  training/.venv/bin/python playground/tuning/merge_sweep.py
"""
from __future__ import annotations

import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from budget_sweep import BUDGET, N_CONTROL_DRAWS, apply_deletion, pick_until_budget  # noqa: E402
from inference import Phase5Explainer  # noqa: E402
from segment import count_words, segment_spans  # noqa: E402
from sweep import score_batch, span_score  # noqa: E402

MERGE_GRID = (0, 2, 3, 5, 8, 12)
MIN_WORDS = {"resume": 30, "jd": 40}
ORDER = "paragraph_first"
STRATS = ("density", "mass")
N_PAIRS = 80
SHORT = 6          # "very short span" threshold for the diagnostic

engine = Phase5Explainer()
engine.load()
n_aspects = len(engine.config["aspects"])
max_len = int(engine.config["max_len"])
rng = np.random.default_rng(99)
t0 = time.time()

table = pq.ParquetFile(Path(engine.config["data_dir"]) / "test.parquet").read(
    columns=["resume_text", "jd_text", "strict_eval"])
strict = table.column("strict_eval").to_numpy(zero_copy_only=False).astype(bool)
pool = np.where(strict)[0]
rng.shuffle(pool)

pairs = []
for i in pool:
    resume = table.column("resume_text")[int(i)].as_py()
    jd = table.column("jd_text")[int(i)].as_py()
    if len(engine.tokenizer(resume, jd, truncation="longest_first",
                            max_length=max_len)["input_ids"]) < max_len:
        pairs.append((f"row{i}", resume, jd))
    if len(pairs) >= N_PAIRS:
        break
print(f"[data] {len(pairs)} untruncated pairs", flush=True)

baseline, needed, plan = {}, {}, []
for pid, resume, jd in pairs:
    inputs, sequence_ids, token_names, offsets = engine._encode(resume, jd)
    scores, r_mask, j_mask, a_resume, a_jd = engine._forward_explain(**inputs)
    baseline[pid] = scores[0].float().clamp(1, 5).cpu()
    for side_idx, side in enumerate(("resume", "jd")):
        text = resume if side == "resume" else jd
        attn = (a_resume if side == "resume" else a_jd)[0].float().cpu()
        budget = max(1, int(round(BUDGET * int((r_mask if side == "resume" else j_mask).sum()))))
        for mb in MERGE_GRID:
            spans = segment_spans(text, min_words=MIN_WORDS[side], merge_below_words=mb,
                                  order=ORDER)
            buckets = engine._bucket_tokens(spans, offsets, sequence_ids, side_idx)
            live = [i for i, b in enumerate(buckets) if b]
            if len(live) < 5:
                continue
            tok = {i: len(buckets[i]) for i in live}

            def register(chosen):
                # Key on CHAR SPANS: an index tuple means different text under
                # different configs and would collide in the cache.
                key = (pid, side, tuple(spans[i] for i in chosen))
                if key not in needed:
                    cut = apply_deletion(text, spans, chosen)
                    needed[key] = (cut, jd) if side == "resume" else (resume, cut)
                return key

            ctl = [register(pick_until_budget(list(rng.permutation(live)), tok, budget))
                   for _ in range(N_CONTROL_DRAWS)]
            for strategy in STRATS:
                for k in range(n_aspects):
                    vals = {i: span_score([float(attn[k, t]) for t in buckets[i]], strategy)
                            for i in live}
                    if max(vals.values()) <= 0:
                        continue
                    ranked = sorted(live, key=lambda i: (-vals[i], i))
                    best = ranked[0]
                    s, e = spans[best]
                    plan.append((side, mb, strategy, k,
                                 register(pick_until_budget(ranked, tok, budget)), ctl,
                                 count_words(text[s:e]), len(live)))

print(f"[plan] {len(needed):,} deletions, {len(plan):,} comparisons ({time.time()-t0:.0f}s)",
      flush=True)
keys = list(needed)
deltas = {}
for i in range(0, len(keys), 512):
    block = keys[i:i + 512]
    for k, y in zip(block, score_batch(engine, [needed[k] for k in block], 16)):
        deltas[k] = (y - baseline[k[0]]).abs()
    print(f"       {min(i+512,len(keys)):,}/{len(keys):,}  {time.time()-t0:.0f}s", flush=True)

acc = defaultdict(lambda: {"top": 0.0, "ctl": 0.0, "n": 0, "short": 0, "words": [],
                           "spans": []})
for side, mb, strategy, k, top_key, ctl_keys, top_words, n_live in plan:
    c = acc[(side, mb, strategy)]
    c["top"] += deltas[top_key][k].item()
    c["ctl"] += float(np.mean([deltas[ck][k].item() for ck in ctl_keys]))
    c["n"] += 1
    c["short"] += top_words < SHORT
    c["words"].append(top_words)
    c["spans"].append(n_live)

print("\n" + "=" * 88)
print(f"merge_below_words on {len(pairs)} real pairs "
      f"(order={ORDER}, resume/jd min_words={MIN_WORDS['resume']}/{MIN_WORDS['jd']})")
print(f"  top<{SHORT}w% = how often the #1-ranked span is a very short one")
print("=" * 88)
for side in ("resume", "jd"):
    print(f"\n--- {side} ---")
    print(f"   {'merge':>6s}" + "".join(f"{s:>10s}" for s in STRATS)
          + f"{'spans':>8s}{'med top w':>11s}{'top<%dw%%' % SHORT:>9s}")
    for mb in MERGE_GRID:
        cells = [acc[(side, mb, s)] for s in STRATS]
        if not cells[0]["n"]:
            continue
        d = acc[(side, mb, "density")]
        print(f"   {mb:>6d}"
              + "".join(f"{c['top']/max(c['ctl'],1e-12):>10.3f}" for c in cells)
              + f"{np.mean(d['spans']):>8.0f}{np.median(d['words']):>11.0f}"
              + f"{100*d['short']/d['n']:>8.0f}%")
print(f"\n({time.time()-t0:.0f}s)")
