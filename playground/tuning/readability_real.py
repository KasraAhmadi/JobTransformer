#!/usr/bin/env python3
"""Segment shape on REAL test documents (the corpus version uses generated text).

Faithfulness came out flat across thresholds and orders on real pairs, so the
choice falls to this axis: does a span read as a whole unit, and is the longest
span still short enough to scan?
"""
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from segment import count_words, segment_spans  # noqa: E402
from sweep import MERGE_BELOW  # noqa: E402

GRID = (12, 16, 20, 25, 30, 40, 55, 75)
HUGE = 10_000
N = 300

data_dir = Path("/home/kasra_research/JobTransformer/training/data/processed")
table = pq.ParquetFile(data_dir / "test.parquet").read(
    columns=["resume_text", "jd_text", "strict_eval"])
strict = table.column("strict_eval").to_numpy(zero_copy_only=False).astype(bool)
rows = np.random.default_rng(7).choice(np.where(strict)[0], N, replace=False)
docs = {
    "resume": [table.column("resume_text")[int(i)].as_py() for i in rows],
    "jd": [table.column("jd_text")[int(i)].as_py() for i in rows],
}

print("=" * 96)
print(f"SEGMENT SHAPE on {N} real strict_eval test documents")
print("  whole% = span coincides exactly with a natural unit of the base delimiter")
print("  p90/p99 w = long-span risk;  <4w% = unreadable fragments")
print("=" * 96)

for side, texts in docs.items():
    lines = [t.count("\n") for t in texts]
    print(f"\n### {side}: median {np.median([count_words(t) for t in texts]):.0f} words, "
          f"{np.median(lines):.0f} line breaks per doc")
    for order in ("paragraph_first", "sentence_first"):
        natural = [set(segment_spans(t, min_words=HUGE, merge_below_words=0, order=order))
                   for t in texts]
        nat_w = [count_words(t[s:e]) for t, n in zip(texts, natural) for s, e in n]
        print(f"\n  --- {order}: {np.mean([len(n) for n in natural]):.0f} natural units/doc, "
              f"median {np.median(nat_w):.0f} words, p90 {np.percentile(nat_w, 90):.0f} ---")
        print(f"   {'min_words':>10s}{'spans':>7s}{'med w':>7s}{'p90 w':>7s}{'p99 w':>7s}"
              f"{'whole%':>8s}{'<4w%':>7s}")
        for mw in GRID:
            counts, words, whole, tiny, total = [], [], 0, 0, 0
            for text, nat in zip(texts, natural):
                spans = segment_spans(text, min_words=mw, merge_below_words=MERGE_BELOW,
                                      order=order)
                counts.append(len(spans))
                for s, e in spans:
                    w = count_words(text[s:e])
                    words.append(w)
                    whole += (s, e) in nat
                    tiny += w < 4
                    total += 1
            print(f"   {mw:>10d}{np.mean(counts):>7.0f}{np.median(words):>7.0f}"
                  f"{np.percentile(words,90):>7.0f}{np.percentile(words,99):>7.0f}"
                  f"{100*whole/total:>8.0f}{100*tiny/total:>7.0f}")
