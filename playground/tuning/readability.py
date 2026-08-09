#!/usr/bin/env python3
"""The axis the faithfulness metric is blind to: are the spans readable units?

Equal-budget faithfulness cannot penalise fragmentation. In the limit, selecting
individual tokens would be maximally faithful and completely unreadable, and the
metric would applaud. The stated goal is to highlight SENTENCES OR PARAGRAPHS, so
the second axis is whether a span is a whole natural unit or a forced fragment.

"Natural unit" = what the base delimiter alone produces (paragraph for
paragraph_first, sentence for sentence_first) with no length threshold at all.
A span is WHOLE if it coincides exactly with one of those; anything else was
manufactured by a fallback split or a hard wrap, and reads as a fragment.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from corpus import PAIRS  # noqa: E402
from segment import count_words, segment_spans  # noqa: E402
from sweep import MERGE_BELOW, MIN_WORDS_GRID  # noqa: E402

HUGE = 10_000

print("=" * 94)
print("SEGMENT SHAPE across the corpus (12 pairs)")
print("  whole%   = spans coinciding exactly with a natural unit of the base delimiter")
print("  p90 w    = 90th percentile span length, i.e. the 'wall of text' risk")
print("=" * 94)

for side in ("resume", "jd"):
    texts = [p[side] for p in PAIRS]
    for order in ("paragraph_first", "sentence_first"):
        natural = [set(segment_spans(t, min_words=HUGE, merge_below_words=0, order=order))
                   for t in texts]
        print(f"\n--- {side} / {order} "
              f"(natural units: {np.mean([len(n) for n in natural]):.0f} per doc, "
              f"median {np.median([count_words(t[s:e]) for t, n in zip(texts, natural) for s, e in n]):.0f} words) ---")
        print(f"   {'min_words':>10s}{'spans':>7s}{'med w':>7s}{'p90 w':>7s}"
              f"{'whole%':>8s}{'<4w%':>7s}")
        for mw in MIN_WORDS_GRID:
            spans_all, words_all, whole, tiny, total = [], [], 0, 0, 0
            for text, nat in zip(texts, natural):
                spans = segment_spans(text, min_words=mw, merge_below_words=MERGE_BELOW,
                                      order=order)
                spans_all.append(len(spans))
                for s, e in spans:
                    w = count_words(text[s:e])
                    words_all.append(w)
                    whole += (s, e) in nat
                    tiny += w < 4
                    total += 1
            print(f"   {mw:>10d}{np.mean(spans_all):>7.0f}{np.median(words_all):>7.0f}"
                  f"{np.percentile(words_all, 90):>7.0f}"
                  f"{100*whole/total:>8.0f}{100*tiny/total:>7.0f}")

print("\n" + "=" * 94)
print("Worked example: resume of the ML pair, paragraph_first")
print("=" * 94)
text = PAIRS[0]["resume"]
for mw in (8, 16, 30, 55):
    spans = segment_spans(text, min_words=mw, merge_below_words=MERGE_BELOW,
                          order="paragraph_first")
    print(f"\n--- min_words={mw}: {len(spans)} spans ---")
    for s, e in spans[:7]:
        print(f"   {count_words(text[s:e]):>3}w | {' '.join(text[s:e].split())[:82]}")
    if len(spans) > 7:
        print(f"   ... {len(spans)-7} more")
