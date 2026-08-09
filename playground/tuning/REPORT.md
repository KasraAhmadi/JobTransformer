# Choosing the segmentation and the ranking strategy

Everything here is measured. Scripts, in order:

```bash
python3 test_segment.py                                   # 97 policy assertions
training/.venv/bin/python playground/tuning/sweep.py            # top-1 span deletion
training/.venv/bin/python playground/tuning/budget_sweep.py     # equal-budget deletion
training/.venv/bin/python playground/tuning/bootstrap.py        # CIs over pairs
training/.venv/bin/python playground/tuning/readability.py      # span shape, generated corpus
training/.venv/bin/python playground/tuning/validate.py         # full grid, 80 REAL test pairs
training/.venv/bin/python playground/tuning/readability_real.py # span shape, 300 real docs
```

## Result

| setting | value |
| --- | --- |
| ranking strategy | **`density`** — attention per token |
| split order | **`paragraph_first`** — line breaks, then sentences, then bullets, then balanced wrap |
| resume `min_words` | **30** |
| jd `min_words` | **40** |
| `merge_below_words` | **5** |

## The criterion

A highlight is good if removing it moves the score more than removing text the
model considered less important:

```
ratio = mean |y(doc without the highlighted text) - y(doc)|
        ------------------------------------------------------
        mean |y(doc without randomly chosen text) - y(doc)|
```

Two design points do the real work.

**Deletion, not `[MASK]`.** The Phase 4 `faith2.py` experiment established that
`[MASK]` is itself out of distribution — it perturbs every contextualised hidden
state, so masking random tokens already moves the prediction and the denominator
inflates. Removing the span leaves a document that is merely shorter.

**Equal deletion budget.** The obvious test — delete the single top-ranked span —
is confounded across granularities. At `min_words=8` the top span is ~6 words, so
the length-matched control is also ~6 words, both deltas shrink, and the ratio
inflates for free. Fine granularity wins on arithmetic rather than on merit, and
`sweep.py` shows exactly that pathology (resume peaks at `min_words=8`). The
headline experiment therefore removes the **same 15% of tokens** in every
configuration, taking spans greedily in rank order. A config with 6-word spans
deletes ~6 of them; one with 40-word spans deletes ~1. The control removes
randomly chosen spans up to the same budget, so numerator and denominator sit on
the same scale and granularities are comparable. Because the budget is fixed, the
control is *identical across strategies* — the denominator is literally the same
number for all six — so a strategy can only win by finding more consequential
text.

## 1. Ranking strategy — `density` wins

Six candidates: `mass` (Σ attention), `density` (Σ/n), `sqrt` (Σ/√n, BM25-style),
`log` (Σ/log(1+n)), `max_token`, `top3_mean`.

On **80 real held-out `strict_eval` test pairs**, across 16 configurations × 2
sides, `density` ranked first in **29 of 32 cells**. The three exceptions went to
`sqrt` by margins under 0.02.

Bootstrap over pairs on the generated corpus, paired differences (same pairs,
same controls, so far more sensitive than comparing overlapping intervals):

| | resume | jd |
| --- | --- | --- |
| density − mass | +0.039 [−0.038, +0.130] | **+0.091 [+0.025, +0.154]** |
| density − sqrt | +0.056 [−0.017, +0.145] | +0.024 [−0.049, +0.099] |
| density − top3_mean | +0.041 [−0.040, +0.137] | **+0.099 [+0.040, +0.156]** |
| density − max_token | +0.017 [−0.061, +0.115] | +0.055 [−0.063, +0.152] |

Significantly better than `mass` and `top3_mean` on the JD side, never
significantly worse anywhere, best point estimate on both sides. **Your intuition
was right**, and for the reason you'd expect: length normalisation stops a long
diffuse paragraph outranking a short dense one.

`mass` is kept as a UI option because it answers a different question — "where
did the attention go" rather than "which line is densest" — but it is the weaker
highlight.

## 2. Split order — `paragraph_first`

Paired bootstrap, density, generated corpus:

| side | paragraph_first − sentence_first |
| --- | --- |
| resume | +0.066 [−0.115, +0.239] |
| jd | +0.137 [−0.005, +0.268] |

Directionally positive on both sides, neither significant. On real pairs at
matched thresholds it wins 5/8 on resume and 4/8 on JD — a coin flip on
faithfulness alone.

Readability decides it, and decisively. Fraction of spans that coincide exactly
with a natural unit of the base delimiter, on 300 real documents:

| | paragraph_first | sentence_first |
| --- | --- | --- |
| resume @30 | 22% | 16% |
| jd @40 | **58%** | 43% |

Paragraph-first also degrades gracefully, which matters more than the averages
suggest — see §4.

## 3. `min_words` — flat, so readability decides

On real pairs the equal-budget ratio is essentially flat across the whole grid
(resume 1.76–2.11, JD 2.45–2.69), and every cell sits inside every other cell's
bootstrap CI (typical width ±0.5). **`min_words` is not resolvable by
faithfulness on this data.** Reporting a "winner" from the point estimates would
be overfitting the corpus, so the tie goes to span shape.

The apparent peak at small thresholds is the granularity artefact again: at
`min_words=12` on real resumes, median = p90 = p99 = 11 words, i.e. *every* span
is a mechanical hard wrap at an arbitrary word. On the generated corpus that
looks like:

```
min_words=16   11w | Machine learning engineer with 9 years of experience building, evaluating, and
               12w | operating ranking and retrieval systems for consumer marketplaces at scale. Core s

min_words=30   23w | Machine learning engineer with 9 years of experience building, evaluating, and ope
               12w | - Machine learning: transformer encoders, fine-tuning, embeddings, semantic simila
```

The chosen values cap the 90th-percentile span at **~29 words on both sides** —
a consistent maximum highlight size — while keeping as many natural units whole
as that allows.

## 4. `merge_below_words` — 3 was actively harmful

The one knob the main sweep held fixed, and it turned out to matter most. The
failure was visible in the UI before it was measured: on the ML fixture the JD
span "About the role" (3 words, 4 tokens) ranked **second** by attention per
token. Density's weakness is short spans, so the merge threshold matters more for
it than for any other strategy.

80 real pairs, at the chosen order and thresholds. `top<6w%` is how often the
#1-ranked span is under six words:

| merge_below | resume ratio | resume top<6w | jd ratio | jd top<6w |
| --- | --- | --- | --- | --- |
| 0 | 2.170 | 67% | 2.528 | 53% |
| 2 | 1.955 | 61% | 2.428 | 46% |
| 3 *(was)* | 1.886 | **48%** | 2.423 | **34%** |
| **5** *(now)* | **1.907** | **13%** | **2.463** | **15%** |
| 8 | 1.626 | 11% | 2.465 | 1% |
| 12 | 1.648 | 13% | 2.353 | 4% |

At the old default of 3, **half of all resume highlights were sub-six-word
fragments**. Moving to 5 removes almost all of them and faithfulness is
flat-to-slightly-better on both sides — a free win. Above 5 the resume ratio
drops sharply (1.63 at 8), so 5 is the corner.

Note again how the raw ratio rewards fragmentation: merge_below=0 scores highest
(2.170) while producing 3-word highlights 67% of the time. Any ratio-only
selection would have shipped that.

## 5. Why the two sides differ (and it is not what either of us expected)

Your original guess was that JD prose runs long and resume lines are short, so
the resume needs the tighter threshold. The *conclusion* holds — resume 30, JD 40
— but the mechanism is the opposite of the intuition, and it is a data-quality
finding worth knowing:

| 300 real docs | median words | median line breaks | natural units/doc | median unit |
| --- | --- | --- | --- | --- |
| resume | 194 | **5** | 9 | 5 words |
| jd | 358 | **32** | 27 | 8 words |

Real **JDs are cleanly bulleted** — 32 line breaks, 27 natural units — so a high
threshold preserves those lines whole (58% whole at `min_words=40`).

Real **resumes are frequently flattened**. Two actual test rows:

```
row 82577:  218 words, 21 newlines,  1 ". "   <- line structure, no sentence punctuation
row 54837:  514 words,  0 newlines,  0 ". "   <- no structure at all; scraping artefacts
            'Oracle Database Administrator Oracle span lDatabasespan span lAdministratorspan ...'
```

For documents like row 54837 there are no natural units to find and every method
degrades to a word wrap. This caps how good resume-side highlighting can get, and
it is a **preprocessing problem, not a segmentation one** — worth fixing upstream
if resume highlights matter.

It also settles the order choice: on row 82577, `sentence_first` starts from *one*
unit (1 period in 218 words) and only recovers via the line-break fallback, while
`paragraph_first` gets the 21 lines immediately. Paragraph-first starts right on
both document types and falls back when there is nothing to find.

## 6. A bug found in this measurement code

The deletion-score cache in `budget_sweep.py`, `validate.py` and `merge_sweep.py`
was keyed on `(pair, side, span_indices)`. Index tuple `(0,1,2)` means *different
text* under different segmentation configs, so configurations were reading each
other's cached scores. Fixed by keying on the character spans themselves, and
every affected experiment was re-run. The strategy conclusion was unchanged by
the fix (density − mass on JD went +0.091 -> +0.087, still significant);
`sweep.py` was never affected because it already keyed on char offsets.

## Caveats

- 12 generated pairs and 80 real pairs; CIs are wide and only the strategy
  conclusion is statistically separated.
- Real pairs were filtered to those fitting in 1024 tokens (**57%** of
  `strict_eval` rows), so the validation is biased toward shorter documents.
  Truncation would leave unrankable tail spans and change what the encoder sees
  when an earlier span is deleted — a different experiment.
- The 15% budget is one choice; the strategy ordering was not tested for
  sensitivity to it.
- Ratios here (2.0–2.7 on real JD text) are not comparable to the token-level
  `interpret.py` numbers (1/8 above 2.0). Span deletion and token masking are
  different perturbations, and this test is length-controlled.
