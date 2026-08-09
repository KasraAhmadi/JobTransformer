# Interpretability — the pooler collapse and its repair

The per-aspect attention map `a` is the whole interpretability story: for each
of the four aspects, a distribution over the resume tokens and another over the
JD tokens. Render it and you can see what the model weighted.

In phase 3 that map was **exactly uniform**, and finding out why is the most
useful thing in this repo.

## 1. The symptom

The playground showed every resume token shaded identically. Measured
(`phase3/diag_attention.py` → `runs/phase3_seed42/attention_diag.json`):

| aspect (resume side) | entropy / log N | max / uniform | energy std |
| --- | --- | --- | --- |
| requirement_coverage | 0.9999958 | 1.065 | 0.0032 |
| seniority_fit | 0.9999993 | 1.000 | 0.0015 |
| domain_alignment | 0.9999936 | 1.078 | 0.0036 |
| ats_keyword_overlap | 0.9999890 | 1.062 | 0.0058 |

Normalised entropy of 1.0000 is not "nearly uniform". It is uniform. The pooler
was a very expensive mean.

**The UI was checked first, and it was correct** — it faithfully rendered a flat
map. The bug was in the model.

## 2. The cause

`phase3/diag_fix.py` walked the pooler forward one operation at a time on a real
pair:

1. ModernBERT token vectors have **norm ≈ 39** and **mean pairwise cosine 0.923**
   — they are dominated by a shared component, not by what each token says.
2. `Linear(768, 128)` at default init turns norm-39 inputs into pre-activations
   of about **±41**.
3. `tanh(±41)` is saturated for **100%** of units. Every token emits the same
   vector.
4. Identical vectors → identical energies → softmax → uniform.

So the map was not "poorly trained". It was **arithmetically incapable** of
being anything else. No amount of extra training would have moved it.

Two hypotheses I had were wrong, and measurement killed both:

- *"Weight decay shrank the pooler weights toward zero."* The weights had
  actually **grown** 1.9–5.5× during training. Wrong.
- *"The heads ignore the pooled vector."* They did not; the model scored fine.
  It was fine **because** mean pooling is a perfectly reasonable feature.

That last point is the real lesson: **nothing in an MSE objective rewards
peaked attention.** Mean pooling is a good solution. The model was not broken,
it was correctly optimising an objective that did not ask for interpretability.

## 3. The repair (phase 4)

Four changes, each addressing one link in the chain above:

| # | change | what it fixes | measured effect |
| --- | --- | --- | --- |
| 1 | **across-token centring** | removes the 0.923-cosine shared component | energy std 0.000 → 0.55–6.86; saturation 100% → 1.8% |
| 2 | **LayerNorm** | rescales norm ~39 → ~1 so `tanh` cannot saturate | complementary to 1, not a substitute |
| 3 | **entmax-1.5** | softmax cannot emit a true zero over ~500 tokens | exact zeros, so a highlight is readable |
| 4 | **entropy penalty** | MSE never rewarded peakedness | supplies the missing pressure |

Plus `score_init` 0.02 → 0.05: energies must start with O(1) spread, because the
gradient through a flat map is tiny and tokens outside entmax's support receive
exactly zero gradient.

A fifth change was deferred: **cross-attention** between the two segments, so a
resume token's weight can depend on the JD. Not needed yet.

Both poolers got all four changes — resume and JD are separate `Pooler`
instances constructed with the same kwargs.

## 4. Results

| | phase 3 | phase 4 | phase 5 |
| --- | --- | --- | --- |
| resume entropy (mean over aspects) | **1.0000** | 0.178 | 0.398 |
| jd entropy | **1.0000** | 0.111 | 0.320 |
| active resume tokens | 100% | 2.4% | 7.3% |
| test MSE | 0.6000 | 0.5168 | **0.4560** |

Phase 5 relaxed `lambda_entropy` from 0.1 to 0.04 because phase 4's maps were
*too* sharp — around 3 effective tokens, which reads as arbitrary. At 0.04 the
maps cover roughly 8 effective tokens and 18–34 non-zero word-pieces.

**Interpretability and accuracy did not trade off.** I predicted twice that they
would — first that peaking the attention would cost accuracy (it gained 13.9%),
then that widening it again would cost accuracy (it gained a further 11.8%).
Both predictions were wrong.

## 5. Faithfulness — the honest part

Attention shows where the pooler looked. Whether that is *why* the score came
out is a separate question, and it is tested by perturbation.

`phase4/interpret.py` masks the top-3 tokens vs 3 random tokens and compares
|Δscore|. Bar: ratio ≥ 2.0.

**Phase 4 and phase 5 both pass 1 of 8 aspect×segment cells** (ratios 1.16–2.11).
That has not improved.

Reasons to believe the test understates the maps rather than the maps being
decorative:

- `phase4/faith2.py` shows `[MASK]` is itself out of distribution — it perturbs
  every contextualised hidden state, so masking *random* tokens already moves the
  prediction a lot and the denominator inflates.
- Phase 3, whose attention was exactly uniform, "passed" one protocol at 2.38 —
  impossible, and a clear sign of `topk` tie-breaking on a flat map. Phase 3 is
  the null baseline the test bottoms out at.
- Documents are redundant. Masking one occurrence of "Python" leaves five more.
  The untested fix is to mask *all* occurrences of a highlighted term.

Span-level deletion behaves far better than token masking: at the playground's
shipped settings, removing the top-ranked 15% of a JD moves the score ~2.5× more
than removing a random, length-matched 15%. See
[`../../playground/tuning/REPORT.md`](../../playground/tuning/REPORT.md).

**Label the output "what the model attends to", not "what caused the score."**

## 6. Aspects attend similarly

Mean pairwise Jensen–Shannon divergence between the four aspects' resume maps is
**0.0989** (phase 5; 0.0975 in phase 4), against a maximum of ln 2 = 0.693.

The aspects are not attending identically — `seniority_fit` reliably finds
"Senior"/"Engineer" and the years-of-experience line, `ats_keyword_overlap`
finds the skills list — but they overlap heavily. That tracks the label
correlation, so it is not obviously wrong; it does mean four separate maps carry
less independent information than four separate maps suggest.

## 7. Where to go next

1. **Redundancy-aware faithfulness** — mask every occurrence of a highlighted
   term, not just the top-k positions. Cheapest test with the highest chance of
   explaining the 1/8.
2. **Cross-attention pooling** (the deferred change) — let a resume token's
   weight depend on the JD. The obvious lever if per-aspect divergence needs to
   increase.
3. **A label-noise floor** — re-judge ~3k pairs. Without it there is no bar
   below which a dev MAE means fitting judge noise.

## 8. Scripts

| script | what it produced |
| --- | --- |
| `phase3/diag_attention.py` | the collapse measurement (`attention_diag.json`) |
| `phase3/diag_fix.py` | the per-operation walk that found `tanh` saturation |
| `phase3/diag_occlusion.py` | first occlusion check |
| `phase4/interpret.py` | sanity, entropy, inter-aspect divergence, top tokens, faithfulness |
| `phase4/faith2.py` | mask-vs-delete protocol comparison, phase 3 as null baseline |
| `phase3/eval_strict.py` | metrics restricted to the `strict_eval` subset |
| `phase3/eval_maxlen.py` | the ablation that chose `max_len=1024` |
| `phase3/bench_latency.py`, `bench_cpu*.py`, `bench_onnx.py` | latency study; every CPU software lever failed, int8 destroyed accuracy even restricted to the encoder |
