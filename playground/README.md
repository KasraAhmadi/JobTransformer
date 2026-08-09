# Fit Lens playground

A local evaluator for the phase-5 `ResumeJDScorer` checkpoint. It accepts pasted
text or text-based PDFs, returns the four 1-to-5 head scores plus their mean, and
highlights the paragraphs each head weighted most in both documents.

> **The findings write-up is [`tuning/REPORT.md`](tuning/REPORT.md)** — how the
> segmentation thresholds, the split order and the ranking strategy were chosen
> by measurement rather than taste, including the experiment design, the
> confidence intervals, two results that contradicted the obvious metric, and a
> bug found in the measurement code itself.

## Run it

**Step 0 — get the checkpoint.** It is 722 MB and not in git, so a fresh clone
cannot start without it. Full instructions and troubleshooting in
[`../docs/DOWNLOAD_MODEL.md`](../docs/DOWNLOAD_MODEL.md):

```bash
cd /path/to/JobTransformer
bash docs/fetch_model.sh          # downloads + verifies the SHA-256
```

Then install the web/PDF extras (the existing `training/.venv` already has
PyTorch and Transformers) and start the server:

```bash
training/.venv/bin/pip install -r playground/requirements.txt
training/.venv/bin/uvicorn app:app --app-dir playground --host 0.0.0.0 --port 8010
```

Open <http://localhost:8010>. The first evaluation loads the 722 MB checkpoint
and the ModernBERT encoder into GPU memory. The default is intentionally GPU
only. For a slow local smoke test, use `PLAYGROUND_ALLOW_CPU=1`.

Useful overrides:

```bash
PLAYGROUND_RUN_DIR=/path/to/run \
PLAYGROUND_DEVICE=cuda \
training/.venv/bin/uvicorn app:app --app-dir playground --port 8010
```

`PLAYGROUND_RUN_DIR` switches between the phase-4 and phase-5 runs without a
code change — they are the same architecture, and `inference.py` loads the class
from `training/phase4/` for both. Phase 3 has a different `model.py` and would
need `CODE_DIR` in `inference.py` pointed at `training/phase3`.

## Attribution: span-level pooler attention

Each head has a separate resume pooler and JD pooler. The only signal is their
trained attention weight, from a single forward pass — gradient x activation and
the attention*gradient hybrid were removed. They cost four extra backward passes
per request, which dominated the response time, and the deletion tests never
separated them from plain attention.

Attention is reported per **span**, not per token. Phase 5's entmax poolers put
mass on roughly 18-34 scattered word-pieces per document, and a reader has to
rebuild the sentence around each one. Summing that mass over paragraph-sized
spans makes the highlight directly readable, and because attention sums to 1
across a side, a span's mass is its share of that side's total attention.

### Segmentation policy (`segment.py`)

Every parameter below was chosen by measurement, not taste — see
[`tuning/REPORT.md`](tuning/REPORT.md).

1. Split unconditionally on the **base delimiter**: hard line breaks
   (`paragraph_first`, the default) or sentence ends (`sentence_first`).
2. Count words. A piece with at least `min_words` is long enough to split
   further, using the remaining delimiters in order — the other base delimiter,
   then bullet/list markers, then a **balanced** hard wrap. Splitting stops as
   soon as a piece is under the threshold, so `min_words` is a genuine ceiling.
   A 27-word sentence at 25 splits 14/13, not 25/2: a 2-word orphan would top
   the per-token ranking on almost no evidence.
3. Fragments under `merge_below_words` merge into a neighbour, unless that would
   break the threshold.

A period only ends a sentence when whitespace follows, so `github.com/foo`,
`3.5 years` and `v1.2` survive. Whitespace alone is not enough either: a period
closing an abbreviation (`B.S. Computer Science`, `Ph.D.`, `Acme Inc.`, `etc.`)
is not a terminator.

| parameter | default | why |
| --- | --- | --- |
| `order` | `paragraph_first` | Real JDs are cleanly bulleted (32 line breaks/doc); 58% of spans are whole natural units vs 43% for sentence-first. Degrades gracefully on resumes that have no line structure at all. |
| resume `min_words` | 30 | Caps the 90th-percentile span at ~29 words. |
| jd `min_words` | 40 | Also ~29 words at p90; higher because real JD lines are already short, so a high threshold preserves them whole. |
| `merge_below_words` | 5 | At 3, **half** of top-ranked resume spans were under six words (headings like "About the role" winning on four tokens). 5 cuts that to 13% at no faithfulness cost. |

Faithfulness turned out **flat across `min_words` and across `order`** on 80 real
test pairs — every cell inside every other cell's bootstrap CI — so those two are
set on readability. `merge_below_words` and the ranking strategy are the
parameters that genuinely moved the measurement.

Both `min_words` values and the split order are exposed as UI controls and API
form fields, so the defaults can be overridden per request.

### Ranking strategies

Both are returned on every response, so switching is instant and does not re-run
the model.

| Strategy | Value | Answers |
| --- | --- | --- |
| **Attention per token** (`density`, default) | `mass / tokens` | "which line is most concentrated?" — length-normalised |
| **Total attention** (`mass`) | sum of token weights in the span | "where did this head's attention go?" — long spans win on volume |

`density` is the measured winner: first in **29 of 32** configuration × side
cells on real held-out pairs, significantly better than `mass` and `top3_mean` on
the JD side, and never significantly worse anywhere. Four other candidates
(`sqrt`, `log`, `max_token`, `top3_mean`) were tried and lost; see the report.

Spans past the model's `longest_first` truncation are marked `seen: false`,
struck through in the UI, and excluded from ranking — never scored is not the
same as scored zero.

**Attention shows where the pooler looked, not what caused the score.** Span
deletion is a much better-behaved test than the old token-level masking — at the
shipped defaults, removing the top-ranked 15% of a JD moves the score ~2.5x more
than removing a random 15%, and ~1.9x on resumes — but a deletion ratio is
evidence of relevance, not a causal attribution, and the token-level audit in
`training/phase5` still passes only 1/8 at its 2.0 bar. Label the output
accordingly.

The provided fixtures are available through separate Fit and Unfit dropdowns
in the UI and under `playground/samples/`. They cover ML, backend platform,
analytics engineering, role mismatch, seniority mismatch, and domain mismatch
cases.

## Checks

```bash
python3 playground/test_segment.py                        # segmentation policy, 97 assertions
training/.venv/bin/python playground/attention_check.py   # model + aggregation wiring
```

`test_segment.py` covers lossless tiling under both split orders, the
period/abbreviation rules, `min_words` as a hard ceiling across separator types
and merge settings, and fragment merging. The tuning experiments live in
`playground/tuning/` and are listed at the top of `tuning/REPORT.md`.
`attention_check.py` verifies score reconstruction against the native forward,
disjoint resume/JD masks, per-head weight normalization, no cross-segment
leakage, that spans re-tile the source text, and that the span masses re-sum to
the 1.0 the pooler emitted.
