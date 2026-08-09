# Training — resume/JD multi-aspect scorer

A partially-unfrozen ModernBERT cross-encoder that reads a (resume, JD) pair and
returns four scores in [1, 5]: `requirement_coverage`, `seniority_fit`,
`domain_alignment`, `ats_keyword_overlap`. Labels come entirely from
[`../llm_judge/`](../llm_judge/README.md).

## Where things are

| document | what it covers |
| --- | --- |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | the model: encoder, per-aspect attention pooling, heads, what is trainable |
| [`docs/TRAINING.md`](docs/TRAINING.md) | data prep, the split, augmentation, the loss, hyperparameters, results |
| [`docs/INTERPRETABILITY.md`](docs/INTERPRETABILITY.md) | how the pooler was made readable — the phase 3 collapse and its repair |

## Results

Test MSE, mean over the four aspects. Lower is better; the baseline is the
variance of each label, i.e. what predicting the training mean would score.

| | phase 3 | phase 4 | phase 5 *(shipped)* |
| --- | --- | --- | --- |
| test MSE | 0.6000 | 0.5168 | **0.4560** |
| vs. phase 3 | — | −13.9% | **−24.0%** |
| resume attention entropy | 1.0000 *(uniform — broken)* | peaked | peaked, wider |

Phase 5 variance explained per aspect: 74.6% / 51.6% / 76.7% / 71.7%.
Train 0.4518 · val 0.4502 · test 0.4560 — no overfitting.

`seniority_fit` is the weak head at 51.6%, and structurally so: 34.1% of its
labels are missing, not at random. See `docs/TRAINING.md`.

## Layout

```
training/
├── data/           prepare_data.py + config.json  →  processed/ (gitignored, 11 GB)
├── phase3/         baseline architecture + the diagnostics that condemned it
├── phase4/         the repaired architecture. THE CODE PHASE 5 ALSO RUNS.
├── phase5/         config + run only — its code was byte-identical to phase 4
└── */runs/         per-run metrics (tracked) and best.pt (gitignored, 722 MB)
```

Phase 5 is the same model as phase 4 retrained with `lambda_entropy` 0.1 → 0.04
and 3 epochs instead of 2. Keeping a second copy of four identical source files
would have been a lie about the history, so `phase5/` holds only what actually
differs.

## Reproducing

Needs the two judge outputs (see [`../docs/LARGE_FILES.md`](../docs/LARGE_FILES.md))
and a GPU. On one L4 the full path is roughly 12 hours.

```bash
cd training
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# 1. build train/val/test parquet from the judged pairs  (~50 min, streams)
.venv/bin/python data/prepare_data.py --config data/config.json

# 2. build the augmented training file  (~20 min, streams, flat memory)
.venv/bin/python phase3/augment.py

# 3. train phase 5  (phase 4's code, phase 5's config)
.venv/bin/python phase4/train.py --config phase5/config.json

# 4. plots, any time, from log.jsonl — no retraining
.venv/bin/python phase3/plot.py phase5/runs/phase5_seed42
```

`train.py --smoke` runs the identical code path on 3,200 rows in ~4 minutes.
It is not a separate branch — same dataset class, same loaders, same eval, same
final table — so a green smoke run means the wiring is right.

To reproduce phase 3 or 4 instead, point step 3 at `phase3/train.py` or
`phase4/train.py` with its own config.
