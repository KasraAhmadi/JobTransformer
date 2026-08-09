# How the model was trained

## 1. From judged pairs to matrices

[`../data/prepare_data.py`](../data/prepare_data.py), driven by
[`../data/config.json`](../data/config.json). It reads exactly two files:

| | file | role |
| --- | --- | --- |
| **X** | `llm_judge/data_store/pairs/pairs.full.jsonl.gz` | 874,538 pairs with full text |
| **Y** | `llm_judge/data_store/pairs/judge_results_score_only.fast.jsonl.gz` | the four scores |

Joined on `pair_id`. Two streaming passes over the 1.4 GB gzip (stage to
parquet, then dedup/split from the columnar file) so memory stays flat.

Outputs to `../data/processed/` (gitignored, 11 GB): `train.parquet` (663,422),
`val.parquet` (87,028), `test.parquet` (87,641), plus `report.md`,
`report.json` and `split_manifest.json`.

Row accounting:

```
874,538  pairs judged
   −299  judge returned ok=false, all four targets null
874,239  labelled pairs
−36,148  JD-holdout rows removed from TRAIN only (see §2)
838,091  = 663,422 train + 87,028 val + 87,641 test
```

Cleaning is deliberately minimal — no lowercasing, no boilerplate stripping.
Lowercasing is used for dedup **keys only**. Boilerplate impact is measured and
reported, not applied, because stripping it is a guess about what the model
finds useful.

## 2. The split, and why it changed

The first design was **double-cold**: partition resumes and JDs independently
and keep only pairs where both sides fall in the same bucket. That is the
strictest evaluation, and it discarded **46% of the data** — every pair whose
resume and JD landed in different buckets.

The shipped design is **resume-cold**. Group on `resume_id` only, 80/10/10.
Every JD associated with a resume follows that resume into its bucket, so
nothing is discarded for being "mixed". JDs recur across splits, which is fine
*within* a bucket (more contrast per resume) but means a val/test JD may have
been seen in training.

To keep that measurable rather than merely hoped-about, **5% of JDs are held out
of train entirely**. Val/test pairs using a held-out JD are genuinely unseen on
both axes and are flagged `strict_eval = true`. That subset is what every
honest evaluation in this repo reports on — including the interpretability
sweeps in `playground/tuning/`. It costs ~36k training rows.

```python
if mode == "double_cold":
    dedup["split"] = np.where(dedup.r_split == dedup.j_split, dedup.r_split, "discard")
    dedup["strict_eval"] = dedup.split.isin(("val", "test"))
else:                                    # resume_cold, shipped
    dedup["split"] = np.where(dedup.r_split == "train",
                              np.where(dedup.jd_held, "discard", "train"),
                              dedup.r_split)
    dedup["strict_eval"] = dedup.split.isin(("val", "test")) & dedup.jd_held
```

`report.md` also prints a JD-cold diagnostic split for comparison. Set
`jd_holdout_frac: 0.0` for pure resume-cold, or `mode: "double_cold"` to
reproduce the original.

### No label-noise floor exists

Zero duplicate `(resume_key, jd_key)` pairs in 874,538, so the judge was never
asked the same question twice and there is **no measured bar below which a dev
MAE means you are fitting noise**. Re-judging ~3k pairs would establish one.
Until then, treat the MSEs as relative, not absolute.

## 3. `seniority_fit` is handicapped, on purpose

34.09% of `seniority_fit` labels are null (298,042 of 874,239), and the
missingness is **not at random** — 68.8% missing in the `hard_low` sampling band
versus 5.5% in `high`. The judge omits the field on poor matches.

The spec said to impute 3.0. That would teach the head to answer 3.0 across a
third of the data, concentrated in one region of the input space, and the
symptom would be a deceptively low MSE next to a low correlation — predicting the
midpoint is nearly free when the midpoint is a third of your labels and the label
mean is 3.056.

`missing_policy: "mask"` is what shipped. Missing entries are dropped from the
loss; that head trains on the 65.9% that are real. The other three heads are
unaffected. This is why `seniority_fit` is the weakest aspect (51.6% variance
explained vs 74.6% / 76.7% / 71.7%) — it is a data problem, not a model problem.

## 4. Augmentation

[`../phase3/augment.py`](../phase3/augment.py) builds `train_aug` offline: the
train split at 2×, with light text perturbation. Streaming via
`pf.iter_batches(batch_size=20000)` — the first version materialised every text
as Python lists twice and would have peaked at 8–16 GB on a 15 GB box.

Written as both `train_aug.parquet` (1.9 GB) and `train_aug.arrow` (8.6 GB).
Training reads the **Arrow** file because it is memory-mapped: 8.6 GB on disk,
near-zero RSS, no per-epoch decompression.

## 5. Loss

Masked MSE plus an attention-entropy penalty:

```python
mse  = (((yh - torch.nan_to_num(y)) ** 2) * m).sum() / m.sum().clamp(min=1)
ent  = 0.5 * (attention_entropy(aR.float(), mR) + attention_entropy(aJ.float(), mJ))
loss = mse + lam * ent
```

- `m = torch.isfinite(y)` — the mask that implements §3.
- **No clamping inside the loss.** Clamping to [1,5] would zero the gradient
  exactly when the prediction is out of range, which is when it is most needed.
  Clamping happens at eval only.
- `ent` is normalised Shannon entropy, `H / log N`, so 1.0 is uniform and 0.0 is
  one token. Centring *allows* peaked attention; nothing in MSE *rewards* it —
  mean pooling is a perfectly good MSE solution, which is exactly how phase 3
  collapsed. `lambda_entropy` supplies the missing pressure. See
  [`INTERPRETABILITY.md`](INTERPRETABILITY.md).

## 6. Hyperparameters (phase 5, shipped)

| | value | |
| --- | --- | --- |
| encoder | `Alibaba-NLP/gte-reranker-modernbert-base` | |
| `max_len` | 1024 | measured better than 4096, see below |
| `n_train_layers` | 2 | + `final_norm` |
| `a_dim` / `hidden` / `dropout` | 128 / 512 / 0.1 | |
| `attn` | `entmax15` | |
| `center_pooler` / `score_init` | true / 0.05 | |
| `lambda_entropy` | **0.04** | phase 4 used 0.1 |
| `pooler_weight_decay` | 0.0 | |
| epochs | **3** | phase 4 used 2 |
| batch × grad_accum | 16 × 4 = 64 | |
| lr encoder / new | 1e-5 / 1e-3 | cosine, 5% warmup |
| weight decay / grad clip | 0.01 / 1.0 | |
| precision | bf16 autocast, sdpa | |
| seed | 42 | |

Batching is **length-bucketed** — sorting by approximate length before batching
cuts padding waste substantially at `max_len=1024`.

**`max_len=1024`, not 4096.** I recommended 4096; the ablation
(`phase3/eval_maxlen.py` → `maxlen_ablation.json`) showed 1024 is *better* on the
strict test subset (Pearson 0.7864 vs 0.7795) at ~4× less compute. Only 0.4% of
pairs exceed it. The recommendation was wrong and the measurement settled it.

## 7. Results

Test MSE per aspect. Baseline = variance of each label, i.e. predicting the
training mean.

| aspect | baseline | phase 3 | phase 4 | phase 5 | var. explained |
| --- | --- | --- | --- | --- | --- |
| requirement_coverage | 1.210 | 0.420 | 0.369 | **0.308** | 74.6% |
| seniority_fit | 1.455 | 0.881 | 0.803 | **0.704** | 51.6% |
| domain_alignment | 2.249 | 0.725 | 0.562 | **0.523** | 76.7% |
| ats_keyword_overlap | 1.020 | 0.374 | 0.333 | **0.289** | 71.7% |
| **mean** | | **0.6000** | **0.5168** | **0.4560** | |

Phase 5: train 0.4518 · val 0.4502 · test 0.4560. The three are within 0.006 of
each other — no overfitting, and arguably room to train longer.

Best checkpoint at step 60,000, val MSE 0.4485.

### What actually produced the gains

Neither gain came from the loss function. Both came from fixing the pooler:

- phase 3 → 4 (−13.9%): centring + LayerNorm + entmax + entropy penalty.
- phase 4 → 5 (−11.8%): `lambda_entropy` 0.1 → 0.04, one more epoch.

I predicted peaked attention would *cost* accuracy, and then that widening it
again would cost accuracy. Both predictions were wrong in the same direction:
making the attention more readable also made the model better. The most likely
reading is that mean pooling over ~500 tokens dilutes the signal, and that the
entropy penalty acts as a regulariser on which evidence the heads may use.

## 8. Reproducing

See [`../README.md`](../README.md). `train.py --smoke` runs the identical code
path on 3,200 rows in ~4 minutes — same dataset class, same loaders, same eval,
same final table. Every run appends to `runs/<name>/log.jsonl` with a `run_id`,
so `plot.py` renders the newest run rather than overlaying two on one axis.
