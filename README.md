# JobTransformer

A resume ↔ job-description fit scorer, trained end to end without a single human
label. A local 9B model judges 874,538 resume/JD pairs against a fixed rubric; a
much smaller cross-encoder learns to reproduce those judgements and, unlike the
judge, shows you which sentences drove each score.

Output is four scores in [1, 5]:
`requirement_coverage`, `seniority_fit`, `domain_alignment`, `ats_keyword_overlap`.

```
llm_judge/          training/                     playground/
Qwen3.5-9B      →   ModernBERT cross-encoder  →   score + span highlights
874,538 labels      156 M params, 16.5 M trained   FastAPI + browser UI
```

## Three folders

| | what it is | start here |
| --- | --- | --- |
| **[`llm_judge/`](llm_judge/README.md)** | building the corpus and labelling it with a local Qwen3.5-9B. Input/output file schemas, how to run the judge, how the pairs were sampled. | [`llm_judge/README.md`](llm_judge/README.md) |
| **[`training/`](training/README.md)** | the model and how it got good. Separate docs for the architecture, the training procedure, and the interpretability work. | [`training/README.md`](training/README.md) |
| **[`playground/`](playground/README.md)** | a local UI to score a pair and see the highlighted evidence, plus the parameter study behind it. | [`playground/README.md`](playground/README.md) |

### Documentation

| document | covers |
| --- | --- |
| [`training/docs/ARCHITECTURE.md`](training/docs/ARCHITECTURE.md) | encoder, per-aspect attention pooling, feature construction, parameter budget |
| [`training/docs/TRAINING.md`](training/docs/TRAINING.md) | data prep, the cold-start split, augmentation, the loss, hyperparameters, results |
| [`training/docs/INTERPRETABILITY.md`](training/docs/INTERPRETABILITY.md) | the pooler collapse, its repair, and an honest read of faithfulness |
| [`playground/tuning/REPORT.md`](playground/tuning/REPORT.md) | how the span-segmentation and ranking parameters were chosen by measurement |
| [`docs/DOWNLOAD_MODEL.md`](docs/DOWNLOAD_MODEL.md) | **start here** — fetching the checkpoint before running the playground |
| [`docs/LARGE_FILES.md`](docs/LARGE_FILES.md) | everything that lives outside git, with Drive links and checksums |

## Results

Test MSE, mean over the four aspects. Baseline = predicting each label's
training mean.

| | phase 3 | phase 4 | phase 5 *(shipped)* |
| --- | --- | --- | --- |
| test MSE | 0.6000 | 0.5168 | **0.4560** |
| resume attention entropy | 1.0000 *(uniform — broken)* | 0.178 | 0.398 |

Variance explained: 74.6% / 51.6% / 76.7% / 71.7%. Train 0.4518 · val 0.4502 ·
test 0.4560 — no overfitting.

Both improvements came from making the attention *readable*, not from the loss
function. The prediction that interpretability would cost accuracy was wrong
twice, in the same direction.

## Two things to know before trusting the numbers

- **`seniority_fit` is structurally handicapped.** 34.1% of its labels are null
  and the missingness is not random — the judge omits the field on poor matches.
  Those entries are masked out of the loss rather than imputed. That head is
  weak for a data reason, not a model reason.
- **There is no label-noise floor.** No `(resume, jd)` pair was judged twice, so
  there is no measured bar below which a dev MAE means fitting judge noise.
  Treat the MSEs as relative.

## Getting it running

Nothing over a few MB is in git — no LFS, no quota. The checkpoint and the two
judged-pair files come from Google Drive:

```bash
bash docs/fetch_model.sh          # 722 MB checkpoint, verified   -> playground
bash docs/fetch_model.sh --data   # + 1.4 GB of pairs and labels  -> retraining
```

See [`docs/DOWNLOAD_MODEL.md`](docs/DOWNLOAD_MODEL.md) if that fails — Drive
serves a virus-scan page instead of the file for anything over ~100 MB, and a
naive `wget` will save it as `best.pt`.

```bash
# score a pair in the browser
training/.venv/bin/pip install -r playground/requirements.txt
training/.venv/bin/uvicorn app:app --app-dir playground --port 8010

# retrain from the judged pairs (~12 h on one L4)
training/.venv/bin/python training/data/prepare_data.py --config training/data/config.json
training/.venv/bin/python training/phase3/augment.py
training/.venv/bin/python training/phase4/train.py --config training/phase5/config.json
```

## Checks

```bash
python3 playground/test_segment.py                        # 97 segmentation assertions
training/.venv/bin/python playground/attention_check.py   # model + aggregation wiring
training/.venv/bin/python training/phase4/interpret.py --run training/phase5/runs/phase5_seed42
```

## Hardware

Everything here was built on a single NVIDIA L4 (23 GB). The judge needs the
whole card; training needs ~16 GB; the playground needs ~2 GB. CPU inference
works but is slow (~880 ms/pair) and every software lever tried failed — see
`training/docs/INTERPRETABILITY.md` §8.
