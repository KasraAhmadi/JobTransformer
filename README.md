# JobTransformer — Resume ↔ JD fit classifier

Fine-tunes **`Alibaba-NLP/gte-reranker-modernbert-base`** as a **cross-encoder
3-class classifier**: `No Fit` / `Potential Fit` / `Good Fit`.

- **Framing:** resume and JD are fed as a text *pair*, so the tokenizer inserts
  the separator token → `[CLS] resume [SEP] jd [SEP]`. A single 3-way softmax
  head sits on the pooled output.
- **Input cleaning:** each raw `text` is sliced into just the JD span
  (`For the given job description <<...>>`) and resume span (`resume: <<...>>`).
  This also **removes the leaked answer** ("...The result is, <label>") that the
  raw text ends with.
- **Dataset:** [`facehuggerapoorv/resume-jd-match`](https://huggingface.co/datasets/facehuggerapoorv/resume-jd-match)
  (train 6,240 / test 1,760). A 10% stratified slice of train is held out for
  model selection; the **test split is used only for final evaluation**.

## Run

```bash
./run.sh          # setup venv → train → evaluate on test
./run.sh eval     # evaluate only (reuse outputs/best)
```

## Output

`evaluate.py` prints **F1 per label** and the **macro F1 average**, plus a full
classification report and confusion matrix.

## Tuning (env vars)

| var        | default | note |
|------------|---------|------|
| `MAX_LEN`  | 1024    | token budget for resume+JD. Raise toward 8192 on a big GPU. |
| `EPOCHS`   | 3       | |
| `TRAIN_BS` | 8       | lower to 4 if MPS runs out of memory |
| `GRAD_ACCUM` | 2     | effective batch = TRAIN_BS × GRAD_ACCUM |
| `LR`       | 2e-5    | |
| `USE_CLASS_WEIGHTS` | 1 | inverse-frequency weighted loss (No Fit dominates) |
| `ATTN_IMPL`| sdpa    | set to `eager` if sdpa misbehaves on MPS |

Example — bigger run on cloud GPU:

```bash
MAX_LEN=4096 TRAIN_BS=16 EPOCHS=4 ./run.sh
```

## Notes for MacBook (Apple Silicon)

- Uses the **MPS** backend automatically; `PYTORCH_ENABLE_MPS_FALLBACK=1` lets any
  unimplemented op fall back to CPU instead of crashing.
- `MAX_LEN=1024` keeps a full run feasible on a laptop. Training time still runs
  to a few hours — move to a GPU (just run the same `run.sh`) if it's too slow.
