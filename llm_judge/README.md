# LLM-as-judge — labelling 874,538 resume/JD pairs

This folder produces the **only** supervision the scorer ever sees. A local
Qwen3.5-9B reads one resume and one job description and returns four calibrated
1–5 scores. There are no human labels anywhere in this project.

```
raw corpora ──► pool ──► embeddings ──► sampled ──► pairs ──► JUDGE ──► labels
 download.sh   build_    embed_pool   sample_    generate_   run_pairs   judge_results_
 fetch_hf.sh   pool.py   .py          distrib.py  pairs.py    _fast.sh   score_only.gz
```

Everything under `data_store/` is gitignored — see
[`../docs/LARGE_FILES.md`](../docs/LARGE_FILES.md).

---

## 1. The files that matter

### Judging input

| file | size | what it is |
| --- | --- | --- |
| `data_store/pairs/pairs.full.jsonl.gz` | 1.4 GB | 874,538 pairs, **full text of both sides** |

One JSON object per line:

```json
{"pair_id": "pair:000000001",
 "resume_id": "...", "jd_id": "...",
 "resume_sample_index": 0, "jd_sample_index": 19,
 "resume_source": "...", "jd_source": "...",
 "cosine": 0.773316, "band": "high", "anchor": "resume", "fallback": false,
 "resume_text": "...", "jd_text": "..."}
```

Only `resume_text` and `jd_text` reach the judge. `cosine`, `band` and `anchor`
record how the pair was sampled (see §4) and exist so you can slice results by
difficulty afterwards.

### Judging output

| file | size | what it is |
| --- | --- | --- |
| `data_store/pairs/judge_results_score_only.fast.jsonl.gz` | 37 MB | 874,538 verdicts |

```json
{"pair_id": "pair:000000001", "resume_id": "...", "jd_id": "...",
 "resume_sample_index": 0, "jd_sample_index": 19,
 "band": "high", "anchor": "resume", "cosine": 0.773316,
 "ok": true,
 "verdict": {"requirement_coverage": 1, "seniority_fit": 1,
             "domain_alignment": 1, "ats_keyword_overlap": 1,
             "weighted_score": 1.0},
 "error": null, "latency_s": 9.6, "prompt_tokens": 3614, "completion_tokens": 54}
```

The sampling fields are carried through from the input, so the labels can be
sliced by band without re-reading the 1.4 GB file.

`ok: false` sets `verdict: null` and puts the reason in `error` (schema
violation, context overflow). That happened to **299 pairs**, 0.034%, and
`prepare_data.py` drops them.

Scores are joined back to text on `pair_id`. Both files carry `resume_id` and
`jd_id`, which is what makes the cold-start split in `training/` possible.

### Provenance, tracked in git because it is small

| file | what it records |
| --- | --- |
| `metadata/pairs.meta.json` | pair counts per sampling band, pool sizes, generator settings |
| `metadata/judge_length_analysis.json` | prompt-length percentiles that set `MAX_LEN=8192` |
| `metadata/raw_sources.MANIFEST.json` | which public datasets the corpora came from |
| `metadata/plots/*.umap.png` | UMAP of the resume and JD embedding pools |
| `samples/*.jsonl` | tiny input/output examples — read these before the 1.4 GB file |

Look at `samples/judge_input.smoke.jsonl` and
`samples/judge_results_score_only.smoke.jsonl` to see the exact schema without
decompressing anything.

---

## 2. Running the judge

### Setup

```bash
cd llm_judge
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# Qwen3.5-9B lands in data_store/hf_models (19 GB), gitignored
HF_HOME=data_store/hf_models .venv/bin/huggingface-cli download Qwen/Qwen3.5-9B
```

### Serve

```bash
./scripts/serve.sh                       # vLLM on 127.0.0.1:8000
```

Qwen3.5-9B in bf16 is 17.98 GiB of weights on a 22.49 GiB L4 — tight. It fits
because Qwen3.5 is a hybrid: only 8 of 32 layers are full attention, so KV costs
32 KiB/token instead of ~128 KiB/token. Knobs in the order to try them on OOM:
`MAX_LEN=8192`, `MAX_SEQS=4`, `ENFORCE_EAGER=1`, `GPU_UTIL=0.93`. All documented
at the top of `scripts/serve.sh`.

### Smoke-test before committing the GPU

```bash
./scripts/smoke.sh                       # a handful of pairs, prints verdicts
```

Do this after any edit to `templates/resume_jd_fit.yaml`.

### Full run

```bash
./scripts/run_pairs_fast.sh              # starts the server if it is not up
```

**Resumable.** Output is appended as gzipped JSONL and completed `pair_id`s are
read back on start, so a killed run continues where it stopped — the full 874k
run here was spread over several sessions. Settings: `MAX_LEN=8192`,
`MAX_SEQS=12`, concurrency 12, on a single L4.

Overrides: `INPUT`, `OUTPUT`, `LIMIT`, `BATCH_SIZE`, `MAX_LEN`, `MAX_SEQS`,
`JUDGE_CONCURRENCY`. Point `JT_DATA_STORE` elsewhere to move the bulk data off
this disk.

```bash
./scripts/stop.sh                        # shut the server down
```

---

## 3. What the judge is asked

`templates/resume_jd_fit.yaml` is the whole specification — system prompt,
Jinja user template, and the JSON schema the output is constrained to. Nothing
about the criteria lives in Python. Four dimensions:

| dimension | what it measures | notes |
| --- | --- | --- |
| `requirement_coverage` | JD requirements backed by resume evidence | the core signal; a missing must-have caps it at 3 |
| `seniority_fit` | stated level / years vs. what the resume shows | penalises over- **and** under-levelling; **nullable** |
| `domain_alignment` | does the candidate's trajectory point at this role family | |
| `ats_keyword_overlap` | literal term overlap, string-level not semantic | |

Scores are 1–5 in 0.5 steps. `weighted_score` is reported at
0.45/0.20/0.20/0.15 with na-dimensions dropped and weights renormalised — the
trainer ignores it and learns the four heads directly.

Decoding is greedy (`temperature=0`) and schema-constrained, so a verdict either
parses or is marked `ok: false`.

### The one thing to know before training on this

**`seniority_fit` is null in 34.1% of the corpus, and not at random.** It is
missing in 68.8% of the `hard_low` band versus 5.5% of `high` — the judge omits
the field on poor matches, exactly where the rubric says to set `na: true` when
the JD states no level. Imputing a midpoint would teach that head to answer 3.0
across a third of the data, concentrated in one region of the input space. The
trainer masks those entries out of the loss instead; see
[`../training/docs/TRAINING.md`](../training/docs/TRAINING.md).

---

## 4. How the pairs were built

Scripts in `pipeline/`, in order. All resolve data through `pipeline/paths.py`
(`JT_DATA_STORE` overrides the location).

| step | script | output |
| --- | --- | --- |
| 1 | `download.sh`, `fetch_hf.sh` | `data_store/raw/` — public resume and JD datasets |
| 2 | `build_pool.py` | `data_store/{resumes,job_descriptions}.json` — deduped, cleaned |
| 3 | `embed_pool.py` | `data_store/index/*.faiss`, `*.vectors.npy` |
| 4 | `cluster_project.py` | cluster assignments + UMAP projection |
| 5 | `sample_distributed.py` | `data_store/sampled/` — 50k resumes, 50k JDs spread across clusters |
| 6 | `generate_pairs.py` | `data_store/pairs/pairs.full.jsonl.gz` |
| 7 | `prepare_judge_input.py` | small smoke slices |
| 8 | `analyze_judge_lengths.py` | prompt-length study that fixed `MAX_LEN` |
| 9 | `judge_pairs_stream.py` | the labels (driven by `scripts/run_pairs_fast.sh`) |

Pairing is **stratified by cosine similarity, not random**, because uniform
pairing over 50k×50k would be almost entirely trivial mismatches. Per resume:
5 `high` (cos ≥ 0.6), 5 `mid` (0.5–0.6), 3 `hard_low` (0.4–0.5), 2 uniform
`random`; plus 3 top resumes per JD as a JD-side anchor. That yields 874,538
pairs with a usable spread of difficulty — the `hard_low` band is what stops the
scorer from solving the task with topic matching alone.

---

## 5. Layout

```
llm_judge/
├── judge/          runner, vLLM client, schema decoding, template loading
├── templates/      resume_jd_fit.yaml — the rubric, the prompt, the schema
├── scripts/        serve.sh · run_pairs_fast.sh · smoke.sh · stop.sh
├── pipeline/       corpus build → embed → sample → pair → judge
├── samples/        tiny input/output examples (tracked)
├── metadata/       pair stats, length study, source manifest, UMAP plots
└── data_store/     GITIGNORED — 25 GB of corpora, indexes, pairs, model cache
```
