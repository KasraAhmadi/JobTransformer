# Large files — what lives outside git, and what you actually need

No Git LFS. Nothing over a few MB is tracked. This page lists every artifact
that must come from somewhere else, ranked by how badly you need it.

Verify anything you download:

```bash
sha256sum -c docs/SHA256SUMS.txt      # run from the repo root
```

## Tier 1 — required to retrain the model (1.4 GB)

These two files, and only these two, are the training input.
`training/data/config.json` reads exactly them and nothing else.

| file | size | sha256 (first 16) | role |
| --- | --- | --- | --- |
| `llm_judge/data_store/pairs/pairs.full.jsonl.gz` | 1.4 GB | `aeecefb09f6ea476` | **X** — 874,538 resume/JD pairs with full text |
| `llm_judge/data_store/pairs/judge_results_score_only.fast.jsonl.gz` | 37 MB | `f2728ee63a1e006b` | **Y** — the four judge scores per pair |

Both hold 874,538 records, joined on `pair_id`. Without the second file there
are no labels at all, so it is not optional despite being 40x smaller.

Regenerable? The labels are, in about 30 GPU-hours: `pairs.full.jsonl.gz` →
`llm_judge/scripts/run_pairs_fast.sh`. The pairs themselves need the raw corpora
(Tier 4) plus the full build. Keep both.

## Tier 2 — required to run the model without retraining (722 MB)

| file | size | sha256 (first 16) |
| --- | --- | --- |
| `training/phase5/runs/phase5_seed42/best.pt` | 722 MB | `60d8764e4fddde3d` |

The shipped checkpoint. `playground/` will not start without it. Every metric
in the docs comes from this file.

## Tier 3 — history, useful for comparison (1.4 GB)

| file | size | sha256 (first 16) | why keep |
| --- | --- | --- | --- |
| `training/phase4/runs/phase4_seed42/best.pt` | 722 MB | `1c2fa3733f0bb8ff` | first repaired pooler; `phase4/faith2.py` compares against phase 3 |
| `training/phase3/runs/phase3_seed42/best.pt` | 722 MB | `6f697c85217cdb44` | the collapsed-pooler baseline; the null model for every faithfulness test |

Drop these if space is tight. Nothing in the serving path needs them.

## Tier 4 — regenerable, do not upload (~34 GB)

| path | size | how to rebuild |
| --- | --- | --- |
| `llm_judge/data_store/hf_models/` | 19 GB | re-download Qwen3.5-9B from the Hub |
| `training/data/processed/` | 11 GB | `training/data/prepare_data.py` from Tier 1, ~50 min |
| `llm_judge/data_store/index/` | 2.8 GB | `llm_judge/pipeline/embed_pool.py` |
| `llm_judge/data_store/raw/` | 1.3 GB | `llm_judge/pipeline/download.sh` + `fetch_hf.sh` |
| `llm_judge/data_store/{job_descriptions,resumes}.json` | 1.1 GB | `llm_judge/pipeline/build_pool.py` |
| `llm_judge/data_store/sampled/` | 310 MB | `llm_judge/pipeline/sample_distributed.py` |

`llm_judge/data_store/pairs/pairs.ids.jsonl` (318 MB) also sits here. It is
written by `generate_pairs.py` and **read by nothing** — an id-only mirror of the
same 874,538 pairs, kept for provenance. Upload it only if you want the audit
trail.

## Uploading to external storage

Recommended set: **Tier 1 + Tier 2 = 2.2 GB**. Add Tier 3 for the full 3.6 GB.

Authentication is interactive and this box has no browser, so it cannot be
scripted end to end. Install rclone from the official script, not from apt —
Ubuntu ships v1.53 (2020), old enough that Google's OAuth flow may reject it:

```bash
curl https://rclone.org/install.sh | sudo bash
rclone version          # want 1.6x or newer
```

Then create the remote. The answers that matter:

```
rclone config
  n) New remote
  name>    gdrive
  Storage> drive                    # "Google Drive" in the list
  client_id>                        # blank (rclone's shared one, rate-limited)
  client_secret>                    # blank
  scope>   3                        # drive.file -- rclone only sees files it created
  root_folder_id>                   # blank
  service_account_file>             # blank
  Edit advanced config?  n
  Use auto config?       n          # <-- CRITICAL: headless, no browser here
```

Answering `n` to *Use auto config* makes rclone print a command to run **on a
machine that has a browser**:

```bash
rclone authorize "drive"            # run this on your laptop
```

That opens Google's consent screen and prints a JSON token. Paste it back into
the waiting prompt on this box, answer `n` to "team drive", `y` to confirm.

Verify before uploading:

```bash
rclone listremotes                  # expect: gdrive:
rclone lsd gdrive:                  # lists your Drive folders
```

Then, from the repo root:

```bash
bash docs/upload_large_files.sh gdrive:JobTransformer
```

## Where they are now

Hosted on Google Drive, shared read-only by link.

| artifact | Drive file id | link |
| --- | --- | --- |
| `pairs.full.jsonl.gz` | `1Qf6Z1tChgHsRMXfHkg-8Q5i6MGnCJjqB` | [open](https://drive.google.com/open?id=1Qf6Z1tChgHsRMXfHkg-8Q5i6MGnCJjqB) |
| `judge_results_score_only.fast.jsonl.gz` | `1DY_NLN6jlY4ujMLOkxkYfe9ICyOtBwkW` | [open](https://drive.google.com/open?id=1DY_NLN6jlY4ujMLOkxkYfe9ICyOtBwkW) |
| `phase5_best.pt` | `10fPdguZDHaxvukJSwXBN-tBjTAY0zIjX` | [open](https://drive.google.com/open?id=10fPdguZDHaxvukJSwXBN-tBjTAY0zIjX) |

Phase 3 / phase 4 checkpoints and `pairs.ids.jsonl` are in the same Drive folder
under `optional/`, unlinked because nothing needs them.

**Do not fetch these with plain `wget`/`curl` on the share link.** Files over
~100 MB return Google's virus-scan interstitial, which saves as a 2.4 KB HTML
file with the right name. Use the script, or see
[`DOWNLOAD_MODEL.md`](DOWNLOAD_MODEL.md) for the endpoint that works:

```bash
bash docs/fetch_model.sh          # checkpoint only, verified
bash docs/fetch_model.sh --data   # + the two files needed to retrain
bash docs/fetch_model.sh --check  # verify what is already on disk
```

## Re-uploading later

If the set changes, re-upload with `docs/upload_large_files.sh` and update the
table above. Note that rclone's shared Google client_id is being retired during
2026 — when it stops working, create your own:
<https://rclone.org/drive/#making-your-own-client-id>

## Restoring into a fresh clone

```bash
bash docs/fetch_model.sh --data      # does all of this, with verification
```

Or with rclone, if you have the remote configured:

```bash
mkdir -p llm_judge/data_store/pairs training/phase5/runs/phase5_seed42
rclone copy gdrive:JobTransformer/pairs.full.jsonl.gz                    llm_judge/data_store/pairs/
rclone copy gdrive:JobTransformer/judge_results_score_only.fast.jsonl.gz llm_judge/data_store/pairs/
rclone copy gdrive:JobTransformer/phase5_best.pt                         training/phase5/runs/phase5_seed42/
mv training/phase5/runs/phase5_seed42/phase5_best.pt training/phase5/runs/phase5_seed42/best.pt
sha256sum -c docs/SHA256SUMS.txt
```
