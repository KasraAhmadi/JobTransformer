# Get the model before starting the playground

The playground needs a 722 MB checkpoint that is **not in git**. Without it the
server starts and then fails the first request with:

```
InferenceError: Checkpoint not found:
  training/phase5/runs/phase5_seed42/best.pt
```

This page is only about fixing that. For everything else that lives outside git,
see [`LARGE_FILES.md`](LARGE_FILES.md).

## One command

```bash
cd /path/to/JobTransformer
bash docs/fetch_model.sh
```

Downloads the checkpoint to the exact path the playground expects, verifies its
SHA-256, and refuses to keep a file that does not match. Takes a few minutes.

Then:

```bash
training/.venv/bin/pip install -r playground/requirements.txt
training/.venv/bin/uvicorn app:app --app-dir playground --host 0.0.0.0 --port 8010
```

Open <http://localhost:8010>.

### Other modes

```bash
bash docs/fetch_model.sh --check    # verify what is on disk, download nothing
bash docs/fetch_model.sh --data     # also fetch the 1.4 GB needed to RETRAIN
```

`--data` is only for retraining. The playground never touches those files.

## Doing it by hand

| file | destination | sha256 |
| --- | --- | --- |
| `phase5_best.pt` | `training/phase5/runs/phase5_seed42/best.pt` | `60d8764e4fddde3d…` |

```bash
mkdir -p training/phase5/runs/phase5_seed42
curl -L --progress-bar \
  "https://drive.usercontent.google.com/download?id=10fPdguZDHaxvukJSwXBN-tBjTAY0zIjX&export=download&confirm=t" \
  -o training/phase5/runs/phase5_seed42/best.pt
sha256sum training/phase5/runs/phase5_seed42/best.pt
```

Browser link, if you prefer:
<https://drive.google.com/open?id=10fPdguZDHaxvukJSwXBN-tBjTAY0zIjX>
— rename the download to `best.pt` and put it in the directory above.

### Why the odd URL

`drive.google.com/uc?export=download&id=…` **does not work for this file.**
Anything over ~100 MB gets Google's "can't scan this file for viruses"
interstitial, and `wget`/`curl` will happily save that 2.4 KB HTML page as
`best.pt`. The failure then shows up much later as an unintelligible unpickling
error.

`drive.usercontent.google.com/download?...&confirm=t` is the endpoint that
interstitial's own form submits to. That is what the script uses, and it was
tested against these files: HTTP 206, `application/octet-stream`, and a real
torch zip header.

If you would rather not think about it, `pip install gdown` handles the same
thing:

```bash
gdown 10fPdguZDHaxvukJSwXBN-tBjTAY0zIjX -O training/phase5/runs/phase5_seed42/best.pt
```

## Did it work?

```bash
bash docs/fetch_model.sh --check
training/.venv/bin/python playground/attention_check.py
```

The second command loads the checkpoint and reconstructs scores through the
explanation path. Expect:

```
pooler attention + span aggregation check passed
score max abs diff=0.00000000
```

A non-zero diff means the wrong checkpoint. An unpickling error means you
downloaded the HTML page — check the file size is 722 MB, not 2.4 KB.

## Troubleshooting

| symptom | cause |
| --- | --- |
| `best.pt` is ~2.4 KB | you got the virus-scan page; use the `confirm=t` URL |
| `CHECKSUM FAILED` + "that is Google's interstitial" | same, or the share link was revoked |
| `Sign in` / `Request access` HTML | the file is no longer shared publicly |
| `_pickle.UnpicklingError` | truncated or HTML file; delete and refetch |
| `CUDA is unavailable` | expected — the playground is GPU-only by default; set `PLAYGROUND_ALLOW_CPU=1` for a slow local test |

## Other checkpoints

Phase 3 and phase 4 are **not** needed to run anything. They exist so the
interpretability comparisons in
[`../training/docs/INTERPRETABILITY.md`](../training/docs/INTERPRETABILITY.md)
can be reproduced — phase 3 is the collapsed-pooler baseline that
`training/phase4/faith2.py` uses as its null model. They are in the `optional/`
folder of the Drive upload.
