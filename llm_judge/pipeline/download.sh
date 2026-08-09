#!/usr/bin/env bash
# Fetch every source dataset into data/raw/. Idempotent -- re-running re-syncs.
#
#   ./download.sh && .venv/bin/python build_pool.py
#
# Auth:
#   HuggingFace  public; no token needed, but HF_TOKEN raises the anonymous
#                500-req/300s API rate limit and makes large pulls smoother
#   Kaggle       needs ~/.kaggle/access_token (kagglehub OAuth) or
#                ~/.kaggle/kaggle.json (classic API key)
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

echo "== HuggingFace (9 datasets, with retry/backoff)"
./fetch_hf.sh
hf_status=$?

echo
echo "== Kaggle (3 datasets)"
.venv/bin/python - <<'PY'
import shutil
from pathlib import Path

import kagglehub

targets = {
    "saugataroyarghya/resume-dataset": "kaggle-resume-dataset",
    "hassnainzaidi/resume-classification-dataset-for-nlp": "kaggle-resume-classification",
    "sayyedfaizan95/resume-and-job-description": "kaggle-resume-and-job-description",
}
for slug, name in targets.items():
    try:
        src = Path(kagglehub.dataset_download(slug))
        dest = Path("raw") / name
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest)
        print(f"OK   {name}")
    except Exception as exc:
        print(f"FAIL {name}: {type(exc).__name__}: {exc}")
PY

echo
du -sh raw/* | sort -h
exit "$hf_status"
