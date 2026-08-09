"""Where the bulk data lives.

The pipeline scripts used to sit next to their own data in a single `data/`
directory, so every one of them derived its paths from `Path(__file__).parent`.
The code now lives in `llm_judge/pipeline/` and the data -- 25 GB of raw corpora,
FAISS indexes, generated pairs and the HF model cache -- lives in
`llm_judge/data_store/`, which is gitignored in full.

Override with JT_DATA_STORE to point the pipeline at a different disk.
"""
from __future__ import annotations

import os
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
JUDGE_ROOT = PIPELINE_DIR.parent
REPO = JUDGE_ROOT.parent

DATA_STORE = Path(os.environ.get("JT_DATA_STORE", JUDGE_ROOT / "data_store"))

INDEX_DIR = DATA_STORE / "index"
RAW_DIR = DATA_STORE / "raw"
SAMPLED_DIR = DATA_STORE / "sampled"
PAIRS_DIR = DATA_STORE / "pairs"
PLOT_DIR = JUDGE_ROOT / "metadata" / "plots"
HF_HOME = DATA_STORE / "hf_models"
