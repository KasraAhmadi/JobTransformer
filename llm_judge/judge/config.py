"""Runtime configuration for the local Qwen3.5-9B judge.

Every value is overridable by environment variable so the same code runs
against the local vLLM server, a remote one, or a different model without
edits. Defaults describe the box this was built for: a single NVIDIA L4
(23 GB) serving Qwen3.5-9B in bfloat16.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# HF_HOME lives under the project so the ~19 GB checkpoint stays with the
# rest of the judge instead of leaking into the user's global cache.
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
LOGS_DIR = ROOT / "logs"
DATA_DIR = ROOT / "data"


@dataclass(frozen=True)
class Settings:
    """Connection + decoding settings for one judging run."""

    base_url: str = os.environ.get("JUDGE_BASE_URL", "http://127.0.0.1:8000/v1")
    api_key: str = os.environ.get("JUDGE_API_KEY", "local-judge")
    model: str = os.environ.get("JUDGE_MODEL", "qwen3.5-9b-judge")

    # Judges should be near-deterministic. Temperature 0 with a fixed seed is
    # the closest vLLM gets to reproducible verdicts; continuous batching still
    # makes bitwise identity across differing batch compositions non-guaranteed.
    temperature: float = float(os.environ.get("JUDGE_TEMPERATURE", "0.0"))
    top_p: float = float(os.environ.get("JUDGE_TOP_P", "1.0"))
    seed: int = int(os.environ.get("JUDGE_SEED", "1234"))
    max_tokens: int = int(os.environ.get("JUDGE_MAX_TOKENS", "1536"))

    # Qwen3.5 is a hybrid-reasoning model. Thinking raises agreement on the
    # ambiguous/hybrid cases but costs several hundred extra tokens per verdict.
    thinking: bool = os.environ.get("JUDGE_THINKING", "0") not in ("0", "", "false")

    # How many judge calls are in flight at once. The server is configured for
    # max_num_seqs=8; going past that just queues inside vLLM.
    concurrency: int = int(os.environ.get("JUDGE_CONCURRENCY", "8"))

    request_timeout: float = float(os.environ.get("JUDGE_TIMEOUT", "600"))
    max_retries: int = int(os.environ.get("JUDGE_MAX_RETRIES", "3"))


SETTINGS = Settings()
