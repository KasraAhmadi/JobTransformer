#!/usr/bin/env python3
"""Estimate judge prompt token lengths for the generated pair dataset."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

# Data locations are shared across the pipeline; see paths.py.
from paths import HF_HOME, JUDGE_ROOT, PAIRS_DIR  # noqa: E402

def reservoir_sample(path: Path, sample_size: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    sample: list[dict] = []
    seen = 0
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            seen += 1
            row = json.loads(line)
            if len(sample) < sample_size:
                sample.append(row)
            else:
                j = int(rng.integers(0, seen))
                if j < sample_size:
                    sample[j] = row
    print(f"[sample] {len(sample):,} from {seen:,} rows")
    return sample

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=str(PAIRS_DIR / "pairs.full.jsonl.gz"))
    ap.add_argument("--sample", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", default=str(PAIRS_DIR / "judge_length_analysis.json"))
    args = ap.parse_args()

    import sys

    sys.path.insert(0, str(JUDGE_ROOT))
    from judge import template as templates
    from transformers import AutoTokenizer

    tmpl = templates.validate("resume_jd_fit")
    tok = AutoTokenizer.from_pretrained(
        HF_HOME / "hub" / "models--Qwen--Qwen3.5-9B" / "snapshots" / "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
    )
    rows = reservoir_sample(Path(args.input), args.sample, args.seed)

    lengths = []
    by_band: dict[str, list[int]] = {}
    over = Counter()
    for row in rows:
        messages = [
            {"role": "system", "content": tmpl.system},
            {"role": "user", "content": tmpl.render(row)},
        ]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        n = len(tok.encode(text, add_special_tokens=False))
        lengths.append(n)
        band = f"{row.get('anchor')}:{row.get('band')}"
        by_band.setdefault(band, []).append(n)
        for cap in (4096, 6144, 8192, 10240, 12288, 16384):
            if n > cap:
                over[str(cap)] += 1

    arr = np.asarray(lengths, dtype=np.int32)

    def summary(values) -> dict:
        a = np.asarray(values, dtype=np.int32)
        return {
            "count": int(a.size),
            "min": int(a.min()),
            "p50": int(np.percentile(a, 50)),
            "p90": int(np.percentile(a, 90)),
            "p95": int(np.percentile(a, 95)),
            "p99": int(np.percentile(a, 99)),
            "p99_5": int(np.percentile(a, 99.5)),
            "max": int(a.max()),
        }

    result = {
        "input": args.input,
        "sample_size": int(arr.size),
        "tokenizer": "Qwen/Qwen3.5-9B chat template",
        "overall": summary(arr),
        "over_cap_counts": dict(over),
        "over_cap_pct": {k: round(v / arr.size * 100, 3) for k, v in over.items()},
        "by_band": {k: summary(v) for k, v in sorted(by_band.items())},
    }
    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"[write] {args.output}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
