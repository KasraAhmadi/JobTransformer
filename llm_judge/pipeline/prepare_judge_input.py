#!/usr/bin/env python3
"""Convert generated full-text pairs into llm_judge JSONL cases."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

# Data locations are shared across the pipeline; see paths.py.
from paths import PAIRS_DIR  # noqa: E402

def open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=str(PAIRS_DIR / "pairs.full.jsonl.gz"))
    ap.add_argument("--output", default=str(PAIRS_DIR / "judge_input.smoke.jsonl"))
    ap.add_argument("--limit", type=int, default=5)
    args = ap.parse_args()

    src = Path(args.input)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open_text(src) as fh, out.open("w", encoding="utf-8") as oh:
        for line in fh:
            if args.limit and written >= args.limit:
                break
            pair = json.loads(line)
            case = {
                "id": pair["pair_id"],
                "pair_id": pair["pair_id"],
                "resume_id": pair["resume_id"],
                "jd_id": pair["jd_id"],
                "cosine": pair["cosine"],
                "band": pair["band"],
                "anchor": pair["anchor"],
                "resume_text": pair["resume_text"],
                "jd_text": pair["jd_text"],
            }
            oh.write(json.dumps(case, ensure_ascii=False) + "\n")
            written += 1
    print(f"[write] {out} ({written} cases)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
