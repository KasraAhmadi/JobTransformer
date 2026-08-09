#!/usr/bin/env python3
"""Stream full-text resume/JD pairs through llm_judge.

This is for the full pair file. It reads the gzipped pair dataset directly,
judges in bounded batches, and appends gzipped JSONL results so a long run can
be resumed without expanding 874k full-text cases into an uncompressed file.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

# Data locations are shared across the pipeline; see paths.py.
from paths import JUDGE_ROOT, PAIRS_DIR  # noqa: E402

def read_completed(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("ok") and row.get("pair_id"):
                done.add(str(row["pair_id"]))
    return done

def iter_pairs(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)

def result_row(pair: dict, result) -> dict:
    verdict = result.verdict.model_dump() if result.verdict else None
    return {
        "pair_id": pair["pair_id"],
        "resume_id": pair["resume_id"],
        "jd_id": pair["jd_id"],
        "resume_sample_index": pair.get("resume_sample_index"),
        "jd_sample_index": pair.get("jd_sample_index"),
        "band": pair.get("band"),
        "anchor": pair.get("anchor"),
        "cosine": pair.get("cosine"),
        "ok": result.ok,
        "verdict": verdict,
        "error": result.error,
        "latency_s": round(result.latency_s, 3),
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
    }

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=str(PAIRS_DIR / "pairs.full.jsonl.gz"))
    ap.add_argument("--output", default=str(PAIRS_DIR / "judge_results_score_only.fast.jsonl.gz"))
    ap.add_argument("--template", default="resume_jd_fit")
    ap.add_argument("--batch-size", type=int, default=240)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-resume", action="store_true", help="do not skip existing ok pair_ids")
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=128)
    args = ap.parse_args()

    sys.path.insert(0, str(JUDGE_ROOT))
    from judge.client import JudgeClient
    from judge.config import Settings
    from judge import template as templates

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    done = set() if args.no_resume else read_completed(output_path)
    print(f"[resume] skipping {len(done):,} existing ok results from {output_path}")

    tmpl = templates.validate(args.template)
    settings = Settings(
        concurrency=args.concurrency,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    )
    client = JudgeClient(settings)
    healthy, message = client.health()
    if not healthy:
        print(f"judge server not reachable: {message}", file=sys.stderr)
        return 2
    print(f"[server] {message}")
    print(
        f"[settings] concurrency={settings.concurrency} temperature={settings.temperature} "
        f"top_p={settings.top_p} max_tokens={settings.max_tokens}"
    )

    started = time.perf_counter()
    seen = len(done)
    written = 0
    failed = 0
    batch_pairs: list[dict] = []
    mode = "at" if output_path.exists() and not args.no_resume else "wt"

    def flush(out_fh) -> None:
        nonlocal written, failed
        if not batch_pairs:
            return
        cases = []
        for pair in batch_pairs:
            case = dict(pair)
            case["id"] = pair["pair_id"]
            cases.append(case)
        results = client.judge_many(tmpl, cases)
        for pair, result in zip(batch_pairs, results):
            row = result_row(pair, result)
            out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
            failed += int(not result.ok)
        out_fh.flush()
        elapsed = time.perf_counter() - started
        rate = written / elapsed if elapsed else 0
        print(
            f"[progress] written={written:,} failed={failed:,} "
            f"rate={rate:.2f} pairs/s elapsed={elapsed/3600:.2f}h",
            flush=True,
        )
        batch_pairs.clear()

    with gzip.open(output_path, mode, encoding="utf-8", compresslevel=3) as out_fh:
        for pair in iter_pairs(input_path):
            pair_id = str(pair["pair_id"])
            if pair_id in done:
                continue
            if args.limit and written >= args.limit:
                break
            batch_pairs.append(pair)
            if len(batch_pairs) >= args.batch_size:
                flush(out_fh)
        flush(out_fh)

    elapsed = time.perf_counter() - started
    print(
        f"[done] wrote={written:,} failed={failed:,} skipped_existing={seen:,} "
        f"elapsed={elapsed/3600:.2f}h output={output_path}"
    )
    return 0 if failed == 0 else 1

if __name__ == "__main__":
    raise SystemExit(main())
